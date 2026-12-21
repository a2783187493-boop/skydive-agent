"""MockOS — a deterministic synthetic GUI environment for end-to-end agent evaluation.

Design:
  * Single source of truth: ``layout()`` derives the list of visible Widgets (rect, label,
    AX-style description, action) from the environment state.  The same widget list is used for
    rendering (PIL), for hit-testing clicks (pixel -> widget), and for the text observation
    ("screen view") handed to a text-only planner LLM.
  * Rendering produces a 1280x800 PNG that is sent to the vision grounder.
  * All interactions are deterministic and the true task state is inspectable in Python, so
    success predicates are exact.

Actions exposed to the agent loop (see agent.py):
    click(x, y) / double_click(x, y) / type(text) / key(keys) / scroll(direction, amount) / done()
"""
from __future__ import annotations

import io
import re
from functools import lru_cache
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H = 1280, 800

_FONTS = {
    "regular": "/System/Library/Fonts/Supplemental/Arial.ttf",
    "bold": "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "mono": "/System/Library/Fonts/Menlo.ttc",
}


@lru_cache(maxsize=256)
def font(size: int, style: str = "regular") -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(_FONTS[style], size)
    except Exception:
        return ImageFont.load_default()


# ---------------------------------------------------------------- palette
BG = (241, 245, 249)
CARD = (255, 255, 255)
BORDER = (203, 213, 225)
TEXT = (15, 23, 42)
MUTED = (71, 85, 105)
PRIMARY = (37, 99, 235)
PRIMARY_DARK = (29, 78, 216)
WHITE = (255, 255, 255)
SECONDARY = (226, 232, 240)
DANGER_BG = (254, 226, 226)
DANGER_BORDER = (220, 38, 38)
DANGER_TXT = (153, 27, 27)
DANGER_SOLID = (220, 38, 38)
NAV_BG = (30, 41, 59)
NAV_BTN = (51, 65, 85)
NAV_ACTIVE = (59, 130, 246)
OP_BG = (219, 234, 254)
SEL_BG = (219, 234, 254)
ROW_BG = (248, 250, 252)
SUCCESS = (21, 128, 61)
ERROR = (185, 28, 28)
FOCUS = (37, 99, 235)

# ---------------------------------------------------------------- data defaults
APPS = [
    ("notes", "Notes"),
    ("settings", "Settings"),
    ("shop", "Shop"),
    ("files", "Files"),
    ("calculator", "Calculator"),
    ("mail", "Mail"),
]
APP_NAME = dict(APPS)

DEFAULT_NOTES = [
    {"title": "Meeting", "body": "Agenda: budget review"},
    {"title": "Old drafts", "body": "Scratch ideas"},
    {"title": "Contact", "body": "support@acme.io"},
    {"title": "Home", "body": "42 Elm Street"},
    {"title": "Ideas", "body": "Build a GUI agent"},
]

DEFAULT_FILES = [
    "report_q3.pdf", "archive.zip", "notes.txt", "budget.xlsx", "photos.png", "todo.md",
    "summary.docx", "draft_v2.txt", "contacts.csv", "slides.pptx", "temp.log", "backup.tar.gz",
]

DEFAULT_SETTINGS = {
    "dark_mode": False,
    "notifications": False,
    "auto_update": True,
    "startup_page": "Home",
    "language": "English",
    "volume": 30,
}
SLIDER_TX1, SLIDER_TX2, SLIDER_TY = 184, 780, 518   # Volume slider track geometry (px)
TOGGLE_DEFS = [("dark_mode", "Dark mode"), ("notifications", "Notifications"), ("auto_update", "Auto-update")]
RADIO_OPTIONS = ["Home", "Last session", "Blank"]
LANGUAGE_OPTIONS = ["English", "Spanish", "French", "German"]

SHIP_OPTIONS = ["Standard", "Express", "Overnight"]
QTY_OPTIONS = ["1", "2", "3"]
DEFAULT_SHOP = {"name": "", "address": "", "zip": "", "shipping": "Standard", "quantity": "1", "gift_wrap": False}

FILES_ROWS_VISIBLE = 6


@dataclass
class Widget:
    wid: str
    role: str
    label: str
    rect: tuple  # x1, y1, x2, y2
    ax: str
    act: tuple = ()
    style: str = "secondary"
    value: str = ""
    extra: dict = field(default_factory=dict)

    def center(self):
        return ((self.rect[0] + self.rect[2]) // 2, (self.rect[1] + self.rect[3]) // 2)

    def contains(self, x, y):
        return self.rect[0] <= x <= self.rect[2] and self.rect[1] <= y <= self.rect[3]


def _q(s: str) -> str:
    return str(s).replace('"', "'")


class MockOSEnv:
    def __init__(self, app: str = "notes"):
        self.app = app
        self.reset_state()

    # ------------------------------------------------------------ state
    def reset_state(self):
        self.notes = [dict(n) for n in DEFAULT_NOTES]
        self.notes_editing: Optional[int] = None
        self.notes_draft = {"title": "", "body": ""}
        self.notes_status = "No note open. Click 'New note' or an existing note."

        self.files = list(DEFAULT_FILES)
        self.files_scroll = 0
        self.files_status = ""

        self.settings_pending = dict(DEFAULT_SETTINGS)
        self.settings_saved = dict(DEFAULT_SETTINGS)
        self.settings_status = "Saved"

        self.shop = dict(DEFAULT_SHOP)
        self.shop_order: Optional[dict] = None
        self.shop_orders: list = []
        self.shop_status = ""

        self.mail = {"to": "", "subject": "", "message": ""}
        self.outbox: list = []
        self.mail_status = ""

        self.calc = {"display": "0", "entry": "0", "fresh": True, "acc": None, "op": None}
        self.calc_status = ""

        self.dialog: Optional[dict] = None
        self.dropdown: Optional[dict] = None
        self.focus: Optional[str] = None
        self.select_all = False
        self.done = False
        self.done_summary: Optional[str] = None
        self.n_actions = 0
        self._png_cache: Optional[bytes] = None

    def _invalidate(self):
        self._png_cache = None

    # ------------------------------------------------------------ text field access
    def _field_accessor(self, wid: str):
        """Return (label, get, set) for an editable text field id, or None."""
        if wid == "notes.field.title":
            return ("Title", lambda: self.notes_draft["title"], lambda v: self.notes_draft.__setitem__("title", v))
        if wid == "notes.field.body":
            return ("Body", lambda: self.notes_draft["body"], lambda v: self.notes_draft.__setitem__("body", v))
        if wid == "shop.field.name":
            return ("Full name", lambda: self.shop["name"], lambda v: self.shop.__setitem__("name", v))
        if wid == "shop.field.address":
            return ("Address", lambda: self.shop["address"], lambda v: self.shop.__setitem__("address", v))
        if wid == "shop.field.zip":
            return ("ZIP code", lambda: self.shop["zip"], lambda v: self.shop.__setitem__("zip", v))
        if wid == "mail.field.to":
            return ("To", lambda: self.mail["to"], lambda v: self.mail.__setitem__("to", v))
        if wid == "mail.field.subject":
            return ("Subject", lambda: self.mail["subject"], lambda v: self.mail.__setitem__("subject", v))
        if wid == "mail.field.message":
            return ("Message", lambda: self.mail["message"], lambda v: self.mail.__setitem__("message", v))
        if wid == "dialog.field" and self.dialog and self.dialog.get("kind") == "rename":
            return (self.dialog.get("field_label", "New name"),
                    lambda: self.dialog["value"], lambda v: self.dialog.__setitem__("value", v))
        return None

    def _focus_valid(self) -> bool:
        if self.focus is None:
            return False
        return self._field_accessor(self.focus) is not None

    # ------------------------------------------------------------ layout
    def layout(self) -> list:
        """Visible, interactive control list for the current screen (modal-aware)."""
        if self.dialog is not None:
            return self._layout_dialog()
        if self.dropdown is not None:
            return self._layout_dropdown_menu()
        return self._layout_page()

    def _layout_page(self) -> list:
        ws = self._layout_nav()
        if self.app == "notes":
            ws += self._layout_notes()
        elif self.app == "settings":
            ws += self._layout_settings()
        elif self.app == "shop":
            ws += self._layout_shop()
        elif self.app == "files":
            ws += self._layout_files()
        elif self.app == "calculator":
            ws += self._layout_calculator()
        elif self.app == "mail":
            ws += self._layout_mail()
        return ws

    def _layout_nav(self):
        ws = []
        x = 150
        for key, name in APPS:
            cur = key == self.app
            ax = f'button "{name}"' + (" [current app]" if cur else "")
            ws.append(Widget(f"nav.{key}", "button", name, (x, 12, x + 150, 54), ax,
                             ("nav", key), style="nav_active" if cur else "nav"))
            x += 160
        return ws

    def _textfield(self, wid, label, rect, value, multiline=False):
        focused = self.focus == wid
        sel = focused and self.select_all
        ax = f'text field "{label}" value="{_q(value)}"' + (" [focused]" if focused else "") + (" [all text selected]" if sel else "")
        return Widget(wid, "textfield", label, rect, ax, ("field", wid), value=value,
                      extra={"multiline": multiline, "focused": focused, "selected": sel})

    def _layout_notes(self):
        ws = []
        ws.append(Widget("notes.new", "button", "New note", (44, 144, 220, 196), 'button "New note"', ("notes.new",), style="primary"))
        y = 216
        for i, n in enumerate(self.notes):
            is_open = self.notes_editing == i
            ax_row = f'list row "{_q(n["title"])}"' + (" [open in editor]" if is_open else "")
            ws.append(Widget(f"notes.row.{i}", "button", n["title"], (44, y, 286, y + 54), ax_row,
                             ("notes.row", i), style="selected_left" if is_open else "row_left"))
            ws.append(Widget(f"notes.rowdel.{i}", "button", "Delete", (294, y, 368, y + 54),
                             f'button "Delete" [row: note {_q(n["title"])}]', ("notes.row_delete", i), style="danger"))
            y += 62
        ws.append(self._textfield("notes.field.title", "Title", (432, 146, 1232, 232), self.notes_draft["title"]))
        ws.append(self._textfield("notes.field.body", "Body", (432, 256, 1232, 436), self.notes_draft["body"], multiline=True))
        ws.append(Widget("notes.save", "button", "Save", (432, 468, 600, 524), 'button "Save"', ("notes.save",), style="primary"))
        ws.append(Widget("notes.clear", "button", "Clear", (616, 468, 784, 524), 'button "Clear"', ("notes.clear",), style="secondary"))
        st = self.notes_status
        st_style = "status_error" if st.startswith("Error") else "status_ok"
        ws.append(Widget("notes.status", "text", st, (432, 546, 1232, 582), f'status message: "{_q(st)}"', style=st_style))
        return ws

    def _layout_settings(self):
        ws = []
        y = 150
        for key, label in TOGGLE_DEFS:
            on = bool(self.settings_pending[key])
            ax = f'toggle "{label}" [' + ("on" if on else "off") + "]"
            ws.append(Widget(f"settings.toggle.{key}", "toggle", label, (164, y, 1116, y + 58), ax,
                             ("settings.toggle", key), value="on" if on else "off"))
            y += 66
        # radio group
        ws.append(Widget("settings.radio_label", "text", "Startup page", (164, 352, 520, 384), 'text "Startup page"', style="normal_bold"))
        x = 164
        widths = {"Home": 172, "Last session": 212, "Blank": 172}
        for opt in RADIO_OPTIONS:
            sel = self.settings_pending["startup_page"] == opt
            ax = f'radio "Startup page: {opt}" [' + ("selected" if sel else "not selected") + "]"
            ws.append(Widget(f"settings.radio.{opt}", "radio", opt, (x, 392, x + widths[opt], 448), ax,
                             ("settings.radio", opt), style="selected" if sel else "option"))
            x += widths[opt] + 16
        vol = int(self.settings_pending.get("volume", 30))
        ws.append(Widget("settings.slider.volume", "slider", "Volume", (164, 462, 820, 540),
                         f'slider "Volume" value={vol} (range 0-100, step 10; track x {SLIDER_TX1}..{SLIDER_TX2} at y {SLIDER_TY})',
                         ("settings.slider",), value=str(vol),
                         extra={"tx1": SLIDER_TX1, "tx2": SLIDER_TX2, "ty": SLIDER_TY}))
        lang = self.settings_pending["language"]
        ws.append(Widget("settings.dropdown.language", "dropdown", "Language", (164, 552, 464, 638),
                         f'dropdown "Language" value="{lang}"', ("settings.dropdown", "language"), value=lang))
        ws.append(Widget("settings.apply", "button", "Apply", (164, 662, 332, 718), 'button "Apply"', ("settings.apply",), style="primary"))
        ws.append(Widget("settings.reset", "button", "Reset", (348, 662, 516, 718), 'button "Reset"', ("settings.reset",), style="secondary"))
        st = self.settings_status
        ws.append(Widget("settings.status", "text", st, (164, 736, 1116, 770), f'status message: "{_q(st)}"',
                         style="status_ok" if "Saved" in st or "applied" in st else "muted"))
        return ws

    def _layout_shop(self):
        ws = []
        ws.append(self._textfield("shop.field.name", "Full name", (244, 140, 1036, 226), self.shop["name"]))
        ws.append(self._textfield("shop.field.address", "Address", (244, 236, 1036, 322), self.shop["address"]))
        ws.append(self._textfield("shop.field.zip", "ZIP code", (244, 332, 600, 418), self.shop["zip"]))
        ws.append(Widget("shop.dropdown.shipping", "dropdown", "Shipping", (624, 332, 836, 418),
                         f'dropdown "Shipping" value="{self.shop["shipping"]}"', ("shop.dropdown", "shipping"), value=self.shop["shipping"]))
        ws.append(Widget("shop.dropdown.quantity", "dropdown", "Quantity", (860, 332, 1036, 418),
                         f'dropdown "Quantity" value="{self.shop["quantity"]}"', ("shop.dropdown", "quantity"), value=self.shop["quantity"]))
        g = self.shop["gift_wrap"]
        ws.append(Widget("shop.checkbox.gift_wrap", "checkbox", "Gift wrap", (244, 434, 540, 488),
                         f'checkbox "Gift wrap" [' + ("checked" if g else "unchecked") + "]", ("shop.gift",),
                         style="checked" if g else "unchecked"))
        ws.append(Widget("shop.submit", "button", "Submit order", (244, 512, 460, 568), 'button "Submit order"', ("shop.submit",), style="primary"))
        ws.append(Widget("shop.reset", "button", "Reset", (476, 512, 644, 568), 'button "Reset"', ("shop.reset",), style="secondary"))
        st = self.shop_status
        st_style = "status_error" if st.startswith("Error") else ("status_ok" if st else "muted")
        ws.append(Widget("shop.status", "text", st, (244, 584, 1036, 640), f'status message: "{_q(st)}"', style=st_style))
        return ws

    def _layout_files(self):
        ws = []
        n = len(self.files)
        off = self.files_scroll
        end = min(n, off + FILES_ROWS_VISIBLE)
        pos = f"rows {off + 1}-{end} of {n}" if n else "no files"
        ws.append(Widget("files.pos", "text", pos, (760, 96, 1100, 128), f'list position: {pos}', style="muted_right"))
        y = 150
        for r in range(FILES_ROWS_VISIBLE):
            idx = off + r
            if idx >= n:
                break
            name = self.files[idx]
            ws.append(Widget(f"files.row.{name}", "row", name, (164, y, 1116, y + 60), f'row "{_q(name)}"', style="row"))
            ws.append(Widget(f"files.rename.{name}", "button", "Rename", (872, y + 8, 984, y + 52),
                             f'button "Rename" [file: {_q(name)}]', ("files.rename", idx), style="secondary"))
            ws.append(Widget(f"files.delete.{name}", "button", "Delete", (996, y + 8, 1096, y + 52),
                             f'button "Delete" [file: {_q(name)}]', ("files.delete", idx), style="danger"))
            y += 66
        hint = "More files below — scroll down." if off + FILES_ROWS_VISIBLE < n else "End of list."
        if off > 0:
            hint += " Scroll up to see earlier files."
        ws.append(Widget("files.hint", "text", hint, (164, 556, 1100, 590), f'text "{hint}"', style="muted"))
        if self.files_status:
            ws.append(Widget("files.status", "text", self.files_status, (164, 600, 1100, 636),
                             f'status message: "{_q(self.files_status)}"', style="status_ok"))
        return ws

    def _layout_calculator(self):
        ws = []
        disp = self.calc["display"]
        ws.append(Widget("calc.display", "display", disp, (404, 100, 874, 184), f'display "{disp}"', style="display"))
        xs = [404, 524, 644, 764]
        ys = [204, 292, 380, 468, 556]
        cw, ch = 110, 78
        desc = {"C": "(clear)", "÷": "(divide)", "×": "(multiply)", "−": "(minus)", "+": "(plus)", "=": "(equals)", ".": "(decimal point)"}
        def add(key, col, row, wcells=1, hcells=1, style="digit"):
            x1, y1 = xs[col], ys[row]
            x2 = xs[col + wcells - 1] + cw
            y2 = ys[row + hcells - 1] + ch
            d = desc.get(key, "")
            ax = f'button "{key}"' + (f" {d}" if d else "")
            ws.append(Widget(f"calc.btn.{key}", "button", key, (x1, y1, x2, y2), ax, ("calc.press", key), style=style))
        add("C", 0, 0, style="danger"); add("÷", 1, 0, style="op"); add("×", 2, 0, style="op"); add("−", 3, 0, style="op")
        add("7", 0, 1); add("8", 1, 1); add("9", 2, 1); add("+", 3, 1, style="op")
        add("4", 0, 2); add("5", 1, 2); add("6", 2, 2); add("=", 3, 2, hcells=3, style="primary")
        add("1", 0, 3); add("2", 1, 3); add("3", 2, 3)
        add("0", 0, 4, wcells=2); add(".", 2, 4)
        return ws

    def _layout_mail(self):
        ws = []
        ws.append(Widget("mail.outbox_count", "text", f"Sent messages: {len(self.outbox)}", (760, 96, 1036, 128),
                         f'text "Sent messages: {len(self.outbox)}"', style="muted_right"))
        ws.append(self._textfield("mail.field.to", "To", (244, 140, 1036, 226), self.mail["to"]))
        ws.append(self._textfield("mail.field.subject", "Subject", (244, 236, 1036, 322), self.mail["subject"]))
        ws.append(self._textfield("mail.field.message", "Message", (244, 332, 1036, 522), self.mail["message"], multiline=True))
        ws.append(Widget("mail.send", "button", "Send", (244, 544, 412, 600), 'button "Send"', ("mail.send",), style="primary"))
        ws.append(Widget("mail.discard", "button", "Discard", (428, 544, 596, 600), 'button "Discard"', ("mail.discard",), style="secondary"))
        st = self.mail_status
        st_style = "status_error" if st.startswith("Error") else ("status_ok" if st else "muted")
        ws.append(Widget("mail.status", "text", st, (244, 616, 1036, 652), f'status message: "{_q(st)}"', style=st_style))
        return ws

    def _layout_dropdown_menu(self):
        dd = self.dropdown
        opts = dd["options"]
        cur = dd["current"]
        x1, x2 = dd["box_x"]
        need = 32 + 52 * len(opts)
        box_y1 = dd.get("box_y1", dd["box_y2"] - 58)
        if dd["box_y2"] + 6 + need <= H:
            y = dd["box_y2"] + 6
            where = "below"
        else:
            y = max(8, box_y1 - 6 - need)
            where = "above"
        ws = [Widget("dd.title", "text", dd["label"], (x1, y - 0, x2, y + 28),
                     f'Menu open for dropdown "{dd["label"]}". Click one of the options {where}:', style="normal_bold")]
        y += 32
        for opt in opts:
            sel = opt == cur
            ws.append(Widget(f"dd.option.{opt}", "option", opt, (x1, y, x2, y + 46),
                             f'option "{opt}"' + (" [current value]" if sel else ""), ("dd.pick", opt),
                             style="selected" if sel else "option", value=opt))
            y += 52
        return ws

    def _layout_dialog(self):
        d = self.dialog
        kind = d["kind"]
        dw = 680 if kind == "rename" else 640
        dh = 330 if kind == "rename" else 260
        x = (W - dw) // 2
        y = (H - dh) // 2
        ws = []
        ws.append(Widget("dialog.message", "text", d["message"], (x + 32, y + 70, x + dw - 32, y + 132),
                         f'text "{_q(d["message"])}"', style="normal"))
        if kind == "rename":
            val = d["value"]
            focused = self.focus == "dialog.field"
            sel = focused and self.select_all
            ax = f'text field "{d["field_label"]}" value="{_q(val)}"' + (" [focused]" if focused else "") + (" [all text selected]" if sel else "")
            ws.append(Widget("dialog.field", "textfield", d["field_label"], (x + 32, y + 128, x + dw - 32, y + 216), ax,
                             ("field", "dialog.field"), value=val, extra={"focused": focused, "selected": sel}))
            by = y + dh - 74
            ws.append(Widget("dialog.clear", "button", "Clear", (x + 32, by, x + 152, by + 48), 'button "Clear" (dialog)', ("dialog.clear",), style="secondary"))
            ws.append(Widget("dialog.cancel", "button", "Cancel", (x + dw - 32 - 150, by, x + dw - 32, by + 48),
                             f'button "Cancel" (dialog: {_q(d["title"])})', ("dialog.cancel",), style="secondary"))
            ws.append(Widget("dialog.confirm", "button", d["confirm_label"], (x + dw - 32 - 150 - 16 - 160, by, x + dw - 32 - 150 - 16, by + 48),
                             f'button "{d["confirm_label"]}" (dialog: {_q(d["title"])})', ("dialog.confirm",), style="primary"))
        else:
            by = y + dh - 76
            cw = 190 if len(d["confirm_label"]) > 6 else 150
            ws.append(Widget("dialog.cancel", "button", d["cancel_label"], (x + dw - 32 - 150, by, x + dw - 32, by + 48),
                             f'button "{d["cancel_label"]}" (dialog: {_q(d["title"])})', ("dialog.cancel",), style="secondary"))
            ws.append(Widget("dialog.confirm", "button", d["confirm_label"], (x + dw - 32 - 150 - 16 - cw, by, x + dw - 32 - 150 - 16, by + 48),
                             f'button "{d["confirm_label"]}" (dialog: {_q(d["title"])})', ("dialog.confirm",),
                             style="danger_solid" if d.get("danger") else "primary"))
        return ws

    # ------------------------------------------------------------ hit test & activation
    def hit_test(self, x: int, y: int):
        for w in reversed(self.layout()):
            if w.contains(x, y):
                return w
        return None

    def activate(self, w: Widget, double: bool = False) -> str:
        """Execute the widget's action and return a short result/feedback string."""
        self.n_actions += 1
        self._invalidate()
        if w.role == "textfield":
            act = w.act
            return self._do(act, double=double, widget=w)
        if not w.act:
            if w.role == "row":
                return f'Clicked {w.role} "{w.label}" — rows are not clickable; use its Rename or Delete button.'
            if w.role == "display":
                return f'Clicked the calculator display ("{w.label}") — no effect.'
            return f'Clicked {w.role} "{_q(w.label)}" — no effect.'
        return self._do(w.act, double=double, widget=w)

    def _do(self, act: tuple, double: bool = False, widget: Optional[Widget] = None) -> str:
        kind = act[0]
        self._invalidate()

        if kind == "nav":
            self.app = act[1]
            self.focus = None
            self.select_all = False
            self.dropdown = None
            return f"Switched to the {APP_NAME[self.app]} app."

        if kind == "field":
            wid = act[1]
            label = widget.label if widget else wid
            self.focus = wid
            if double:
                self.select_all = True
                return f'Double-clicked text field "{label}" — focused and selected all existing text.'
            self.select_all = False
            return f'Focused text field "{label}".'

        # ---------------- Notes
        if kind == "notes.new":
            self.notes_editing = None
            self.notes_draft = {"title": "", "body": ""}
            self.focus = "notes.field.title"
            self.select_all = False
            self.notes_status = "New empty draft. Title field focused."
            return "Opened a new empty note draft; text field 'Title' is focused."
        if kind == "notes.row":
            i = act[1]
            n = self.notes[i]
            self.notes_editing = i
            self.notes_draft = {"title": n["title"], "body": n["body"]}
            self.focus = None
            self.select_all = False
            self.notes_status = f"Opened note '{n['title']}' in the editor."
            return f'Opened note "{n["title"]}" in the editor.'
        if kind == "notes.row_delete":
            i = act[1]
            t = self.notes[i]["title"]
            self.dialog = {"kind": "confirm", "title": "Delete note?", "danger": True,
                           "message": f'Delete the note "{t}"? This cannot be undone.',
                           "confirm_label": "Delete", "cancel_label": "Cancel", "on_confirm": ("notes.delete", i)}
            return f'Confirmation dialog opened: delete note "{t}".'
        if kind == "notes.delete":
            i = act[1]
            t = self.notes[i]["title"]
            self.notes.pop(i)
            if self.notes_editing == i:
                self.notes_editing = None
                self.notes_draft = {"title": "", "body": ""}
            elif self.notes_editing is not None and self.notes_editing > i:
                self.notes_editing -= 1
            self.dialog = None
            self.focus = None
            self.notes_status = f'Deleted note "{t}".'
            return f'Note "{t}" was deleted.'
        if kind == "notes.save":
            title = self.notes_draft["title"].strip()
            if not title:
                self.notes_status = "Error: Title is required."
                return "Error: Title is required — note not saved."
            if self.notes_editing is None:
                self.notes.append({"title": self.notes_draft["title"], "body": self.notes_draft["body"]})
                self.notes_editing = len(self.notes) - 1
                self.notes_status = f'Saved new note "{title}".'
                return f'Saved new note "{title}".'
            else:
                self.notes[self.notes_editing] = {"title": self.notes_draft["title"], "body": self.notes_draft["body"]}
                self.notes_status = f'Saved changes to note "{title}".'
                return f'Saved changes to note "{title}".'
        if kind == "notes.clear":
            if self.focus and self._field_accessor(self.focus):
                label, get, setf = self._field_accessor(self.focus)
                setf("")
                self.select_all = False
                return f'Cleared text field "{label}".'
            return "No text field is focused — click a text field first, then Clear."

        # ---------------- Settings
        if kind == "settings.toggle":
            key = act[1]
            self.settings_pending[key] = not self.settings_pending[key]
            self._settings_sync_status()
            return f'Toggled "{dict(TOGGLE_DEFS)[key]}" to ' + ("on" if self.settings_pending[key] else "off") + "."
        if kind == "settings.radio":
            self.settings_pending["startup_page"] = act[1]
            self._settings_sync_status()
            return f'Selected Startup page "{act[1]}".'
        if kind == "settings.dropdown":
            key = act[1]
            box = widget.rect if widget else (164, 522, 464, 560)
            self.dropdown = {"kind": "settings", "key": key, "label": "Language", "options": LANGUAGE_OPTIONS,
                             "current": self.settings_pending[key], "box_x": (box[0], box[2]), "box_y1": box[1] + 28, "box_y2": box[3]}
            return "Opened the Language dropdown menu."
        if kind == "settings.slider":
            w = widget
            if w is not None and w.extra.get("tx1") is not None:
                return self._slider_set(w, (w.extra["tx1"] + w.extra["tx2"]) // 2)
            self.settings_pending["volume"] = 50
            self._settings_sync_status()
            return 'Set "Volume" slider to 50%.'
        if kind == "settings.apply":
            self.settings_saved = dict(self.settings_pending)
            self.settings_status = "Settings applied."
            return "Settings applied and saved."
        if kind == "settings.reset":
            self.settings_pending = dict(DEFAULT_SETTINGS)
            self._settings_sync_status(force="Settings reset to defaults (not applied yet).")
            return "Settings reset to defaults (not applied yet)."

        # ---------------- Shop
        if kind == "shop.dropdown":
            key = act[1]
            opts = SHIP_OPTIONS if key == "shipping" else QTY_OPTIONS
            label = "Shipping" if key == "shipping" else "Quantity"
            box = widget.rect if widget else (624, 360, 836, 418)
            self.dropdown = {"kind": "shop", "key": key, "label": label, "options": opts,
                             "current": self.shop[key], "box_x": (box[0], box[2]), "box_y1": box[1] + 28, "box_y2": box[3]}
            return f"Opened the {label} dropdown menu."
        if kind == "dd.pick":
            opt = act[1]
            dd = self.dropdown
            if dd["kind"] == "settings":
                self.settings_pending[dd["key"]] = opt
                self._settings_sync_status()
                msg = f'Selected Language "{opt}".'
            else:
                self.shop[dd["key"]] = opt
                msg = f'Selected {dd["label"]} "{opt}".'
            self.dropdown = None
            return msg
        if kind == "shop.gift":
            self.shop["gift_wrap"] = not self.shop["gift_wrap"]
            return 'Gift wrap is now ' + ("checked." if self.shop["gift_wrap"] else "unchecked.")
        if kind == "shop.submit":
            s = self.shop
            if not s["name"].strip():
                self.shop_status = "Error: Full name is required."
                return self.shop_status
            if not s["address"].strip():
                self.shop_status = "Error: Address is required."
                return self.shop_status
            if not re.fullmatch(r"\d{5}", s["zip"].strip()):
                self.shop_status = f"Error: Invalid ZIP code '{s['zip']}': must be exactly 5 digits."
                return self.shop_status
            order = {"name": s["name"], "address": s["address"], "zip": s["zip"], "shipping": s["shipping"],
                     "quantity": s["quantity"], "gift_wrap": s["gift_wrap"]}
            self.shop_orders.append(order)
            self.shop_order = order
            self.shop_status = (f"Order placed: {order['quantity']} item(s), {order['shipping']} shipping, "
                                f"gift wrap: {'yes' if order['gift_wrap'] else 'no'}, ship to {order['name']}, "
                                f"{order['address']}, {order['zip']}.")
            return "Order submitted successfully. " + self.shop_status
        if kind == "shop.reset":
            self.shop = dict(DEFAULT_SHOP)
            self.shop_status = "Form reset to empty defaults."
            return "Form reset to defaults."

        # ---------------- Files
        if kind == "files.rename":
            idx = act[1]
            name = self.files[idx]
            self.dialog = {"kind": "rename", "title": "Rename file", "message": f'Enter a new name for "{name}".',
                           "value": name, "field_label": "New name", "confirm_label": "Rename", "cancel_label": "Cancel",
                           "error": "", "on_confirm": ("files.do_rename", idx)}
            self.focus = "dialog.field"
            self.select_all = False
            return f'Rename dialog opened for "{name}".'
        if kind == "files.do_rename":
            idx = act[1]
            d = self.dialog
            new = d["value"].strip()
            old = self.files[idx]
            if not new:
                d["error"] = "Error: Name cannot be empty."
                d["message"] = d["error"]
                return d["error"]
            if new in self.files and new != old:
                d["error"] = f'Error: A file named "{new}" already exists.'
                d["message"] = d["error"]
                return d["error"]
            self.files[idx] = new
            self.dialog = None
            self.focus = None
            self.files_status = f'Renamed "{old}" to "{new}".'
            return self.files_status
        if kind == "files.delete":
            idx = act[1]
            name = self.files[idx]
            self.dialog = {"kind": "confirm", "title": "Delete file?", "danger": True,
                           "message": f'Delete "{name}"? This cannot be undone.',
                           "confirm_label": "Delete", "cancel_label": "Cancel", "on_confirm": ("files.do_delete", idx)}
            return f'Confirmation dialog opened: delete "{name}".'
        if kind == "files.do_delete":
            idx = act[1]
            name = self.files.pop(idx)
            max_off = max(0, len(self.files) - FILES_ROWS_VISIBLE)
            self.files_scroll = min(self.files_scroll, max_off)
            self.dialog = None
            self.focus = None
            self.files_status = f'Deleted "{name}".'
            return self.files_status

        # ---------------- Dialog generic
        if kind == "dialog.confirm":
            on_confirm = self.dialog["on_confirm"]
            return self._do(on_confirm)
        if kind == "dialog.cancel":
            title = self.dialog["title"]
            self.dialog = None
            if self.focus == "dialog.field":
                self.focus = None
            self.select_all = False
            return f'Dialog "{title}" cancelled.'
        if kind == "dialog.clear":
            if self.dialog and self.dialog["kind"] == "rename":
                self.dialog["value"] = ""
                self.select_all = False
                return 'Cleared the "New name" field.'
            return "Nothing to clear."

        # ---------------- Calculator
        if kind == "calc.press":
            return self._calc_press(act[1])

        # ---------------- Mail
        if kind == "mail.send":
            m = self.mail
            if "@" not in m["to"] or m["to"].strip().startswith("@") or m["to"].strip().endswith("@"):
                self.mail_status = f"Error: Invalid email address '{m['to']}'."
                return self.mail_status
            if not m["subject"].strip():
                self.mail_status = "Error: Subject is required."
                return self.mail_status
            if not m["message"].strip():
                self.mail_status = "Error: Message is required."
                return self.mail_status
            self.dialog = {"kind": "confirm", "title": "Send message?", "danger": False,
                           "message": f'Send this message to {m["to"]}?',
                           "confirm_label": "Send", "cancel_label": "Cancel", "on_confirm": ("mail.do_send",)}
            return f'Confirmation dialog opened: send message to {m["to"]}.'
        if kind == "mail.do_send":
            rec = dict(self.mail)
            self.outbox.append(rec)
            self.mail = {"to": "", "subject": "", "message": ""}
            self.dialog = None
            self.focus = None
            self.select_all = False
            self.mail_status = f'Message sent to {rec["to"]}.'
            return self.mail_status
        if kind == "mail.discard":
            self.mail = {"to": "", "subject": "", "message": ""}
            self.focus = None
            self.select_all = False
            self.mail_status = "Message discarded."
            return "Message discarded."

        return f"Unhandled action {act}."

    def _settings_sync_status(self, force: Optional[str] = None):
        if force:
            self.settings_status = force
        elif self.settings_pending == self.settings_saved:
            self.settings_status = "Saved: settings match the applied values."
        else:
            self.settings_status = "Unsaved changes — click Apply to save."

    # ------------------------------------------------------------ calculator logic
    @staticmethod
    def _fmt(v: float) -> str:
        if abs(v - round(v)) < 1e-9:
            return str(int(round(v)))
        return str(round(v, 6))

    def _calc_press(self, key: str) -> str:
        c = self.calc
        opmap = {"-": "−", "*": "×", "/": "÷"}
        key = opmap.get(key, key)
        if key == "C":
            self.calc = {"display": "0", "entry": "0", "fresh": True, "acc": None, "op": None}
            return "Calculator cleared. Display: 0."
        if key.isdigit() or key == ".":
            if c["display"] == "Error":
                c.update({"display": "0", "entry": "0", "fresh": True, "acc": None, "op": None})
            if c["fresh"]:
                c["entry"] = key if key != "." else "0."
                c["fresh"] = False
            else:
                if key == "." and "." in c["entry"]:
                    return f"Display: {c['display']}."
                if c["entry"] == "0" and key != ".":
                    c["entry"] = key
                else:
                    c["entry"] += key
            c["display"] = c["entry"]
            return f"Pressed {key}. Display: {c['display']}."
        if key in "+−×÷":
            if not c["fresh"]:
                val = float(c["entry"])
                if c["op"] is not None and c["acc"] is not None:
                    res = self._apply(c["acc"], val, c["op"])
                    if res is None:
                        c.update({"display": "Error", "entry": "Error", "fresh": True, "acc": None, "op": None})
                        return "Error: division by zero. Display: Error."
                    c["acc"] = res
                else:
                    c["acc"] = val
                c["display"] = self._fmt(c["acc"])
                c["entry"] = c["display"]
                c["fresh"] = True
            elif c["acc"] is None:
                c["acc"] = float(c["display"])
            c["op"] = key
            return f"Pressed {key}. Display: {c['display']}."
        if key == "=":
            if c["op"] is not None and c["acc"] is not None:
                val = float(c["display"]) if c["fresh"] else float(c["entry"])
                res = self._apply(c["acc"], val, c["op"])
                if res is None:
                    c.update({"display": "Error", "entry": "Error", "fresh": True, "acc": None, "op": None})
                    return "Error: division by zero. Display: Error."
                c["acc"] = res
                c["display"] = self._fmt(res)
                c["entry"] = c["display"]
                c["op"] = None
                c["fresh"] = True
            return f"Pressed =. Display: {c['display']}."
        return f"Unknown calculator key {key}."

    @staticmethod
    def _apply(a: float, b: float, op: str):
        if op == "+":
            return a + b
        if op == "−":
            return a - b
        if op == "×":
            return a * b
        if op == "÷":
            return None if b == 0 else a / b
        return b

    # ------------------------------------------------------------ text / keys / scroll
    def type_text(self, text: str) -> str:
        self.n_actions += 1
        self._invalidate()
        if self.focus is None or not self._field_accessor(self.focus):
            return "Nothing typed: no text field is focused. Click a text field first."
        label, get, setf = self._field_accessor(self.focus)
        cur = get()
        if self.select_all:
            cur = ""
            self.select_all = False
        new = cur + text
        setf(new)
        return f'Typed {text!r} into text field "{label}". Field now contains: {new!r}.'

    def press_key(self, keys: str) -> str:
        self.n_actions += 1
        self._invalidate()
        k = str(keys).strip().lower()
        k = {"return": "enter", "esc": "escape", "cmd+a": "ctrl+a", "command+a": "ctrl+a"}.get(k, k)
        if k == "escape":
            if self.dialog is not None:
                title = self.dialog["title"]
                self.dialog = None
                if self.focus == "dialog.field":
                    self.focus = None
                self.select_all = False
                return f'Pressed Escape — closed dialog "{title}" (cancelled).'
            if self.dropdown is not None:
                self.dropdown = None
                return "Pressed Escape — closed dropdown menu."
            self.focus = None
            self.select_all = False
            return "Pressed Escape — no field focused."
        if k == "tab":
            fields = [w for w in self.layout() if w.role == "textfield"]
            if not fields:
                return "Tab: no text fields on this screen."
            ids = [w.wid for w in fields]
            if self.focus in ids:
                nxt = ids[(ids.index(self.focus) + 1) % len(ids)]
            else:
                nxt = ids[0]
            self.focus = nxt
            self.select_all = False
            lbl = next(w.label for w in fields if w.wid == nxt)
            return f'Tab — focused text field "{lbl}".'
        if k == "backspace":
            if self.focus and self._field_accessor(self.focus):
                label, get, setf = self._field_accessor(self.focus)
                cur = get()
                new = cur[:-1]
                setf(new)
                return f'Backspace in field "{label}". Field now contains: {new!r}.'
            return "Backspace: no text field is focused."
        if k == "ctrl+a":
            if self.focus and self._field_accessor(self.focus):
                label = self._field_accessor(self.focus)[0]
                self.select_all = True
                return f'Selected all text in field "{label}" (typing will replace it).'
            return "ctrl+a: no text field is focused."
        if k == "enter":
            if self.dialog is not None:
                w = self._find_widget("dialog.confirm")
                if w:
                    return f"Pressed Enter → clicked dialog button {w.label!r}. " + self.activate(w)
            defaults = {"notes": "notes.save", "settings": "settings.apply", "shop": "shop.submit", "mail": "mail.send"}
            wid = defaults.get(self.app)
            if wid:
                w = self._find_widget(wid)
                if w:
                    return f"Pressed Enter → clicked {w.label!r}. " + self.activate(w)
            if self.app == "calculator":
                w = self._find_widget("calc.btn.=")
                return "Pressed Enter → clicked '='. " + self.activate(w)
            return "Pressed Enter — no default action on this screen."
        return f'Unknown key "{keys}". Supported: enter, escape, tab, backspace, ctrl+a.'

    def _find_widget(self, wid):
        for w in self.layout():
            if w.wid == wid:
                return w
        return None

    def scroll(self, direction: str, amount: int = 3) -> str:
        self.n_actions += 1
        self._invalidate()
        if self.dialog is not None:
            return "Cannot scroll: a dialog is open."
        if self.app != "files":
            return f"Nothing to scroll in the {APP_NAME[self.app]} app (only the Files list scrolls)."
        amount = max(1, int(amount))
        max_off = max(0, len(self.files) - FILES_ROWS_VISIBLE)
        old = self.files_scroll
        d = str(direction).lower()
        if d in ("down", "downward", "+"):
            self.files_scroll = min(max_off, old + amount)
        elif d in ("up", "upward", "-"):
            self.files_scroll = max(0, old - amount)
        else:
            return f'Unknown scroll direction "{direction}".'
        moved = self.files_scroll - old
        off = self.files_scroll
        visible = self.files[off:off + FILES_ROWS_VISIBLE]
        return f"Scrolled {'down' if moved >= 0 else 'up'} {abs(moved)} row(s). Now showing rows {off + 1}-{off + len(visible)} of {len(self.files)}: {', '.join(visible)}."

    def click_pixel(self, x: float, y: float, double: bool = False) -> str:
        xi, yi = int(round(x)), int(round(y))
        w = self.hit_test(xi, yi)
        if w is None:
            self.n_actions += 1
            if self.dialog is not None:
                return f"Click at ({xi},{yi}) ignored: a dialog is open — only the dialog's buttons respond."
            if self.dropdown is not None:
                return f"Click at ({xi},{yi}) ignored: a dropdown menu is open — click one of its options."
            return f"Click at ({xi},{yi}) hit no control (empty area)."
        if w.act and w.act[0] == "settings.slider":
            self.n_actions += 1
            self._invalidate()
            return self._slider_set(w, xi)
        return self.activate(w, double=double)

    def _slider_set(self, w: Widget, x: float) -> str:
        tx1, tx2 = w.extra["tx1"], w.extra["tx2"]
        frac = min(1.0, max(0.0, (x - tx1) / float(tx2 - tx1)))
        val = int(round(frac * 10)) * 10
        self.settings_pending["volume"] = val
        self._settings_sync_status()
        return f'Moved "Volume" slider to {val}% (value set to {val}).'

    def drag_pixel(self, x1: float, y1: float, x2: float, y2: float) -> str:
        """Press at (x1,y1), drag to (x2,y2), release.  Only the Volume slider is draggable."""
        self.n_actions += 1
        self._invalidate()
        xi, yi, xi2, yi2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
        w = self.hit_test(xi, yi)
        if w is None:
            return f"Drag start ({xi},{yi}) hit no control (empty area)."
        if not (w.act and w.act[0] == "settings.slider"):
            return f'Dragged on {w.ax} — no effect (nothing draggable there; only the "Volume" slider can be dragged).'
        ty = w.extra["ty"]
        if not (ty - 24 <= yi <= ty + 24):
            return f"Drag start ({xi},{yi}) is not on the Volume slider track (track is at y {ty})."
        fb = self._slider_set(w, xi2)
        return f'Dragged from ({xi},{yi}) to ({xi2},{yi2}). ' + fb

    def finish(self, summary: str = ""):
        self.done = True
        self.done_summary = summary

    # ------------------------------------------------------------ view (text observation)
    def view(self) -> str:
        lines = [f"App: {APP_NAME[self.app]}"]
        if self.dialog is not None:
            lines.append(f'MODAL DIALOG OPEN: "{self.dialog["title"]}"')
            lines.append("The background is dimmed and blocked; only the dialog controls below respond.")
        elif self.dropdown is not None:
            lines.append("A dropdown menu is open (modal): click one of the options.")
        lines.append("Visible controls:")
        for w in self.layout():
            lines.append(f"- {w.ax}")
        return "\n".join(lines)

    # ------------------------------------------------------------ rendering
    def render(self) -> Image.Image:
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        # top bar (always drawn, even behind dialogs)
        d.rectangle((0, 0, W, 64), fill=NAV_BG)
        d.text((22, 32), "MockOS", font=font(24, "bold"), fill=WHITE, anchor="lm")
        for key, name in APPS:
            cur = key == self.app
            x = 150 + [k for k, _ in APPS].index(key) * 160
            d.rounded_rectangle((x, 12, x + 150, 54), radius=8, fill=NAV_ACTIVE if cur else NAV_BTN)
            d.text((x + 75, 33), name, font=font(19, "bold"), fill=WHITE, anchor="mm")
        # app chrome + page widgets
        self._draw_chrome(d)
        for w in self._layout_page():
            self._draw_widget(d, w)
        # dropdown menu overlay (page stays visible behind a light dim)
        if self.dropdown is not None:
            dim = Image.eval(img, lambda p: int(p * 0.62))
            img = dim
            d = ImageDraw.Draw(img)
            for w in self._layout_dropdown_menu():
                self._draw_widget(d, w)
        # modal dialog overlay
        if self.dialog is not None:
            dim = Image.eval(img, lambda p: int(p * 0.42))
            dim = dim.filter(ImageFilter.GaussianBlur(1.6))
            img = dim
            d = ImageDraw.Draw(img)
            kind = self.dialog["kind"]
            dw = 680 if kind == "rename" else 640
            dh = 330 if kind == "rename" else 260
            x = (W - dw) // 2
            y = (H - dh) // 2
            d.rounded_rectangle((x - 4, y - 4, x + dw + 4, y + dh + 4), radius=18, fill=(15, 23, 42))
            d.rounded_rectangle((x, y, x + dw, y + dh), radius=14, fill=WHITE, outline=PRIMARY, width=3)
            d.text((x + 32, y + 34), self.dialog["title"], font=font(26, "bold"), fill=TEXT, anchor="lm")
            if kind == "rename":
                d.line((x + 28, y + 122, x + dw - 28, y + 122), fill=BORDER, width=1)
            for w in self.layout():
                self._draw_widget(d, w)
        return img

    def _draw_chrome(self, d: ImageDraw.ImageDraw):
        # app cards and static headings
        if self.dialog is not None:
            return
        if self.app == "notes":
            d.rounded_rectangle((24, 80, 384, 776), radius=14, fill=CARD, outline=BORDER, width=2)
            d.rounded_rectangle((408, 80, 1256, 776), radius=14, fill=CARD, outline=BORDER, width=2)
            d.text((44, 104), "Notes", font=font(26, "bold"), fill=TEXT, anchor="lm")
            d.text((432, 104), "Note editor", font=font(26, "bold"), fill=TEXT, anchor="lm")
            d.text((432, 744), "Tip: double-click a field to select all text.", font=font(15), fill=MUTED, anchor="lm")
        elif self.app == "settings":
            d.rounded_rectangle((140, 80, 1140, 776), radius=14, fill=CARD, outline=BORDER, width=2)
            d.text((164, 104), "Settings", font=font(26, "bold"), fill=TEXT, anchor="lm")
        elif self.app == "shop":
            d.rounded_rectangle((220, 80, 1060, 776), radius=14, fill=CARD, outline=BORDER, width=2)
            d.text((244, 104), "Place order", font=font(26, "bold"), fill=TEXT, anchor="lm")
        elif self.app == "files":
            d.rounded_rectangle((140, 80, 1140, 776), radius=14, fill=CARD, outline=BORDER, width=2)
            d.text((164, 104), "Files", font=font(26, "bold"), fill=TEXT, anchor="lm")
        elif self.app == "calculator":
            d.rounded_rectangle((380, 80, 900, 740), radius=14, fill=CARD, outline=BORDER, width=2)
            d.text((404, 710), "Click buttons to compute. Press = for the result.", font=font(16), fill=MUTED, anchor="lm")
        elif self.app == "mail":
            d.rounded_rectangle((220, 80, 1060, 776), radius=14, fill=CARD, outline=BORDER, width=2)
            d.text((244, 104), "New message", font=font(26, "bold"), fill=TEXT, anchor="lm")

    def _draw_widget(self, d: ImageDraw.ImageDraw, w: Widget):
        role = w.role
        if role == "button":
            self._draw_button(d, w)
        elif role == "textfield":
            self._draw_textfield(d, w)
        elif role == "toggle":
            self._draw_toggle(d, w)
        elif role == "radio":
            self._draw_radio(d, w)
        elif role == "checkbox":
            self._draw_checkbox(d, w)
        elif role == "dropdown":
            self._draw_dropdown(d, w)
        elif role == "option":
            self._draw_option(d, w)
        elif role == "row":
            d.rounded_rectangle(w.rect, radius=10, fill=ROW_BG, outline=BORDER, width=2)
            d.text((w.rect[0] + 24, (w.rect[1] + w.rect[3]) // 2), w.label, font=font(21), fill=TEXT, anchor="lm")
        elif role == "display":
            d.rounded_rectangle(w.rect, radius=12, fill=(15, 23, 42))
            d.text((w.rect[2] - 20, (w.rect[1] + w.rect[3]) // 2), w.label, font=font(46, "mono"), fill=(248, 250, 252), anchor="rm")
        elif role == "slider":
            self._draw_slider(d, w)
        elif role == "text":
            self._draw_text(d, w)

    def _draw_button(self, d: ImageDraw.ImageDraw, w: Widget):
        x1, y1, x2, y2 = w.rect
        st = w.style
        if st == "primary":
            fill, outline, txt = PRIMARY, PRIMARY_DARK, WHITE
        elif st == "danger":
            fill, outline, txt = DANGER_BG, DANGER_BORDER, DANGER_TXT
        elif st == "danger_solid":
            fill, outline, txt = DANGER_SOLID, (153, 27, 27), WHITE
        elif st == "op":
            fill, outline, txt = OP_BG, PRIMARY, (30, 64, 175)
        elif st == "selected":
            fill, outline, txt = SEL_BG, PRIMARY, (30, 64, 175)
        elif st in ("row_left", "selected_left"):
            fill = SEL_BG if st == "selected_left" else ROW_BG
            outline = PRIMARY if st == "selected_left" else BORDER
            txt = TEXT
        else:
            fill, outline, txt = SECONDARY, BORDER, TEXT
        radius = 10
        d.rounded_rectangle(w.rect, radius=radius, fill=fill, outline=outline, width=2 if st not in ("primary", "danger_solid") else 1)
        pad = 14
        maxw = (x2 - x1) - 2 * pad
        size = 24 if w.label in ("=", "+", "−", "×", "÷", "C", ".", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9") and x2 - x1 <= 120 else 20
        f = font(size, "bold")
        while d.textlength(w.label, font=f) > maxw and size > 12:
            size -= 1
            f = font(size, "bold")
        if st in ("row_left", "selected_left"):
            d.text((x1 + 16, (y1 + y2) // 2), w.label, font=f, fill=txt, anchor="lm")
        else:
            d.text(((x1 + x2) // 2, (y1 + y2) // 2), w.label, font=f, fill=txt, anchor="mm")

    def _draw_textfield(self, d: ImageDraw.ImageDraw, w: Widget):
        x1, y1, x2, y2 = w.rect
        ex = w.extra
        label = w.label
        if label:
            d.text((x1, y1 + 10), label, font=font(18, "bold"), fill=MUTED, anchor="lm")
        by1 = y1 + 28
        focused = ex.get("focused")
        d.rounded_rectangle((x1, by1, x2, y2), radius=10, fill=WHITE, outline=FOCUS if focused else BORDER, width=3 if focused else 2)
        f = font(21)
        val = w.value
        tx = x1 + 14
        if ex.get("multiline"):
            lines = self._wrap_lines(d, val, f, (x2 - x1) - 28)
            ty = by1 + 12
            for ln in lines[:5]:
                d.text((tx, ty), ln, font=f, fill=TEXT)
                ty += 27
        else:
            ty = (by1 + y2) // 2
            if ex.get("selected") and val:
                tw = d.textlength(val, font=f)
                d.rectangle((tx - 2, ty - 14, tx + tw + 2, ty + 14), fill=(147, 197, 253))
            d.text((tx, ty), val, font=f, fill=TEXT, anchor="lm")
        if focused and not val:
            cx = tx + 2
            d.line((cx, by1 + 12, cx, y2 - 12), fill=FOCUS, width=2)

    @staticmethod
    def _wrap_lines(d: ImageDraw.ImageDraw, text: str, f, maxw: float):
        if not text:
            return []
        words = text.split(" ")
        lines, cur = [], ""
        for wd in words:
            trial = wd if not cur else cur + " " + wd
            if d.textlength(trial, font=f) <= maxw:
                cur = trial
            else:
                if cur:
                    lines.append(cur)
                while d.textlength(wd, font=f) > maxw and len(wd) > 1:
                    # hard split long token
                    k = len(wd)
                    while k > 1 and d.textlength(wd[:k], font=f) > maxw:
                        k -= 1
                    lines.append(wd[:k])
                    wd = wd[k:]
                cur = wd
        if cur:
            lines.append(cur)
        return lines

    def _draw_toggle(self, d: ImageDraw.ImageDraw, w: Widget):
        x1, y1, x2, y2 = w.rect
        on = w.value == "on"
        d.rounded_rectangle(w.rect, radius=10, fill=ROW_BG, outline=BORDER, width=1)
        d.text((x1 + 20, (y1 + y2) // 2), w.label, font=font(22), fill=TEXT, anchor="lm")
        sx1, sx2 = x2 - 124, x2 - 20
        sy1, sy2 = (y1 + y2) // 2 - 22, (y1 + y2) // 2 + 22
        d.rounded_rectangle((sx1, sy1, sx2, sy2), radius=22, fill=(22, 163, 74) if on else (148, 163, 184))
        kr = 16
        kx = sx2 - 24 if on else sx1 + 24
        d.ellipse((kx - kr, (y1 + y2) // 2 - kr, kx + kr, (y1 + y2) // 2 + kr), fill=WHITE)
        d.text((sx1 + 18 if on else sx2 - 18, (y1 + y2) // 2), "ON" if on else "OFF", font=font(14, "bold"), fill=WHITE,
               anchor="lm" if on else "rm")

    def _draw_radio(self, d: ImageDraw.ImageDraw, w: Widget):
        x1, y1, x2, y2 = w.rect
        selected = w.style == "selected"
        d.rounded_rectangle(w.rect, radius=10, fill=SEL_BG if selected else WHITE, outline=PRIMARY if selected else BORDER, width=3 if selected else 2)
        cy = (y1 + y2) // 2
        cx = x1 + 24
        d.ellipse((cx - 10, cy - 10, cx + 10, cy + 10), fill=WHITE, outline=PRIMARY if selected else MUTED, width=2)
        if selected:
            d.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill=PRIMARY)
        d.text((x1 + 46, cy), w.label, font=font(20, "bold" if selected else "regular"), fill=TEXT, anchor="lm")

    def _draw_checkbox(self, d: ImageDraw.ImageDraw, w: Widget):
        x1, y1, x2, y2 = w.rect
        cy = (y1 + y2) // 2
        checked = w.style == "checked"
        d.rounded_rectangle(w.rect, radius=10, fill=WHITE if not checked else (240, 253, 244), outline=BORDER, width=2)
        bx1, by1 = x1 + 16, cy - 16
        d.rounded_rectangle((bx1, by1, bx1 + 32, by1 + 32), radius=6, fill=PRIMARY if checked else WHITE, outline=PRIMARY if checked else MUTED, width=2)
        if checked:
            d.line((bx1 + 7, cy, bx1 + 14, cy + 8), fill=WHITE, width=4)
            d.line((bx1 + 14, cy + 8, bx1 + 26, cy - 8), fill=WHITE, width=4)
        d.text((bx1 + 48, cy), w.label, font=font(21), fill=TEXT, anchor="lm")

    def _draw_dropdown(self, d: ImageDraw.ImageDraw, w: Widget):
        x1, y1, x2, y2 = w.rect
        d.text((x1, y1 + 10), w.label, font=font(18, "bold"), fill=MUTED, anchor="lm")
        by1 = y1 + 28
        d.rounded_rectangle((x1, by1, x2, y2), radius=10, fill=WHITE, outline=BORDER, width=2)
        d.text((x1 + 14, (by1 + y2) // 2), w.value, font=font(20), fill=TEXT, anchor="lm")
        d.polygon([(x2 - 32, (by1 + y2) // 2 - 5), (x2 - 14, (by1 + y2) // 2 - 5), (x2 - 23, (by1 + y2) // 2 + 6)], fill=MUTED)

    def _draw_slider(self, d: ImageDraw.ImageDraw, w: Widget):
        x1, y1, x2, y2 = w.rect
        tx1, tx2, ty = w.extra["tx1"], w.extra["tx2"], w.extra["ty"]
        val = int(w.value)
        d.rounded_rectangle(w.rect, radius=10, fill=ROW_BG, outline=BORDER, width=1)
        d.text((x1 + 20, y1 + 18), f"{w.label}: {val}%", font=font(21), fill=TEXT, anchor="lm")
        d.rounded_rectangle((tx1 - 6, ty - 9, tx2 + 6, ty + 9), radius=9, fill=(203, 213, 225))
        kx = tx1 + (val / 100.0) * (tx2 - tx1)
        d.rounded_rectangle((tx1, ty - 5, max(tx1 + 10, int(kx)), ty + 5), radius=5, fill=PRIMARY)
        d.ellipse((kx - 13, ty - 13, kx + 13, ty + 13), fill=WHITE, outline=PRIMARY, width=3)

    def _draw_option(self, d: ImageDraw.ImageDraw, w: Widget):
        x1, y1, x2, y2 = w.rect
        sel = w.style == "selected"
        d.rounded_rectangle(w.rect, radius=8, fill=SEL_BG if sel else WHITE, outline=PRIMARY if sel else BORDER, width=2)
        d.text((x1 + 16, (y1 + y2) // 2), w.label, font=font(20, "bold" if sel else "regular"), fill=TEXT, anchor="lm")

    def _draw_text(self, d: ImageDraw.ImageDraw, w: Widget):
        x1, y1, x2, y2 = w.rect
        st = w.style
        txt = w.label
        if not txt:
            return
        if st == "status_error":
            f, col, anchor = font(20, "bold"), ERROR, "lm"
        elif st == "status_ok":
            f, col, anchor = font(20, "bold"), SUCCESS, "lm"
        elif st == "normal_bold":
            f, col, anchor = font(18, "bold"), TEXT, "lm"
        elif st == "muted":
            f, col, anchor = font(16), MUTED, "lm"
        elif st == "muted_right":
            f, col, anchor = font(16), MUTED, "rm"
        else:
            f, col, anchor = font(19), TEXT, "lm"
        # wrap long status text into up to 2 lines within the rect
        maxw = (x2 - x1) - 4
        if d.textlength(txt, font=f) > maxw and st in ("status_error", "status_ok", "normal"):
            lines = self._wrap_lines(d, txt, f, maxw)
            ty = y1 + 18
            for ln in lines[:3]:
                d.text((x1, ty), ln, font=f, fill=col, anchor="lm")
                ty += 26
        else:
            if anchor == "rm":
                d.text((x2, (y1 + y2) // 2), txt, font=f, fill=col, anchor="rm")
            else:
                d.text((x1, (y1 + y2) // 2), txt, font=f, fill=col, anchor="lm")

    # ------------------------------------------------------------ screenshot
    def screenshot_png(self) -> bytes:
        if self._png_cache is None:
            img = self.render()
            buf = io.BytesIO()
            img.save(buf, format="PNG", optimize=False)
            self._png_cache = buf.getvalue()
        return self._png_cache

    def save_screenshot(self, path: str):
        self.render().save(path)