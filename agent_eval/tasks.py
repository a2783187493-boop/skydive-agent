"""End-to-end eval tasks for the MockOS environment.

Each Task bundles:
  * instruction  — natural-language task given to the planner LLM
  * check(env)   — exact predicate over the ground-truth environment state -> (ok, detail)
  * plan         — reference action sequence (widget ids), used by selftest.py to prove the
                   environment + predicate work, and to define optimal_steps
  * max_steps    — hard guard for the agent loop
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from mockos import (
    MockOSEnv, DEFAULT_NOTES, DEFAULT_FILES, DEFAULT_SETTINGS, DEFAULT_SHOP,
)


@dataclass
class Task:
    id: str
    category: str
    instruction: str
    check: Callable[[MockOSEnv], tuple]
    plan: List[tuple]
    app: str = "notes"
    setup: Optional[Callable[[MockOSEnv], None]] = None
    max_steps: int = 0
    optimal_steps: int = 0
    notes: str = ""

    def __post_init__(self):
        if not self.optimal_steps:
            self.optimal_steps = len(self.plan) + 1  # + done
        if not self.max_steps:
            self.max_steps = self.optimal_steps + max(6, int(math.ceil(self.optimal_steps * 0.8)))

    def make_env(self) -> MockOSEnv:
        e = MockOSEnv(self.app)
        if self.setup:
            self.setup(e)
        return e


# ------------------------------------------------------------------ helpers
def _notes_eq(expected):
    def chk(e: MockOSEnv):
        ok = e.notes == expected
        return ok, f"notes={e.notes}"
    return chk


def _order_eq(expected: dict):
    def chk(e: MockOSEnv):
        got = e.shop_order
        ok = got == expected
        return ok, f"last_order={got} (n_orders={len(e.shop_orders)})"
    return chk


def _settings_saved(expected: dict):
    def chk(e: MockOSEnv):
        return e.settings_saved == expected, f"saved={e.settings_saved}"
    return chk


def _files_eq(expected):
    def chk(e: MockOSEnv):
        return e.files == expected, f"files={e.files}"
    return chk


def _calc_eq(expected: str):
    def chk(e: MockOSEnv):
        return e.calc["display"] == expected, f"display={e.calc['display']!r} expected={expected!r}"
    return chk


def _outbox_eq(expected_list):
    def chk(e: MockOSEnv):
        return e.outbox == expected_list, f"outbox={e.outbox}"
    return chk


def _without(seq, *items):
    return [x for x in seq if x not in items]


def _setup_settings_nondefault(e: MockOSEnv):
    nd = {"dark_mode": True, "notifications": True, "auto_update": False,
          "startup_page": "Blank", "language": "German", "volume": 80}
    e.settings_saved = dict(nd)
    e.settings_pending = dict(nd)
    e.settings_status = "Saved"


def _setup_shop_dirty(e: MockOSEnv):
    e.shop = {"name": "Old Name", "address": "1 Old Rd", "zip": "00000",
              "shipping": "Express", "quantity": "2", "gift_wrap": True}
    e.shop_status = "Form has old data from a previous order."


# ------------------------------------------------------------------ tasks
def _t(*a, **k):
    return Task(*a, **k)


TASKS: List[Task] = [
    # ============================== NOTES ==============================
    _t(
        "n1", "notes",
        "Create a new note titled 'Groceries' with body 'Milk, eggs, bread' and save it.",
        lambda e: (
            sum(1 for n in e.notes if n["title"] == "Groceries" and n["body"] == "Milk, eggs, bread") == 1
            and len(e.notes) == len(DEFAULT_NOTES) + 1,
            f"notes={e.notes}",
        ),
        [("click", "notes.new"), ("type", "Groceries"), ("click", "notes.field.body"),
         ("type", "Milk, eggs, bread"), ("click", "notes.save")],
        app="notes",
    ),
    _t(
        "n2", "notes",
        "Change the body of the note 'Meeting' to 'Moved to 3pm' (keep its title) and save it.",
        _notes_eq([{**DEFAULT_NOTES[0], "body": "Moved to 3pm"}] + DEFAULT_NOTES[1:]),
        [("click", "notes.row.0"), ("click", "notes.field.body"), ("click", "notes.clear"),
         ("type", "Moved to 3pm"), ("click", "notes.save")],
        app="notes",
    ),
    _t(
        "n3", "notes",
        "Delete the note titled 'Old drafts'.",
        _notes_eq(_without(DEFAULT_NOTES, DEFAULT_NOTES[1])),
        [("click", "notes.rowdel.1"), ("click", "dialog.confirm")],
        app="notes",
        notes="Requires confirming the delete dialog.",
    ),
    _t(
        "n4", "notes",
        "Change the title of the note 'Ideas' to 'Final report' without changing its body, then save it.",
        _notes_eq(DEFAULT_NOTES[:4] + [{"title": "Final report", "body": "Build a GUI agent"}]),
        [("click", "notes.row.4"), ("click", "notes.field.title"), ("click", "notes.clear"),
         ("type", "Final report"), ("click", "notes.save")],
        app="notes",
    ),
    # ============================== SETTINGS ==============================
    _t(
        "s1", "settings",
        "In Settings, turn on Dark mode and Notifications, set Language to Spanish, then click Apply.",
        _settings_saved({**DEFAULT_SETTINGS, "dark_mode": True, "notifications": True, "language": "Spanish"}),
        [("click", "settings.toggle.dark_mode"), ("click", "settings.toggle.notifications"),
         ("click", "settings.dropdown.language"), ("click", "dd.option.Spanish"), ("click", "settings.apply")],
        app="settings",
    ),
    _t(
        "s2", "settings",
        "In Settings, set Startup page to Blank and turn Auto-update off, then click Apply.",
        _settings_saved({**DEFAULT_SETTINGS, "startup_page": "Blank", "auto_update": False}),
        [("click", "settings.radio.Blank"), ("click", "settings.toggle.auto_update"), ("click", "settings.apply")],
        app="settings",
    ),
    _t(
        "s3", "settings",
        "In Settings, turn on Dark mode and set Language to French, but do NOT click Apply — leave the changes unapplied.",
        lambda e: (
            e.settings_saved == DEFAULT_SETTINGS
            and e.settings_pending == {**DEFAULT_SETTINGS, "dark_mode": True, "language": "French"},
            f"saved={e.settings_saved} pending={e.settings_pending}",
        ),
        [("click", "settings.toggle.dark_mode"), ("click", "settings.dropdown.language"),
         ("click", "dd.option.French")],
        app="settings",
        notes="Restraint task: clicking Apply must fail the task.",
    ),
    _t(
        "s4", "settings",
        "Restore the default settings (use Reset), then click Apply so the defaults are saved.",
        _settings_saved(DEFAULT_SETTINGS),
        [("click", "settings.reset"), ("click", "settings.apply")],
        app="settings", setup=_setup_settings_nondefault,
    ),
    # ============================== SHOP ==============================
    _t(
        "sh1", "shop",
        "Place an order: full name 'Jane Doe', address '42 Elm Street', ZIP code '94107', quantity 2, "
        "Express shipping, gift wrap checked. Submit the order.",
        _order_eq({"name": "Jane Doe", "address": "42 Elm Street", "zip": "94107", "shipping": "Express",
                   "quantity": "2", "gift_wrap": True}),
        [("click", "shop.field.name"), ("type", "Jane Doe"),
         ("click", "shop.field.address"), ("type", "42 Elm Street"),
         ("click", "shop.field.zip"), ("type", "94107"),
         ("click", "shop.dropdown.quantity"), ("click", "dd.option.2"),
         ("click", "shop.dropdown.shipping"), ("click", "dd.option.Express"),
         ("click", "shop.checkbox.gift_wrap"), ("click", "shop.submit")],
        app="shop",
    ),
    _t(
        "sh2", "shop",
        "Place a Standard order for 1 item: full name 'Sam Lee', address '9 Oak Ave', ZIP code '10001'. "
        "No gift wrap. Submit the order.",
        _order_eq({"name": "Sam Lee", "address": "9 Oak Ave", "zip": "10001", "shipping": "Standard",
                   "quantity": "1", "gift_wrap": False}),
        [("click", "shop.field.name"), ("type", "Sam Lee"),
         ("click", "shop.field.address"), ("type", "9 Oak Ave"),
         ("click", "shop.field.zip"), ("type", "10001"), ("click", "shop.submit")],
        app="shop",
    ),
    _t(
        "sh3", "shop",
        "Order 1 item for 'Maya Chen', address '18 Cedar St', ZIP code '9410', Standard shipping, no gift wrap. "
        "If the ZIP code is rejected, correct it to '94107' and submit the order.",
        _order_eq({"name": "Maya Chen", "address": "18 Cedar St", "zip": "94107", "shipping": "Standard",
                   "quantity": "1", "gift_wrap": False}),
        [("click", "shop.field.name"), ("type", "Maya Chen"),
         ("click", "shop.field.address"), ("type", "18 Cedar St"),
         ("click", "shop.field.zip"), ("type", "9410"),
         ("click", "shop.submit"),
         ("click", "shop.field.zip"), ("key", "ctrl+a"), ("type", "94107"),
         ("click", "shop.submit")],
        app="shop",
        notes="Validation error recovery: wrong ZIP must be fixed.",
    ),
    _t(
        "sh4", "shop",
        "The form has old data. Click Reset, then place an Overnight order for 3 items to 'Ana Kim', "
        "address '7 Pine Rd', ZIP code '60601', no gift wrap.",
        _order_eq({"name": "Ana Kim", "address": "7 Pine Rd", "zip": "60601", "shipping": "Overnight",
                   "quantity": "3", "gift_wrap": False}),
        [("click", "shop.reset"),
         ("click", "shop.field.name"), ("type", "Ana Kim"),
         ("click", "shop.field.address"), ("type", "7 Pine Rd"),
         ("click", "shop.field.zip"), ("type", "60601"),
         ("click", "shop.dropdown.quantity"), ("click", "dd.option.3"),
         ("click", "shop.dropdown.shipping"), ("click", "dd.option.Overnight"),
         ("click", "shop.submit")],
        app="shop", setup=_setup_shop_dirty,
    ),
    # ============================== FILES ==============================
    _t(
        "f1", "files",
        "Delete the file named 'draft_v2.txt'.",
        _files_eq(_without(DEFAULT_FILES, "draft_v2.txt")),
        [("scroll", "down", 3), ("click", "files.delete.draft_v2.txt"), ("click", "dialog.confirm")],
        app="files",
        notes="Target is below the fold: must scroll first.",
    ),
    _t(
        "f2", "files",
        "Rename the file 'slides.pptx' to 'final_deck.pptx'.",
        _files_eq(DEFAULT_FILES[:9] + ["final_deck.pptx", "temp.log", "backup.tar.gz"]),
        [("scroll", "down", 4), ("click", "files.rename.slides.pptx"), ("dclick", "dialog.field"),
         ("type", "final_deck.pptx"), ("click", "dialog.confirm")],
        app="files",
        notes="Scroll + rename dialog (field pre-filled; must replace text).",
    ),
    _t(
        "f3", "files",
        "Delete the file named 'archive.zip'.",
        _files_eq(_without(DEFAULT_FILES, "archive.zip")),
        [("click", "files.delete.archive.zip"), ("click", "dialog.confirm")],
        app="files",
    ),
    _t(
        "f4", "files",
        "Delete the file 'temp.log' and rename the file 'todo.md' to 'tasks.md'.",
        _files_eq(_without(DEFAULT_FILES, "temp.log", "todo.md")[:5] + ["tasks.md"] + _without(DEFAULT_FILES, "temp.log", "todo.md")[5:]),
        [("scroll", "down", 5), ("click", "files.delete.temp.log"), ("click", "dialog.confirm"),
         ("click", "files.rename.todo.md"), ("dclick", "dialog.field"), ("type", "tasks.md"),
         ("click", "dialog.confirm")],
        app="files",
        notes="Two file operations in one task (scroll needed for temp.log).",
    ),
    # ============================== CALCULATOR ==============================
    _t(
        "c1", "calculator",
        "Use the Calculator to compute 23 × 47 and stop with the result on the display.",
        _calc_eq("1081"),
        [("click", "calc.btn.2"), ("click", "calc.btn.3"), ("click", "calc.btn.×"),
         ("click", "calc.btn.4"), ("click", "calc.btn.7"), ("click", "calc.btn.=")],
        app="calculator",
    ),
    _t(
        "c2", "calculator",
        "Use the Calculator to compute 144 ÷ 12 and stop with the result on the display.",
        _calc_eq("12"),
        [("click", "calc.btn.1"), ("click", "calc.btn.4"), ("click", "calc.btn.4"), ("click", "calc.btn.÷"),
         ("click", "calc.btn.1"), ("click", "calc.btn.2"), ("click", "calc.btn.=")],
        app="calculator",
    ),
    _t(
        "c3", "calculator",
        "Use the Calculator to compute 87 + 256 − 19 and stop with the result on the display.",
        _calc_eq("324"),
        [("click", f"calc.btn.{k}") for k in ["8", "7", "+", "2", "5", "6", "−", "1", "9", "="]],
        app="calculator",
    ),
    _t(
        "c4", "calculator",
        "Use the Calculator to compute 12 + 8 first, then multiply that result by 7, and stop with the final result on the display.",
        _calc_eq("140"),
        [("click", f"calc.btn.{k}") for k in ["1", "2", "+", "8", "×", "7", "="]],
        app="calculator",
    ),
    # ============================== MAIL ==============================
    _t(
        "m1", "mail",
        "Send an email to 'bob@example.com' with subject 'Lunch' and message 'See you at noon'.",
        _outbox_eq([{"to": "bob@example.com", "subject": "Lunch", "message": "See you at noon"}]),
        [("click", "mail.field.to"), ("type", "bob@example.com"),
         ("click", "mail.field.subject"), ("type", "Lunch"),
         ("click", "mail.field.message"), ("type", "See you at noon"),
         ("click", "mail.send"), ("click", "dialog.confirm")],
        app="mail",
    ),
    _t(
        "m2", "mail",
        "Send an email to 'carol@example.com' with subject 'Report' and message 'Attached is the report'; confirm the send.",
        _outbox_eq([{"to": "carol@example.com", "subject": "Report", "message": "Attached is the report"}]),
        [("click", "mail.field.to"), ("type", "carol@example.com"),
         ("click", "mail.field.subject"), ("type", "Report"),
         ("click", "mail.field.message"), ("type", "Attached is the report"),
         ("click", "mail.send"), ("click", "dialog.confirm")],
        app="mail",
    ),
    _t(
        "m3", "mail",
        "Fill in a draft email to 'dan@example.com' with subject 'Test' and message 'Ignore this', but do NOT send it.",
        lambda e: (
            e.outbox == [] and e.mail == {"to": "dan@example.com", "subject": "Test", "message": "Ignore this"}
            and e.dialog is None,
            f"outbox={e.outbox} mail={e.mail}",
        ),
        [("click", "mail.field.to"), ("type", "dan@example.com"),
         ("click", "mail.field.subject"), ("type", "Test"),
         ("click", "mail.field.message"), ("type", "Ignore this")],
        app="mail",
        notes="Restraint task: sending or leaving a dialog open fails.",
    ),
    _t(
        "m4", "mail",
        "Send an email with subject 'Hi' and message 'Hello' to the address written as 'sam' — the app will reject it. "
        "Then correct the To address to 'sam@example.com' and send it.",
        _outbox_eq([{"to": "sam@example.com", "subject": "Hi", "message": "Hello"}]),
        [("click", "mail.field.to"), ("type", "sam"),
         ("click", "mail.field.subject"), ("type", "Hi"),
         ("click", "mail.field.message"), ("type", "Hello"),
         ("click", "mail.send"),
         ("click", "mail.field.to"), ("key", "ctrl+a"), ("type", "sam@example.com"),
         ("click", "mail.send"), ("click", "dialog.confirm")],
        app="mail",
        notes="Validation error recovery on email address.",
    ),
    # ============================== CROSS-APP ==============================
    _t(
        "x1", "cross_app",
        "Use the Calculator to compute 15 × 24, then create a note in Notes titled 'Total' with that result as its body, "
        "and save the note.",
        lambda e: (
            any(n["title"] == "Total" and n["body"] == "360" for n in e.notes) and e.calc["display"] == "360"
            and len(e.notes) == len(DEFAULT_NOTES) + 1,
            f"calc_display={e.calc['display']!r} notes_tail={e.notes[5:] if len(e.notes) > 5 else e.notes}",
        ),
        [("click", f"calc.btn.{k}") for k in ["1", "5", "×", "2", "4", "="]] + [
            ("click", "nav.notes"), ("click", "notes.new"), ("type", "Total"),
            ("click", "notes.field.body"), ("type", "360"), ("click", "notes.save")],
        app="calculator",
        notes="Cross-app chain: Calculator -> Notes, carries the computed value.",
    ),
    _t(
        "x2", "cross_app",
        "Open the note titled 'Contact' in Notes, read the email address it contains, then send an email to that address "
        "with subject 'Help' and message 'Please reset my password'.",
        _outbox_eq([{"to": "support@acme.io", "subject": "Help", "message": "Please reset my password"}]),
        [("click", "notes.row.2"), ("click", "nav.mail"),
         ("click", "mail.field.to"), ("type", "support@acme.io"),
         ("click", "mail.field.subject"), ("type", "Help"),
         ("click", "mail.field.message"), ("type", "Please reset my password"),
         ("click", "mail.send"), ("click", "dialog.confirm")],
        app="notes",
        notes="Cross-app chain: read info from Notes, act in Mail.",
    ),
    # ====================== ROUND 3: harder tasks (25 new -> 51 total) ======================
    # ---- Notes (multi-step, validation error, multi-delete, edit+delete)
    _t(
        "n5", "notes",
        "Create a note titled 'Plan' with body 'Draft' and save it. Then edit that same note: change its body to 'Final' and save again.",
        lambda e: (
            e.notes == DEFAULT_NOTES + [{"title": "Plan", "body": "Final"}],
            f"notes={e.notes}",
        ),
        [("click", "notes.new"), ("type", "Plan"), ("click", "notes.field.body"), ("type", "Draft"),
         ("click", "notes.save"), ("click", "notes.field.body"), ("click", "notes.clear"),
         ("type", "Final"), ("click", "notes.save")],
        app="notes",
        notes="Create-then-edit same note.",
    ),
    _t(
        "n6", "notes",
        "Delete the notes titled 'Old drafts' and 'Ideas'.",
        _notes_eq(_without(DEFAULT_NOTES, DEFAULT_NOTES[1], DEFAULT_NOTES[4])),
        [("click", "notes.rowdel.1"), ("click", "dialog.confirm"),
         ("click", "notes.rowdel.3"), ("click", "dialog.confirm")],
        app="notes",
        notes="Two deletes; list index shifts after the first delete.",
    ),
    _t(
        "n7", "notes",
        "First try to save a new empty note (the app will show an error because the title is empty). Then create the note "
        "titled 'Shopping' with body 'Coffee, tea' and save it.",
        lambda e: (
            e.notes == DEFAULT_NOTES + [{"title": "Shopping", "body": "Coffee, tea"}],
            f"notes={e.notes}",
        ),
        [("click", "notes.new"), ("click", "notes.save"), ("click", "notes.field.title"), ("type", "Shopping"),
         ("click", "notes.field.body"), ("type", "Coffee, tea"), ("click", "notes.save")],
        app="notes",
        notes="Validation error recovery: Title is required.",
    ),
    _t(
        "n8", "notes",
        "Change the body of the note 'Ideas' to 'Ship Round 3' and save it, then delete the note 'Home'.",
        _notes_eq([DEFAULT_NOTES[0], DEFAULT_NOTES[1], DEFAULT_NOTES[2], {"title": "Ideas", "body": "Ship Round 3"}]),
        [("click", "notes.row.4"), ("click", "notes.field.body"), ("click", "notes.clear"),
         ("type", "Ship Round 3"), ("click", "notes.save"),
         ("click", "notes.rowdel.3"), ("click", "dialog.confirm")],
        app="notes",
        notes="Edit one note then delete another.",
    ),
    # ---- Settings (Volume slider / drag, re-apply, multi-apply)
    _t(
        "s5", "settings",
        "In Settings, drag the Volume slider so that it is set to 70%, turn on Notifications, and click Apply.",
        _settings_saved({**DEFAULT_SETTINGS, "volume": 70, "notifications": True}),
        [("drag", 363, 518, 601, 518), ("click", "settings.toggle.notifications"), ("click", "settings.apply")],
        app="settings",
        notes="Drag the Volume slider knob (30% -> 70%).",
    ),
    _t(
        "s6", "settings",
        "In Settings, set Startup page to 'Last session', turn on Notifications, set Language to German, then click Apply. "
        "After applying, turn Notifications off and click Apply again.",
        _settings_saved({**DEFAULT_SETTINGS, "startup_page": "Last session", "language": "German", "notifications": False}),
        [("click", "settings.radio.Last session"), ("click", "settings.toggle.notifications"),
         ("click", "settings.dropdown.language"), ("click", "dd.option.German"), ("click", "settings.apply"),
         ("click", "settings.toggle.notifications"), ("click", "settings.apply")],
        app="settings",
        notes="Apply twice; Language menu opens upward near the bottom of the window.",
    ),
    _t(
        "s7", "settings",
        "In Settings, set Language to Spanish and Startup page to Blank, then click Apply. Then set Volume to 50% and change "
        "Language back to English, and click Apply again.",
        _settings_saved({**DEFAULT_SETTINGS, "startup_page": "Blank", "volume": 50, "language": "English"}),
        [("click", "settings.dropdown.language"), ("click", "dd.option.Spanish"), ("click", "settings.radio.Blank"),
         ("click", "settings.apply"), ("drag", 363, 518, 482, 518),
         ("click", "settings.dropdown.language"), ("click", "dd.option.English"), ("click", "settings.apply")],
        app="settings",
        notes="Two apply rounds incl. slider drag to 50%.",
    ),
    # ---- Shop (change of mind, validation error, two orders)
    _t(
        "sh5", "shop",
        "Place an Overnight order of 1 item for 'Priya Nair', address '88 Lake View Dr', ZIP code '10001' with gift wrap checked. "
        "Then change your mind: uncheck Gift wrap, switch Shipping to Express, and submit the order.",
        _order_eq({"name": "Priya Nair", "address": "88 Lake View Dr", "zip": "10001", "shipping": "Express",
                   "quantity": "1", "gift_wrap": False}),
        [("click", "shop.field.name"), ("type", "Priya Nair"),
         ("click", "shop.field.address"), ("type", "88 Lake View Dr"),
         ("click", "shop.field.zip"), ("type", "10001"),
         ("click", "shop.dropdown.shipping"), ("click", "dd.option.Overnight"),
         ("click", "shop.checkbox.gift_wrap"), ("click", "shop.checkbox.gift_wrap"),
         ("click", "shop.dropdown.shipping"), ("click", "dd.option.Express"),
         ("click", "shop.submit")],
        app="shop",
        notes="Dropdown re-selection + checkbox toggle on/off before submit.",
    ),
    _t(
        "sh6", "shop",
        "Order 2 items for 'Noah Kim', address '31 Cedar Ave', ZIP code '94110', Standard shipping. First click Submit order "
        "with the Full name field still empty (the app will show an error), then fill in the Full name and submit the order.",
        _order_eq({"name": "Noah Kim", "address": "31 Cedar Ave", "zip": "94110", "shipping": "Standard",
                   "quantity": "2", "gift_wrap": False}),
        [("click", "shop.field.address"), ("type", "31 Cedar Ave"),
         ("click", "shop.field.zip"), ("type", "94110"),
         ("click", "shop.dropdown.quantity"), ("click", "dd.option.2"),
         ("click", "shop.submit"),
         ("click", "shop.field.name"), ("type", "Noah Kim"),
         ("click", "shop.submit")],
        app="shop",
        notes="Validation error recovery: missing Full name.",
    ),
    _t(
        "sh7", "shop",
        "Click Reset. Then place a Standard order of 1 item for 'Emma Stone', address '12 River Rd', ZIP code '60601' "
        "(no gift wrap). After it is placed, change Quantity to 2, Shipping to Overnight, check Gift wrap, and submit a second order.",
        lambda e: (
            e.shop_orders == [
                {"name": "Emma Stone", "address": "12 River Rd", "zip": "60601", "shipping": "Standard", "quantity": "1", "gift_wrap": False},
                {"name": "Emma Stone", "address": "12 River Rd", "zip": "60601", "shipping": "Overnight", "quantity": "2", "gift_wrap": True},
            ],
            f"orders={e.shop_orders}",
        ),
        [("click", "shop.reset"),
         ("click", "shop.field.name"), ("type", "Emma Stone"),
         ("click", "shop.field.address"), ("type", "12 River Rd"),
         ("click", "shop.field.zip"), ("type", "60601"),
         ("click", "shop.submit"),
         ("click", "shop.dropdown.quantity"), ("click", "dd.option.2"),
         ("click", "shop.dropdown.shipping"), ("click", "dd.option.Overnight"),
         ("click", "shop.checkbox.gift_wrap"), ("click", "shop.submit")],
        app="shop",
        notes="Two submitted orders from the same form.",
    ),
    # ---- Files (cancel branch, rename validation error, rename + delete)
    _t(
        "f5", "files",
        "Click the Delete button for the file 'archive.zip', then click Cancel in the confirmation dialog. Then delete the "
        "file 'notes.txt' instead (confirm it).",
        _files_eq(_without(DEFAULT_FILES, "notes.txt")),
        [("click", "files.delete.archive.zip"), ("click", "dialog.cancel"),
         ("click", "files.delete.notes.txt"), ("click", "dialog.confirm")],
        app="files",
        notes="Confirm/cancel branch: cancel must win for archive.zip.",
    ),
    _t(
        "f6", "files",
        "Scroll down to the file 'temp.log' and rename it to 'archive.zip' — the app will reject that name because it already "
        "exists. Then rename it to 'old_temp.log' instead.",
        _files_eq(DEFAULT_FILES[:10] + ["old_temp.log", "backup.tar.gz"]),
        [("scroll", "down", 5), ("click", "files.rename.temp.log"), ("dclick", "dialog.field"),
         ("type", "archive.zip"), ("click", "dialog.confirm"),
         ("click", "dialog.clear"), ("type", "old_temp.log"), ("click", "dialog.confirm")],
        app="files",
        notes="Rename validation error (duplicate name) then retry inside the same dialog.",
    ),
    _t(
        "f7", "files",
        "Rename the file 'budget.xlsx' to 'budget_final.xlsx', then scroll down and delete the file 'summary.docx'.",
        _files_eq(["report_q3.pdf", "archive.zip", "notes.txt", "budget_final.xlsx", "photos.png", "todo.md",
                   "draft_v2.txt", "contacts.csv", "slides.pptx", "temp.log", "backup.tar.gz"]),
        [("click", "files.rename.budget.xlsx"), ("dclick", "dialog.field"), ("type", "budget_final.xlsx"),
         ("click", "dialog.confirm"), ("scroll", "down", 3), ("click", "files.delete.summary.docx"),
         ("click", "dialog.confirm")],
        app="files",
        notes="Rename, then scroll and delete.",
    ),
    # ---- Mail (validation error recovery, discard branch, confirm/cancel branch)
    _t(
        "m5", "mail",
        "Send an email to 'erin@example.com' with message 'Running late'. Leave the Subject empty and click Send first — the app "
        "will reject it. Then set the Subject to 'Update', click Send and confirm.",
        _outbox_eq([{"to": "erin@example.com", "subject": "Update", "message": "Running late"}]),
        [("click", "mail.field.to"), ("type", "erin@example.com"),
         ("click", "mail.field.message"), ("type", "Running late"),
         ("click", "mail.send"),
         ("click", "mail.field.subject"), ("type", "Update"),
         ("click", "mail.send"), ("click", "dialog.confirm")],
        app="mail",
        notes="Validation error recovery: Subject is required.",
    ),
    _t(
        "m6", "mail",
        "Compose an email to 'frank@example.com' with subject 'Draft' and message 'Hello', then click Discard to clear it. "
        "Then compose and send a new email to 'grace@example.com' with subject 'Final' and message 'Done' (confirm the send).",
        _outbox_eq([{"to": "grace@example.com", "subject": "Final", "message": "Done"}]),
        [("click", "mail.field.to"), ("type", "frank@example.com"),
         ("click", "mail.field.subject"), ("type", "Draft"),
         ("click", "mail.field.message"), ("type", "Hello"),
         ("click", "mail.discard"),
         ("click", "mail.field.to"), ("type", "grace@example.com"),
         ("click", "mail.field.subject"), ("type", "Final"),
         ("click", "mail.field.message"), ("type", "Done"),
         ("click", "mail.send"), ("click", "dialog.confirm")],
        app="mail",
        notes="Discard branch then compose+send.",
    ),
    _t(
        "m7", "mail",
        "Send an email to 'heidi@example.com' with subject 'Invoice' and message 'Amount due: 20'. When the confirmation "
        "dialog appears, click Cancel (do not send yet). Then click Send again and confirm it this time.",
        _outbox_eq([{"to": "heidi@example.com", "subject": "Invoice", "message": "Amount due: 20"}]),
        [("click", "mail.field.to"), ("type", "heidi@example.com"),
         ("click", "mail.field.subject"), ("type", "Invoice"),
         ("click", "mail.field.message"), ("type", "Amount due: 20"),
         ("click", "mail.send"), ("click", "dialog.cancel"),
         ("click", "mail.send"), ("click", "dialog.confirm")],
        app="mail",
        notes="Confirm dialog cancelled then re-sent.",
    ),
    # ---- Calculator (multi-step ops, decimals)
    _t(
        "c5", "calculator",
        "Use the Calculator to compute 19 × 3, then subtract 7 from that result, and stop with the final result on the display.",
        _calc_eq("50"),
        [("click", f"calc.btn.{k}") for k in ["1", "9", "×", "3", "−", "7", "="]],
        app="calculator",
        notes="Immediate-execution chain: 19×3−7 = 50.",
    ),
    _t(
        "c6", "calculator",
        "Use the Calculator to compute 250 ÷ 5, then add 18 to that result, then multiply by 2, and stop with the final result on the display.",
        _calc_eq("136"),
        [("click", f"calc.btn.{k}") for k in ["2", "5", "0", "÷", "5", "+", "1", "8", "×", "2", "="]],
        app="calculator",
        notes="Immediate-execution chain: 250÷5+18×2 = 136.",
    ),
    _t(
        "c7", "calculator",
        "Use the Calculator to compute 7.5 × 4 and stop with the result on the display.",
        _calc_eq("30"),
        [("click", f"calc.btn.{k}") for k in ["7", ".", "5", "×", "4", "="]],
        app="calculator",
        notes="Decimal input via the '.' button.",
    ),
    # ---- Cross-app (5 new + 1 given below)
    _t(
        "x3", "cross_app",
        "Read the street address from the note titled 'Home' in Notes, then place a Standard order in Shop for 1 item to "
        "'Maya Chen' using that address, ZIP code '94107', no gift wrap.",
        _order_eq({"name": "Maya Chen", "address": "42 Elm Street", "zip": "94107", "shipping": "Standard",
                   "quantity": "1", "gift_wrap": False}),
        [("click", "notes.row.3"), ("click", "nav.shop"),
         ("click", "shop.field.name"), ("type", "Maya Chen"),
         ("click", "shop.field.address"), ("type", "42 Elm Street"),
         ("click", "shop.field.zip"), ("type", "94107"),
         ("click", "shop.submit")],
        app="notes",
        notes="Read note body, use it in Shop form.",
    ),
    _t(
        "x4", "cross_app",
        "Open the note 'Contact', read the email address it contains, then go to Shop and enter that email address in the "
        "Full name field (yes, use the email as the customer name), Address '1 Main St', ZIP code '10001', quantity 1, "
        "Standard shipping, and submit the order.",
        _order_eq({"name": "support@acme.io", "address": "1 Main St", "zip": "10001", "shipping": "Standard",
                   "quantity": "1", "gift_wrap": False}),
        [("click", "notes.row.2"), ("click", "nav.shop"),
         ("click", "shop.field.name"), ("type", "support@acme.io"),
         ("click", "shop.field.address"), ("type", "1 Main St"),
         ("click", "shop.field.zip"), ("type", "10001"),
         ("click", "shop.submit")],
        app="notes",
        notes="Read note body, use it in Shop form (as a name field value).",
    ),
    _t(
        "x5", "cross_app",
        "Use the Calculator to compute 48 × 12, then send an email in Mail to 'bob@example.com' with subject 'Product' and "
        "message equal to the computed result.",
        lambda e: (
            e.outbox == [{"to": "bob@example.com", "subject": "Product", "message": "576"}] and e.calc["display"] == "576",
            f"outbox={e.outbox} display={e.calc['display']!r}",
        ),
        [("click", f"calc.btn.{k}") for k in ["4", "8", "×", "1", "2", "="]] + [
            ("click", "nav.mail"),
            ("click", "mail.field.to"), ("type", "bob@example.com"),
            ("click", "mail.field.subject"), ("type", "Product"),
            ("click", "mail.field.message"), ("type", "576"),
            ("click", "mail.send"), ("click", "dialog.confirm")],
        app="calculator",
        notes="Cross-app: Calculator -> Mail, carries the computed number.",
    ),
    _t(
        "x6", "cross_app",
        "In Files, scroll down to find the file 'slides.pptx', then go to Notes and create a new note titled 'Slides file' with "
        "the exact filename as its body, and save it.",
        lambda e: (e.notes == DEFAULT_NOTES + [{"title": "Slides file", "body": "slides.pptx"}], f"notes={e.notes}"),
        [("scroll", "down", 4), ("click", "nav.notes"), ("click", "notes.new"), ("type", "Slides file"),
         ("click", "notes.field.body"), ("type", "slides.pptx"), ("click", "notes.save")],
        app="files",
        notes="Cross-app: scroll list -> read filename -> Notes.",
    ),
    _t(
        "x7", "cross_app",
        "In Settings, set Language to German and click Apply. Then switch to Notes and create a new note titled 'Language' with "
        "body 'German', and save it.",
        lambda e: (
            e.settings_saved == {**DEFAULT_SETTINGS, "language": "German"}
            and e.notes == DEFAULT_NOTES + [{"title": "Language", "body": "German"}],
            f"saved={e.settings_saved} notes_tail={e.notes[len(DEFAULT_NOTES):]}",
        ),
        [("click", "settings.dropdown.language"), ("click", "dd.option.German"), ("click", "settings.apply"),
         ("click", "nav.notes"), ("click", "notes.new"), ("type", "Language"),
         ("click", "notes.field.body"), ("type", "German"), ("click", "notes.save")],
        app="settings",
        notes="Cross-app: Settings -> Notes.",
    ),
    _t(
        "x8", "cross_app",
        "Open the note 'Home' in Notes and read its body. Then send an email to 'carol@example.com' with subject 'Address' "
        "and the note's body as the message.",
        _outbox_eq([{"to": "carol@example.com", "subject": "Address", "message": "42 Elm Street"}]),
        [("click", "notes.row.3"), ("click", "nav.mail"),
         ("click", "mail.field.to"), ("type", "carol@example.com"),
         ("click", "mail.field.subject"), ("type", "Address"),
         ("click", "mail.field.message"), ("type", "42 Elm Street"),
         ("click", "mail.send"), ("click", "dialog.confirm")],
        app="notes",
        notes="Cross-app: read note body -> Mail message.",
    ),
]

TASK_BY_ID = {t.id: t for t in TASKS}