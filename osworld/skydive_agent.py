"""Skydive agent adapter for OSWorld v1 (pyautogui action space).

Plugs our MockOS agent loop pieces (scratch/agent_eval/llm.py: Qwen4Client planner,
SolfanGrounder vision grounder, parse_action) into OSWorld's agent interface:

    agent.reset(runtime_logger=None, vm_ip=None)
    response, actions = agent.predict(instruction, obs)
        obs['screenshot'] -> PNG bytes (1920x1080 after vmctl.set_resolution)
        obs['accessibility_tree'] -> AT-SPI XML string (when require_a11y_tree=True)
        actions -> list of pyautogui command strings understood by DesktopEnv.step()
                   e.g. "pyautogui.click(812, 446)", "pyautogui.write('hello', 0.02)",
                        "pyautogui.press('enter')", "pyautogui.hotkey('ctrl', 'a')",
                        "WAIT", "DONE"

Flow per step (mirrors the MockOS loop, adapted to OSWorld):
    observation (AX text control list by default, or screenshot for a vision planner)
      -> planner LLM (Qwen4Client, JSON action: click/double_click/type/key/scroll/drag/wait/done)
      -> click(target): local AX resolver first, then optional SolfanGrounder fallback
      -> translate to pyautogui command string(s)

Observation modes:
  * "ax"     : text-only planner (works with Basalt Qwen4, which has no image input).
               The OSWorld AT-SPI XML is linearised into compact lines:
                 push-button "Trash" @(60,32) size 48x32
               and a local AXResolver resolves click(target) against the same list.
  * "vision" : screenshot image sent to a vision-capable OpenAI-compatible planner
               (e.g. local Splash Qwen4 on :8080).

Planner robustness (OSWorld round, 2026-12-21):
  * max_tokens default 1500 (thinking / long replies no longer exhaust a 300-token budget).
  * Sends {"enable_thinking": False} as an extra top-level field (OSWorld-V2 Qwen agent pattern);
    automatically falls back to no extra field if the server rejects it.
  * Parses the action JSON from message.content, then message.reasoning_content, then the last valid
    JSON object in the combined reply.
  * Optional enable_thinking=false keeps Basalt Qwen4 from spending tokens on reasoning_content.
"""
from __future__ import annotations

import ast
import base64
import io
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from typing import Any, Optional

AGENT_EVAL_DIR = os.environ.get("SKYDIVE_AGENT_EVAL_DIR", os.path.expanduser("~/claude-code/scratch/agent_eval"))
if AGENT_EVAL_DIR not in sys.path:
    sys.path.insert(0, AGENT_EVAL_DIR)

try:  # our planner/grounder/parser (pure requests + stdlib)
    from llm import (  # noqa: E402
        Qwen4Client, SolfanGrounder, parse_action, validate_action,
        extract_json_objects, ACTION_RESPONSE_FORMAT,
    )
except Exception as _e:  # pragma: no cover - lets the module import for smoke tests without agent_eval
    Qwen4Client = SolfanGrounder = None  # type: ignore
    parse_action = validate_action = extract_json_objects = ACTION_RESPONSE_FORMAT = None  # type: ignore
    _IMPORT_ERR = _e
else:
    _IMPORT_ERR = None

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None  # type: ignore

try:  # execution-level loop guard (fix2; CANDID-style)
    from loop_guard import (LoopGuard, candidate_ok, parse_action_dict, parse_exec,
                            act_class, fallback_action)
except Exception as _lg_e:  # pragma: no cover
    LoopGuard = None  # type: ignore
    _LOOP_GUARD_ERR = _lg_e
else:
    _LOOP_GUARD_ERR = None

SYSTEM_PROMPT = """You are Skydive, a careful GUI automation agent operating an Ubuntu desktop (screen {w}x{h}).
You complete the user's task one action at a time. Each turn you receive the TASK, your PREVIOUS STEPS with results, and a screenshot of the current screen.

Reply with EXACTLY ONE JSON object and nothing else (no markdown fences, no explanation).

Actions:
- {{"action":"click","target":"<short description of the UI element>"}}  click an element; a vision grounder converts the description into pixel coordinates on the screenshot
- {{"action":"click","x":<int>,"y":<int>}}  click exact pixel coordinates (prefer "target")
- {{"action":"double_click","target":"..."}} or {{"action":"double_click","x":..,"y":..}}
- {{"action":"type","text":"<text>"}}  type into the focused field
- {{"action":"key","keys":"enter|escape|tab|backspace|ctrl+a|ctrl+s|..."}}  press a key or hotkey ("a+b+c" = hotkey)
- {{"action":"scroll","direction":"up|down","amount":<int>}}  scroll the mouse wheel
- {{"action":"drag","from":{{"x":..,"y":..}},"to":{{"x":..,"y":..}}}}  drag with the left mouse button
- {{"action":"wait"}}  do nothing for one step
- {{"action":"done","summary":"<one-line summary>"}}  finish when the task is completely done

Rules:
1. One action per turn. Use exact values from the task (names, emails, numbers, wording, capitalization).
2. To fill a field: click the field, then type. To replace existing text: double_click the field (selects all), then type; or click it, press ctrl+a, then type.
3. If a dialog is open, only the dialog responds - act on the dialog.
4. If a result line reports an error or a failed action, fix the cause; do not repeat an identical failing action.
5. Obey the task restrictions even when a matching control is available.
6. Verify every requirement from the task before replying done.
"""

SYSTEM_PROMPT_AX = """You are Skydive, a careful GUI automation agent operating an Ubuntu desktop (screen {w}x{h}).
You cannot see the screen directly. Each turn you receive the TASK, your PREVIOUS STEPS with results, and the current screen as an ACCESSIBILITY TREE list of visible controls with roles, labels and pixel positions.

Reply with EXACTLY ONE JSON object and nothing else (no markdown fences, no explanation).

Actions:
- {{"action":"click","x":<int>,"y":<int>}}  left-click at exact screen pixel coordinates (0..{xmax}, 0..{ymax})
- {{"action":"click","target":"<control name or description>"}}  click a control; the harness resolves the name against the current tree
- {{"action":"double_click","x":..,"y":..}} or {{"action":"double_click","target":"..."}}
- {{"action":"type","text":"<text>"}}  type into the focused field
- {{"action":"key","keys":"enter|escape|tab|backspace|ctrl+a|ctrl+s|..."}}  press a key or hotkey ("a+b+c" = hotkey)
- {{"action":"scroll","direction":"up|down","amount":<int>}}  scroll the mouse wheel
- {{"action":"drag","from":{{"x":..,"y":..}},"to":{{"x":..,"y":..}}}}  drag with the left mouse button
- {{"action":"wait"}}  do nothing for one step (~1.5s)
- {{"action":"wait","seconds":<1..30>}}  sleep N seconds; use ONCE for a slow command or page load (e.g. `sar -u 1 30`) instead of chaining many short waits
- {{"action":"done","summary":"<one-line summary>"}}  finish when the task is completely done

How to read the control list:
- Each line is: role "name" text="..." @(cx,cy) size WxH [flags]
- (cx, cy) is the CENTER of the control in screen pixels - click there. `disabled` means the control cannot be clicked.
- Labels and text lines show what is currently on screen; use them to verify state (e.g. field values, status messages, dialog titles).
- The list contains only visible controls and may be truncated for very crowded screens; prefer the most specific visible control.

Rules:
1. One action per turn. Use exact values from the task (names, emails, numbers, wording, capitalization).
2. To fill a field: click its center, then type. To replace existing text: double_click the field (selects all), then type; or click it, press ctrl+a, then type.
3. If a dialog is open, only the dialog responds - act on the dialog controls.
4. If a result line reports an error or a failed action, fix the cause; do not repeat an identical failing action.
5. Obey the task restrictions even when a matching control is available.
6. Verify every requirement from the task before replying done.
7. NEVER repeat the exact same action a second time if the screen did not change. If an action had no effect, change approach: click a different control/coordinates, open the menu with a keyboard shortcut (e.g. alt+c for Colors), press arrow keys + enter, scroll, or press escape first.
8. In a terminal: type the command text WITHOUT a trailing newline, then send {{"action":"key","keys":"enter"}} as the next step. If a command needs time to finish (e.g. 30s), reply {{"action":"wait","seconds":30}} ONCE and then read the terminal output in the next screen.
"""


def _lit(s: str) -> str:
    """Python string literal (json.dumps produces valid Python for str)."""
    return json.dumps(s, ensure_ascii=False)


# --------------------------------------------------------------------------- AX tree parsing
_NOISE_ROLES = {
    "panel", "filler", "frame", "desktop-frame", "window", "scroll-pane", "viewport",
    "separator", "redundant-object", "unknown", "drawing-area", "layered-pane",
    "root-pane", "glass-pane", "desktop", "application", "document-frame",
}
_INTERACTIVE_ROLES = {
    "push-button", "button", "toggle-button", "menu-item", "check-menu-item", "radio-menu-item",
    "check-box", "radio-button", "combo-box", "text", "entry", "password-text", "link",
    "page-tab", "tab", "tab-list", "slider", "spin-button", "scroll-bar", "tree-item",
    "table-cell", "list-item", "menu", "text-field", "text-box", "icon",
}
_COMPONENT_NS = "https://accessibility.ubuntu.example.org/ns/component"
_STATE_NS = "https://accessibility.ubuntu.example.org/ns/state"
_VALUE_NS = "https://accessibility.ubuntu.example.org/ns/value"


def _attr(el: ET.Element, suffix: str) -> Optional[str]:
    """Namespace-agnostic attribute lookup by local name (suffix after '}')."""
    for k, v in el.attrib.items():
        if k == suffix or k.endswith("}" + suffix):
            return v
    return None


def _int_pair(val: Any) -> Optional[tuple[int, int]]:
    """Safely parse '(x, y)' written by the guest accessibility server."""
    if not isinstance(val, str) or len(val) > 64:
        return None
    try:
        pair = ast.literal_eval(val)
    except Exception:
        return None
    if isinstance(pair, (tuple, list)) and len(pair) == 2:
        try:
            return int(pair[0]), int(pair[1])
        except Exception:
            return None
    return None


def _clean(s: str, limit: int) -> str:
    s = re.sub(r"\s+", " ", (s or "")).strip()
    if len(s) > limit:
        s = s[: limit - 1] + "…"
    return s


def parse_a11y_tree(xml_text: str) -> list[dict]:
    """Parse OSWorld's AT-SPI XML into a flat list of visible control dicts."""
    if not xml_text or not isinstance(xml_text, str):
        return []
    try:
        root = ET.fromstring(xml_text)
    except Exception:
        return []
    nodes: list[dict] = []
    seen: set[tuple] = set()
    for idx, el in enumerate(root.iter()):
        role = (el.tag.split("}")[-1] if isinstance(el.tag, str) else "unknown").strip().lower()
        name = _clean(_attr(el, "name") or "", 90)
        text = _clean(el.text or "", 80)
        value = _clean(_attr(el, "value") or "", 60)
        showing = _attr(el, "showing")
        visible = _attr(el, "visible")
        if showing is not None and showing.lower() != "true":
            continue
        if visible is not None and visible.lower() != "true":
            continue
        coord = _int_pair(_attr(el, "screencoord"))
        size = _int_pair(_attr(el, "size"))
        if not coord or not size:
            continue
        x, y = coord
        w, h = size
        if x < 0 or y < 0 or w <= 0 or h <= 0 or w > 10000 or h > 10000:
            continue
        if not (name or text or value):
            # keep interactive controls only when they have a label
            continue
        if role in _NOISE_ROLES and not name:
            continue
        flags = []
        if (_attr(el, "enabled") or "").lower() == "false":
            flags.append("disabled")
        for st in ("focused", "checked", "selected", "expanded", "pressed"):
            if (_attr(el, st) or "").lower() == "true":
                flags.append(st)
        if (_attr(el, "editable") or "").lower() == "true":
            flags.append("editable")
        cx, cy = x + w // 2, y + h // 2
        key = (role, name, text, value, cx, cy)
        if key in seen:
            continue
        seen.add(key)
        nodes.append({
            "idx": idx, "role": role, "name": name, "text": text, "value": value,
            "x": x, "y": y, "w": w, "h": h, "cx": cx, "cy": cy,
            "flags": flags, "interactive": role in _INTERACTIVE_ROLES,
        })
    _snap_table_cell_coords(nodes)
    return nodes


# --------------------------------------------------------------------------- spreadsheet cell coord repair
_CELL_ADDR_RE = re.compile(r"^\s*(?:cell\s+)?([A-Za-z]{1,3})([0-9]{1,5})\s*$", re.IGNORECASE)


def _cell_addr(name: str):
    """Parse a spreadsheet address ('E3', 'cell B9') -> (col_idx, row_idx), else None."""
    m = _CELL_ADDR_RE.match(name or "")
    if not m:
        return None
    col = 0
    for ch in m.group(1).upper():
        col = col * 26 + (ord(ch) - ord("A") + 1)
    return col, int(m.group(2))


def _median(vals):
    s = sorted(vals)
    m = len(s)
    if not m:
        return None
    return s[m // 2] if m % 2 else 0.5 * (s[m // 2 - 1] + s[m // 2])


def _snap_table_cell_coords(nodes: list[dict]) -> int:
    """Repair LibreOffice Calc AT-SPI table-cell centre anomalies via a spreadsheet grid fit.

    Evidence (OSWorld small39, 357ef137, 2026-12-21): AT-SPI reported the node named "E3" at
    centre (475,336) — inside row 2's band (rows: r1 305-327, r2 327-349, r3 349-371) — while
    "E2" was (475,339).  A planner that correctly targeted "E3" clicked (475,336), selected E2
    (the header "Total Earned"), typed the right formula into E2 and left E3 empty -> 0.0.
    A raw click at (475,361) does select E3, so the bug is in the AX coordinates, not the clicks.

    For tables whose table-cell names are cell addresses (A1..), estimate expected centres from
    the grid (robust Theil-Sen line y(row); column medians x(col)) and snap cells whose reported
    centre clearly disagrees.  Conservative guards:
      * >=6 address-named table cells over >=3 rows;
      * row fit accepted only if median residual <=4px and >=60% rows within 0.75*row_pitch;
      * snap only if deviation > max(12px, 0.75*row_pitch) vertically, or >12px horizontally;
      * skip cells whose height is far from the median cell height (clipped / degenerate boxes);
      * when the fit is unusable, only snap a cell that is an outlier inside a row with >=3 cells
        (cell deviates >8px from the row median).
    Returns the number of snapped cells.  Non-table-cell nodes are never modified.
    """
    cells = []
    for n in nodes:
        if n.get("role") != "table-cell":
            continue
        a = _cell_addr(n.get("name") or "")
        if a:
            cells.append((a[0], a[1], n))
    if len(cells) < 6:
        return 0
    rows: dict[int, list[int]] = {}
    cols: dict[int, list[int]] = {}
    cell_h = []
    for c, r, n in cells:
        rows.setdefault(r, []).append(n["cy"])
        cols.setdefault(c, []).append(n["cx"])
        cell_h.append(n["h"])
    row_med = {r: _median(v) for r, v in rows.items()}
    col_med = {c: _median(v) for c, v in cols.items()}
    col_spread = {c: (max(v) - min(v)) for c, v in cols.items()}
    med_h = _median(cell_h) or 1.0

    # --- robust row line y = a + b*row (Theil-Sen slopes, median intercept)
    row_fit = None
    pts = sorted(row_med.items())
    if 3 <= len(pts) <= 80:
        slopes = []
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                dr = pts[j][0] - pts[i][0]
                if dr > 0:
                    slopes.append((pts[j][1] - pts[i][1]) / dr)
        b = _median(slopes) if slopes else None
        if b is not None and 6.0 <= b <= 80.0:
            a = _median([y - b * r for r, y in pts])
            tol = max(12.0, 0.75 * b)
            resid = [abs(y - (a + b * r)) for r, y in pts]
            inliers = sum(1 for v in resid if v <= 0.75 * b)
            if _median(resid) <= 4.0 and inliers >= 0.6 * len(pts):
                row_fit = (a, b, tol)

    snapped = 0
    for c, r, n in cells:
        if not (0.5 * med_h <= n["h"] <= 1.6 * med_h):
            continue  # clipped / degenerate bbox
        nx, ny = n["cx"], n["cy"]
        changed = False
        # ---- x: snap to column median when the column is self-consistent
        if len(cols.get(c, [])) >= 2 and col_spread.get(c, 999) <= 12 and abs(nx - col_med[c]) > 12:
            nx = int(round(col_med[c])); changed = True
        # ---- y
        gy = None
        if row_fit is not None:
            a, b, tol = row_fit
            pred = a + b * r
            if abs(ny - pred) > tol:
                gy = pred
        if gy is None:
            own = rows.get(r, [])
            own_med = row_med.get(r)
            if len(own) >= 3 and own_med is not None and abs(ny - own_med) > 8:
                gy = own_med
        if gy is not None:
            ny = int(round(gy)); changed = True
        if changed:
            n["cx"], n["cy"] = nx, ny
            n["x"] = nx - n["w"] // 2
            n["y"] = ny - n["h"] // 2
            n["snapped"] = True
            snapped += 1
    return snapped


def render_a11y_tree(nodes: list[dict], max_nodes: int = 180, max_chars: int = 18000) -> str:
    """Render visible controls as compact text lines for a text-only planner."""
    if not nodes:
        return "(no visible controls)"
    # If the tree is very crowded, prioritise focused / interactive / named controls, keep tree order.
    sel = nodes
    if len(sel) > max_nodes:
        def prio(n):
            return (
                4 if "focused" in n["flags"] else 0,
                3 if n["interactive"] else 0,
                2 if n["name"] else 0,
                1 if (n["text"] or n["value"]) else 0,
                -n["idx"],
            )
        top = sorted(sel, key=prio, reverse=True)[:max_nodes]
        sel = sorted(top, key=lambda n: n["idx"])
    lines = []
    total = 0
    for n in sel:
        parts = [n["role"]]
        if n["name"]:
            parts.append(f'"{n["name"]}"')
        if n["text"] and n["text"] != n["name"]:
            parts.append(f'text="{n["text"]}"')
        if n["value"] and n["value"] not in (n["name"], n["text"]):
            parts.append(f'value="{n["value"]}"')
        parts.append(f'@({n["cx"]},{n["cy"]})')
        parts.append(f'size {n["w"]}x{n["h"]}')
        if n["flags"]:
            parts.append("[" + ",".join(n["flags"]) + "]")
        lines.append(" ".join(parts))
        total += len(lines[-1]) + 1
        if total > max_chars:
            lines.append(f"... ({len(sel) - len(lines)} more controls omitted)")
            break
    return "\n".join(lines)


class AXResolver:
    """Resolve a planner's click/drag target string against the current AX control list.

    Tries exact canonical match, unique substring match, then token+role scoring. Returns None on
    ambiguity or low confidence so the caller can fall back to a vision grounder or WAIT.
    """

    ROLE_WORDS = {
        "button": {"push-button", "button", "toggle-button"},
        "menu": {"menu-item", "menu", "check-menu-item", "radio-menu-item"},
        "checkbox": {"check-box", "check-menu-item"},
        "check": {"check-box", "check-menu-item"},
        "radio": {"radio-button", "radio-menu-item"},
        "tab": {"page-tab", "tab", "tab-list"},
        "field": {"text", "entry", "password-text"},
        "textbox": {"text", "entry", "password-text"},
        "entry": {"text", "entry"},
        "link": {"link"},
        "slider": {"slider"},
        "icon": {"icon"},
        "combobox": {"combo-box"},
        "dropdown": {"combo-box"},
        "scrollbar": {"scroll-bar"},
    }
    STOP = {
        "a", "an", "the", "to", "in", "on", "of", "at", "for", "and", "or", "is", "it", "this",
        "that", "click", "on", "the", "left", "side", "top", "bottom", "right", "panel", "area",
        "option", "item", "button", "menu", "field", "icon", "tab", "window", "box",
    }

    def __init__(self, nodes: list[dict]):
        self.nodes = [n for n in nodes if (n["name"] or n["text"] or n["value"])]
        self.cands = []
        for n in self.nodes:
            label = n["name"] or n["text"] or n["value"]
            canon = self.canonical(label)
            alltext = " ".join([n["role"], n["name"], n["text"], n["value"]]).lower()
            self.cands.append({"node": n, "canon": canon, "alltext": alltext,
                               "tokens": self.tokens(alltext)})

    @staticmethod
    def canonical(s: str) -> str:
        t = (s or "").strip().lower()
        t = t.replace('"', "").replace("'", "")
        t = re.sub(r"\s+", " ", t)
        return t

    @classmethod
    def tokens(cls, s: str) -> set[str]:
        return {w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if w not in cls.STOP}

    _AT_RE = re.compile(r"@\(\s*(-?\d{1,5})\s*,\s*(-?\d{1,5})\s*\)")
    _RENDER_TAIL_RE = re.compile(r"\s+(?:size\s+\d+\s*x\s*\d+|\[[a-z0-9_,\s-]+\])\s*$", re.I)

    def resolve(self, target: str) -> Optional[dict]:
        raw = (target or "").strip()
        if not raw:
            return None
        # (a) planner copied a rendered line containing "@(x,y)" (e.g. 'image "Picture 2" @(673,561)')
        m_at = self._AT_RE.search(raw)
        if m_at:
            ax, ay = int(m_at.group(1)), int(m_at.group(2))
            node = None
            for c in self.cands:
                n = c["node"]
                if abs(n["cx"] - ax) <= 3 and abs(n["cy"] - ay) <= 3:
                    node = n
                    break
            if node is None:
                node = {"role": "coord", "name": "", "text": "", "value": "",
                        "x": ax, "y": ay, "w": 0, "h": 0, "cx": ax, "cy": ay,
                        "flags": [], "interactive": False}
            return {"x": int(node["cx"]), "y": int(node["cy"]), "node": node, "score": 100.0}
        # (b) normalise rendered decorations: 'role "name" size WxH [flags]'
        t = self._AT_RE.sub("", raw).strip()
        while True:
            nt = self._RENDER_TAIL_RE.sub("", t).strip()
            if nt == t:
                break
            t = nt
        role_hint = None
        m_rn = re.match(r'^([a-z][a-z0-9_-]*)\s+"(.*)"$', t, re.I)
        core = m_rn.group(2).strip() if m_rn else t
        if m_rn:
            role_hint = m_rn.group(1).lower()
        if role_hint:
            exact = [c for c in self.cands
                     if c["node"]["role"] == role_hint and c["canon"] == self.canonical(core)]
            centres = {(c["node"]["cx"], c["node"]["cy"]) for c in exact}
            if len(centres) == 1:
                n = exact[0]["node"]
                return {"x": int(n["cx"]), "y": int(n["cy"]), "node": n, "score": 100.0}
        # (c) "<X> menu" -> the unique menu/menu-item named X (e.g. 'Sheet menu' -> menu "Sheet")
        m_menu = re.match(r"^(.+?)\s+menu$", core, re.I)
        if m_menu:
            want = self.canonical(m_menu.group(1))
            exact = [c for c in self.cands
                     if c["node"]["role"] in ("menu", "menu-item") and c["canon"] == want]
            centres = {(c["node"]["cx"], c["node"]["cy"]) for c in exact}
            if len(centres) == 1:
                n = exact[0]["node"]
                return {"x": int(n["cx"]), "y": int(n["cy"]), "node": n, "score": 100.0}
        ct = self.canonical(core) or self.canonical(raw)
        if not ct:
            return None
        scored: list[tuple[float, int, dict]] = []
        for i, c in enumerate(self.cands):
            n = c["node"]
            score = 0.0
            if c["canon"] == ct:
                score = 100.0
            elif len(ct) >= 3 and (ct in c["canon"] or (len(c["canon"]) >= 3 and c["canon"] in ct)):
                ratio = min(len(ct), len(c["canon"])) / max(len(ct), len(c["canon"]))
                score = 55.0 + 15.0 * ratio
            else:
                ttoks = self.tokens(ct)
                if ttoks:
                    wtoks = c["tokens"]
                    hits = sum(1 for t in ttoks if t in wtoks)
                    part = sum(1 for t in ttoks if t not in wtoks and t in c["alltext"])
                    score = 2.5 * hits + 1.0 * part
                    # coverage bonus / penalty
                    if hits == len(ttoks):
                        score += 2.0
                    if not hits:
                        score -= 1.0
            role_want = set()
            for tok in self.tokens(ct):
                role_want |= self.ROLE_WORDS.get(tok, {"push-button", "button"})
            # role words stripped by STOP (e.g. "menu", "button", "tab") still hint the role
            for tok in re.findall(r"[a-z0-9]+", raw.lower()):
                role_want |= self.ROLE_WORDS.get(tok, set())
            if role_hint:
                role_want.add(role_hint)
            if n["interactive"]:
                score += 1.0
            if role_want and n["role"] in role_want:
                score += 2.0
            if "disabled" in n["flags"]:
                score -= 0.5
            if score > 0:
                scored.append((score, i, c))
        if not scored:
            return None
        scored.sort(key=lambda x: (-x[0], -x[1]))
        best_score, _, best = scored[0]
        if best_score < 4.0:
            return None
        # ambiguity: another candidate with a different centre is nearly as good
        for s, _, c in scored[1:]:
            if best_score - s < 2.0 and (c["node"]["cx"], c["node"]["cy"]) != (best["node"]["cx"], best["node"]["cy"]):
                return None
            if best_score - s >= 2.0:
                break
        n = best["node"]
        return {"x": int(n["cx"]), "y": int(n["cy"]), "node": n, "score": round(best_score, 2)}


# --------------------------------------------------------------------------- action translation
def _xdotool_key(k: str) -> str:
    return k.strip().lower()


def to_pyautogui(act: dict, grounder=None, png: bytes | None = None, resolver: AXResolver | None = None) -> tuple[list[str], str]:
    """Translate one canonical action dict (agent_eval/llm.py schema) into OSWorld pyautogui
    command strings. Returns (actions, note)."""
    a = act.get("action")
    note = ""
    if a == "done":
        return ["DONE"], "done"
    if a == "wait":
        sec = act.get("seconds")
        if sec:
            try:
                sec = max(0.5, min(30.0, float(sec)))
                return [f"time.sleep({sec:g})", "WAIT"], f"sleep {sec:g}s"
            except Exception:
                pass
        return ["WAIT"], "wait"
    if a in ("click", "double_click", "right_click"):
        x, y = act.get("x"), act.get("y")
        if (x is None or y is None) and act.get("target"):
            if resolver is not None:
                r = resolver.resolve(act["target"])
                if r is not None:
                    x, y = r["x"], r["y"]
                    note = f"ax-resolved {act['target']!r} -> ({x},{y}) [{r['node']['role']}]"
                    if r["node"].get("snapped"):
                        note += " (grid-snapped)"
            if (x is None or y is None) and grounder is not None and png is not None:
                g = grounder.ground(png, act["target"])
                if not g.ok:
                    return ["WAIT"], f"grounder failed: {g.error}"
                x, y = g.x, g.y
                note = f"grounded '{act['target']}' -> ({x},{y})"
            elif x is None or y is None:
                return ["WAIT"], f"could not resolve target {act['target']!r} in current AX tree; click by x,y from the list"
        if x is None or y is None:
            return ["WAIT"], "no coordinates"
        fn = {"click": "pyautogui.click({x}, {y})",
              "double_click": "pyautogui.doubleClick({x}, {y})",
              "right_click": "pyautogui.rightClick({x}, {y})"}[a]
        return [fn.format(x=int(x), y=int(y))], note
    if a == "type":
        text = str(act.get("text", ""))
        if "\n" in text or "\r" in text:
            # newline in typed text -> explicit Enter keypress(es) (reliable in terminals/editors)
            segs = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
            cmds: list[str] = []
            for i, seg in enumerate(segs):
                if seg:
                    cmds.append(f"pyautogui.write({_lit(seg)}, 0.02)" if seg.isascii() else f"pyautogui.write({_lit(seg)})")
                if i < len(segs) - 1:
                    cmds.append('pyautogui.press("enter")')
            if not cmds:
                return ["WAIT"], "empty text"
            note = "" if text.isascii() else "non-ascii text: pyautogui.write may drop characters"
            return cmds, note
        if text.isascii():
            return [f"pyautogui.write({_lit(text)}, 0.02)"], ""
        return [f"pyautogui.write({_lit(text)})"], "non-ascii text: pyautogui.write may drop characters"
    if a == "key":
        keys = str(act.get("keys") or act.get("key") or "")
        parts = [p.strip().lower() for p in keys.replace("-", "+").split("+") if p.strip()]
        alias = {"return": "enter", "esc": "escape", "ctrl": "ctrl", "control": "ctrl", "cmd": "win", "super": "win"}
        parts = [alias.get(p, p) for p in parts]
        if len(parts) > 1:
            return [f"pyautogui.hotkey({', '.join(_lit(p) for p in parts)})"], ""
        if len(parts) == 1:
            return [f"pyautogui.press({_lit(parts[0])})"], ""
        return ["WAIT"], "empty key"
    if a == "scroll":
        amt = int(act.get("amount") or 3)
        clicks = max(1, amt) * 5 * (-1 if str(act.get("direction", "down")).lower() == "down" else 1)
        return [f"pyautogui.scroll({clicks})"], ""
    if a == "drag":
        fx, fy = act.get("from_x"), act.get("from_y")
        tx, ty = act.get("to_x"), act.get("to_y")
        if (fx is None or fy is None) and act.get("from_target") and resolver is not None:
            r = resolver.resolve(act["from_target"])
            if r is not None:
                fx, fy = r["x"], r["y"]
                note = (note + f"; ax-resolved from {act['from_target']!r} -> ({fx},{fy})").strip("; ")
        if (tx is None or ty is None) and act.get("to_target") and resolver is not None:
            r = resolver.resolve(act["to_target"])
            if r is not None:
                tx, ty = r["x"], r["y"]
                note = (note + f"; ax-resolved to {act['to_target']!r} -> ({tx},{ty})").strip("; ")
        if None in (fx, fy, tx, ty):
            return ["WAIT"], "drag needs from/to coordinates (or targets resolvable in the AX tree)"
        return [f"pyautogui.moveTo({int(fx)}, {int(fy)})",
                f"pyautogui.dragTo({int(tx)}, {int(ty)}, duration=0.6, button='left')"], ""
    if a == "batch":
        out: list[str] = []
        for sub in act.get("actions", []):
            acts, n = to_pyautogui(sub, grounder, png, resolver)
            out.extend(acts)
            if n:
                note = (note + "; " + n).strip("; ")
        return out, note
    return ["WAIT"], f"unknown action {a!r}"


def _downscale_png(png: bytes, max_width: int = 1280) -> bytes:
    if Image is None:
        return png
    try:
        im = Image.open(io.BytesIO(png))
        if im.width > max_width:
            im = im.resize((max_width, int(im.height * max_width / im.width)), Image.LANCZOS)
        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="JPEG", quality=85)
        return buf.getvalue()
    except Exception:
        return png


def _parse_reply(content: str, reasoning: str) -> tuple[Optional[dict], Optional[str]]:
    """Parse an action from message.content, then reasoning_content, then the last valid JSON."""
    err = "no JSON object found in reply"
    for text in (content, reasoning):
        if text and text.strip():
            act, e = parse_action(text)
            if act is not None:
                return act, None
            err = e or err
    combined = (content or "") + "\n" + (reasoning or "")
    if extract_json_objects is not None and validate_action is not None:
        objs = extract_json_objects(combined)
        for o in reversed(objs):
            act, e = validate_action(o)
            if act is not None:
                return act, None
            err = e or err
    return None, err


def build_ax_user_message(instruction: str, hist: str, view_text: str, step: int,
                          n_nodes: int = 0, warning: str = "") -> str:
    warn = f"\n\n{warning}" if warning else ""
    return (
        f"TASK: {instruction}\n\n"
        f"PREVIOUS STEPS:\n{hist or '(none)'}{warn}\n\n"
        f"CURRENT SCREEN (accessibility tree, {n_nodes} visible controls; format: role \"name\" text=\"...\" @(center_x,center_y) size WxH [flags]):\n"
        f"{view_text}\n\n"
        f"You are on step {step}. Reply with the single next JSON action only."
    )


class SkydiveOSWorldAgent:
    """OSWorld agent interface wrapper around the Skydive planner + optional Solfan grounder."""

    def __init__(self, planner_url: Optional[str] = None, planner_model: Optional[str] = None,
                 grounder_url: Optional[str] = None, grounder_mode: str = "gated",
                 observation: str = "vision", history_window: int = 8, max_tokens: int = 1500,
                 reasoning_effort: str = "none", use_grounder: bool = True,
                 loop_guard: bool = False):
        if Qwen4Client is None:
            raise RuntimeError(f"agent_eval/llm.py import failed: {_IMPORT_ERR}")
        kw = {}
        if planner_url:
            kw["url"] = planner_url
        if planner_model:
            kw["model"] = planner_model
        self.llm = Qwen4Client(**kw)
        self.grounder = SolfanGrounder(url=grounder_url, mode=grounder_mode) if use_grounder and grounder_url else (
            SolfanGrounder(mode=grounder_mode) if use_grounder else None)
        self.observation = observation
        self.history_window = history_window
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.history: list[dict] = []
        self.step_idx = 0
        self.screen_w, self.screen_h = 1920, 1080
        self.last_ocr: Optional[str] = None
        self.last_note: str = ""
        self._extra_variants: Optional[list[Optional[dict]]] = None  # discovered lazily: [{"enable_thinking": False}] or [None]
        self._pending_result: Optional[str] = None
        self._ax_resolver: Optional[AXResolver] = None
        self._ax_nodes: list[dict] = []
        self.loop_guard = bool(loop_guard)
        if self.loop_guard and LoopGuard is None:
            raise RuntimeError(f"loop_guard requested but import failed: {_LOOP_GUARD_ERR}")
        self._guard = LoopGuard() if self.loop_guard else None
        self.guard_events: list[dict] = []

    # ---- OSWorld agent API -------------------------------------------------
    def reset(self, runtime_logger=None, vm_ip: Optional[str] = None, **kwargs):
        self.history = []
        self.step_idx = 0
        self.logger = runtime_logger
        self.last_note = ""
        self._pending_result = None
        self._ax_resolver = None
        self._ax_nodes = []
        self._guard = LoopGuard() if self.loop_guard else None
        self.guard_events = []

    def note_result(self, reward=None, done=None, info=None):
        """Call after env.step() so the next planner turn sees the result of its last action."""
        try:
            info_s = json.dumps(info, ensure_ascii=False)[:180] if not isinstance(info, str) else info[:180]
        except Exception:
            info_s = str(info)[:180]
        self._pending_result = f"reward={reward} done={done} info={info_s}"

    def _chat_planner(self, messages: list[dict], max_tokens: int, temperature: float = 0.0) -> dict:
        variants = self._extra_variants if self._extra_variants is not None else [{"enable_thinking": False}, None]
        last: Optional[dict] = None
        for extra in variants:
            resp = self.llm.chat(
                messages, reasoning_effort=self.reasoning_effort, max_tokens=max_tokens,
                temperature=temperature, response_format=ACTION_RESPONSE_FORMAT, extra_payload=extra,
            )
            last = resp
            if resp.get("error") is None:
                if self._extra_variants is None:
                    # lock in the working variant first; keep None as a last resort
                    self._extra_variants = [extra] if extra is None else [extra, None]
                return resp
        return last or {"content": None, "reasoning": None, "error": "no response", "finish_reason": None}

    def predict(self, instruction: str, obs: dict[str, Any]):
        self.step_idx += 1
        if self.history and self._pending_result:
            self.history[-1]["result"] = self._pending_result
            self._pending_result = None
        png: bytes = obs.get("screenshot") or b""
        if Image is not None and png:
            try:
                im = Image.open(io.BytesIO(png))
                self.screen_w, self.screen_h = im.size
            except Exception:
                pass
        guard = None
        if self._guard is not None:
            self._guard.observe(png)
            guard = self._guard.check(self.history)
        hist = self._render_history()
        warning = self._loop_warning()
        if guard and guard["fired"]:
            warning = (warning + " " if warning else "") + self._guard_warning(guard)
        resolver = None
        if self.observation == "ax":
            xml_text = obs.get("accessibility_tree") or ""
            self._ax_nodes = parse_a11y_tree(xml_text)
            resolver = AXResolver(self._ax_nodes)
            self._ax_resolver = resolver
            view_text = render_a11y_tree(self._ax_nodes)
            user_text = build_ax_user_message(instruction, hist, view_text, self.step_idx, len(self._ax_nodes),
                                              warning=warning)
            messages: list[dict] = [
                {"role": "system", "content": SYSTEM_PROMPT_AX.format(
                    w=self.screen_w, h=self.screen_h, xmax=self.screen_w - 1, ymax=self.screen_h - 1)},
                {"role": "user", "content": user_text},
            ]
        else:
            warn_txt = f"\n\n{warning}\n" if warning else ""
            user_text = (f"TASK: {instruction}\n\nPREVIOUS STEPS:\n{hist or '(none)'}{warn_txt}\n\n"
                         f"STEP: {self.step_idx}\nWhat is your next action? Reply with ONE JSON object.")
            messages = [{"role": "system", "content": SYSTEM_PROMPT.format(w=self.screen_w, h=self.screen_h)}]
            if self.observation == "vision" and png:
                shot_small = _downscale_png(png, 1280)
                b64 = base64.b64encode(shot_small).decode()
                messages.append({"role": "user", "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ]})
            else:
                messages.append({"role": "user", "content": user_text})

        max_tok = self.max_tokens
        resp = self._chat_planner(messages, max_tok)
        content = resp.get("content") or ""
        reasoning = resp.get("reasoning") or ""
        act, err = _parse_reply(content, reasoning)
        for _ in range(2):  # parse retries, like the MockOS loop
            if act is not None:
                break
            if resp.get("finish_reason") == "length" or not (content or reasoning):
                max_tok = min(max(max_tok * 2, 2048), 4096)
            raw_for_ctx = (content or reasoning or "(empty)")[:400]
            messages.append({"role": "assistant", "content": raw_for_ctx})
            messages.append({"role": "user", "content": (
                f"That was not a valid action ({err}). Reply with ONE JSON object only"
                + (' using "action":"click","x":<int>,"y":<int>" from the control list.' if self.observation == "ax" else ".")
            )})
            resp = self._chat_planner(messages, max_tok)
            content = resp.get("content") or ""
            reasoning = resp.get("reasoning") or ""
            act, err = _parse_reply(content, reasoning)
            if resp.get("error"):
                err = f"{err}; planner error: {resp['error']}"

        # ---- fix2 execution-level loop recovery / DONE gating -----------------
        guard_note = ""
        recent_loop = self._recent_guard_fire(self.step_idx)
        if guard and guard["fired"]:
            recent_acts = [h.get("action") or {} for h in self.history[-2:]]
            recent_parsed = [parse_exec(h.get("exec")) for h in self.history[-2:]]
            if act is not None and act.get("action") == "done":
                act, content, guard_note = self._confirm_done(
                    content, reasoning, messages, max_tok, guard)
            elif act is None or not candidate_ok(act, recent_acts, recent_parsed, guard["last_class"]):
                new_act, how = self._recover_action(
                    content, reasoning, messages, max_tok, png, resolver, guard, recent_acts, recent_parsed)
                if new_act is not None:
                    act = new_act
                    guard_note = how
            else:
                guard_note = f"{','.join(guard['fired'])}->already-switched"
            self.guard_events.append({"step": self.step_idx, "fired": guard["fired"], "how": guard_note})
        elif recent_loop and act is not None and act.get("action") == "done":
            act, content, guard_note = self._confirm_done(
                content, reasoning, messages, max_tok, guard)
            if guard_note:
                self.guard_events.append({"step": self.step_idx, "fired": ["DONE-gate"], "how": guard_note})

        if act is None:
            actions, note = ["WAIT"], f"planner parse failed: {err}"
        else:
            actions, note = to_pyautogui(act, grounder=self.grounder, png=png, resolver=resolver)
        if guard_note:
            note = (note + " | loop-guard:" + guard_note).strip(" |")
        self.last_note = note
        entry = {"step": self.step_idx, "action": act or {"raw": (content or reasoning or "")[:200]},
                 "exec": actions, "note": note}
        if guard and guard["fired"]:
            entry["guard"] = guard["fired"]
        if guard_note:
            entry["guard_how"] = guard_note
        self.history.append(entry)
        if getattr(self, "logger", None) is not None:
            try:
                self.logger.info("skydive step %d: %s -> %s (%s) [ax_nodes=%d %s]%s",
                                 self.step_idx, act, actions, note, len(self._ax_nodes),
                                 self.observation,
                                 f" GUARD={guard['fired']}" if guard and guard["fired"] else "")
            except Exception:
                pass
        return (content or reasoning or ""), actions

    # ---- fix2 loop guard helpers -------------------------------------------
    def _guard_warning(self, guard: dict) -> str:
        dets = ",".join(guard.get("fired") or [])
        return (f"SYSTEM WARNING (execution-level loop detector fired: {dets}): your recent actions/observations "
                f"repeat without progress (last action class: {guard.get('last_class')}). You MUST switch action "
                "class now: click -> key/scroll/escape; key -> click a different control; wait -> act. Do NOT repeat "
                "the same action, the same coordinates (within 80px), or the same command, and do NOT reply DONE.")

    def _recent_guard_fire(self, step: int) -> bool:
        return any(e.get("step", -99) >= step - 3 for e in self.guard_events[-4:])

    def _recover_action(self, content: str, reasoning: str, messages: list[dict], max_tok: int,
                        png: bytes, resolver, guard: dict, recent_acts: list[dict],
                        recent_parsed: list[tuple]) -> tuple[Optional[dict], str]:
        """Sample k=4 candidates at T=0.7 that switch action class and avoid recent actions/coords."""
        if guard and LoopGuard is None:
            return None, ""
        last_class = guard.get("last_class") if guard else "none"
        dets = ",".join(guard.get("fired") or []) if guard else "DONE-gate"
        msgs = list(messages)
        first = (content or reasoning or "").strip()
        if first:
            msgs.append({"role": "assistant", "content": first[:400]})
        msgs.append({"role": "user", "content": (
            "Loop recovery: that action would continue the loop. Reply with ONE JSON action in a DIFFERENT "
            "action class (click -> key/scroll/escape; key -> click a different control; wait -> act) that makes "
            "progress. Do NOT repeat recent coordinates (within 80px), commands, or reply DONE.")})
        for k in range(4):
            r = self._chat_planner(msgs, max_tok, temperature=0.7)
            cand, _e = _parse_reply(r.get("content") or "", r.get("reasoning") or "")
            if cand is None:
                continue
            try:
                if not candidate_ok(cand, recent_acts, recent_parsed, last_class):
                    continue
                acts, nt = to_pyautogui(cand, grounder=self.grounder, png=png, resolver=resolver)
            except Exception:
                continue
            if acts == ["WAIT"] and "could not resolve" in (nt or ""):
                continue
            return cand, f"{dets}->sample{k + 1}"
        fb = fallback_action(last_class, self.screen_w, self.screen_h)
        return fb, f"{dets}->fallback:{fb.get('action')}"

    def _confirm_done(self, content: str, reasoning: str, messages: list[dict], max_tok: int,
                      guard: Optional[dict]) -> tuple[Optional[dict], str, str]:
        """DONE after a loop fire must be confirmed once (2nd DONE) or replaced by a verifying action."""
        msgs = list(messages)
        msgs.append({"role": "assistant", "content": (content or '{"action":"done"}')[:400]})
        msgs.append({"role": "user", "content": (
            "Before finishing: the loop detector flagged repeated actions recently. Verify the task is really "
            "complete on the current screen. Reply DONE again ONLY if you are certain; otherwise reply with ONE "
            "more action to verify/finish the task.")})
        r = self._chat_planner(msgs, max_tok)
        c2 = r.get("content") or ""
        rea2 = r.get("reasoning") or ""
        a2, _e = _parse_reply(c2, rea2)
        if a2 is not None and a2.get("action") == "done":
            return a2, c2, "done-confirmed"
        if a2 is not None:
            return a2, c2, "done-verify-action"
        return {"action": "done"}, content, "done-confirm-parse-fail"

    def _loop_warning(self) -> str:
        """Stuck/loop guard: tell the planner when it is repeating an ineffective action."""
        if not self.history:
            return ""
        recent = self.history[-6:]
        last_exec = recent[-1].get("exec") or []
        k = 0
        for h in reversed(recent):
            if (h.get("exec") or []) == last_exec:
                k += 1
            else:
                break
        msgs: list[str] = []
        is_wait = bool(last_exec) and all(a == "WAIT" for a in last_exec)
        if is_wait:
            if k >= 2:
                msgs.append("WARNING: you have sent WAIT repeatedly and each WAIT only pauses ~1.5s. "
                            "If a command or page needs time, use ONE {\"action\":\"wait\",\"seconds\":N} (N<=30) next; "
                            "otherwise stop waiting and act on the current screen.")
        elif last_exec not in (["DONE"], []) and k >= 2:
            msgs.append(f"WARNING: you already repeated the same action {last_exec} {k} times in a row and the screen "
                        "did not change. Do NOT repeat it again. Change approach: pick a different control or x,y "
                        "from the CURRENT SCREEN list, use a keyboard shortcut (e.g. alt+c for a menu), arrow keys + "
                        "enter, scroll, or press escape first.")
        last_note = recent[-1].get("note") or ""
        if "could not resolve target" in last_note:
            msgs.append("Your previous target name was NOT found in the accessibility tree. Use an exact label from "
                        "the CURRENT SCREEN list, or give x,y pixel coordinates.")
        return " ".join(msgs)

    def _render_history(self) -> str:
        lines = []
        for h in self.history[-self.history_window:]:
            a = h["action"]
            summary = a.get("summary") if isinstance(a, dict) and a.get("action") == "done" else None
            line = (f"{h['step']}. {json.dumps(a, ensure_ascii=False)[:200]} -> {h.get('exec')}"
                    + (f"  [{h['note']}]" if h.get("note") else "")
                    + (f"  result: {h['result']}" if h.get("result") else ""))
            lines.append(line)
        return "\n".join(lines)


if __name__ == "__main__":  # translation + AX resolver self-test (no network)
    demo = [
        {"action": "click", "x": 10, "y": 20},
        {"action": "double_click", "x": 3, "y": 4},
        {"action": "type", "text": "hello \"world\""},
        {"action": "key", "keys": "ctrl+a"},
        {"action": "key", "keys": "enter"},
        {"action": "scroll", "direction": "down", "amount": 2},
        {"action": "drag", "from_x": 1, "from_y": 2, "to_x": 30, "to_y": 40},
        {"action": "wait"},
        {"action": "done", "summary": "ok"},
    ]
    for d in demo:
        print(d, "->", to_pyautogui(d))
    S = "https://accessibility.ubuntu.example.org/ns/state"
    C = "https://accessibility.ubuntu.example.org/ns/component"
    xml = f'''<desktop-frame name="desktop"><frame name="Trash" xmlns:st="{S}" xmlns:cp="{C}" st:showing="true" st:visible="true" st:enabled="true" cp:screencoord="(0, 0)" cp:size="1920, 1080"><push-button name="Restore" xmlns:st="{S}" xmlns:cp="{C}" st:showing="true" st:visible="true" st:enabled="true" cp:screencoord="(100, 200)" cp:size="80, 30">Restore</push-button><push-button name="Empty Trash" xmlns:st="{S}" xmlns:cp="{C}" st:showing="true" st:visible="true" st:enabled="true" cp:screencoord="(200, 200)" cp:size="100, 30"/><label name="poster_party_night" xmlns:st="{S}" xmlns:cp="{C}" st:showing="true" st:visible="true" cp:screencoord="(50, 100)" cp:size="150, 20">poster_party_night.webp</label></frame></desktop-frame>'''
    nodes = parse_a11y_tree(xml)
    print("--- AX nodes ---")
    print(render_a11y_tree(nodes))
    r = AXResolver(nodes)
    print("resolve Restore ->", r.resolve("Restore"))
    print("resolve poster ->", r.resolve("poster party night"))
    print("resolve ambiguous ->", r.resolve("xyz"))
    print("click target ->", to_pyautogui({"action": "click", "target": "Restore"}, resolver=r))