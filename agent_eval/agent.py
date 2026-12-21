"""Multi-step GUI agent loop for the MockOS end-to-end evaluation.

Pipeline per step:
    observation (text screen view from env)
      -> planner LLM (local Qwen4, JSON action; retry on unparseable replies)
      -> action executor:
            click/double_click(target) -> vision grounder (LAN Solfan) -> pixel -> env.click_pixel
            click(x,y)                 -> env.click_pixel
            type / key / scroll / wait -> env methods
            batch(actions=[...])       -> execute up to 4 sub-actions in order, stop early on failure
      -> feedback + next observation, until done() or max_steps.

Memory: full step history for the most recent `history_window` steps + compressed summary of older
steps (single layout), or an append-only multi-turn transcript (append layout, for KV prefix reuse).

Guards:
  v1: max_steps, consecutive identical no-op action hint, LLM/grounder/parse retries.
  v2 (default): v1 + state-cycle detection (alternating / ping-pong loops), confirmation-dialog
      target re-check hint, calculator '=' result verification hint, and a cross-app "facts"
      memory that keeps field values (e.g. an email read in Notes) alive after app switches.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from llm import (
    ACTION_RESPONSE_FORMAT, OracleGrounder, SolfanGrounder, TextResolver, action_compact,
    action_signature, parse_action, target_matches_widget,
)

SYSTEM_PROMPT = """You are Skydive, a careful GUI automation planner. You complete the user's task one action at a time in a desktop app.

You cannot see the screen directly. Each turn you receive the TASK, your PREVIOUS STEPS with their results, and the list of controls currently visible on screen. Base every decision on that information.

Reply with EXACTLY ONE JSON object and nothing else (no markdown fences, no explanation).

Actions:
- {"action":"click","target":"<control description from the screen list>"}  click a control; a vision grounder converts the description into pixel coordinates
- {"action":"double_click","target":"<control description>"}  double-click a control; on a text field this selects all its text
- {"action":"click","x":<int>,"y":<int>}  click exact pixel coordinates (prefer "target")
- {"action":"type","text":"<text>"}  type into the focused text field (appends at the end, or replaces selected text)
- {"action":"key","keys":"enter|escape|tab|backspace|ctrl+a"}  press a key
- {"action":"scroll","direction":"down|up","amount":<int>}  scroll the Files list by N rows
- {"action":"drag","from":{"x":<int>,"y":<int>},"to":{"x":<int>,"y":<int>}}  drag with the mouse from "from" to "to" (for a slider: the slider line shows the track x-range and y; the new value follows where you release)
- {"action":"wait"}  do nothing for one step
- {"action":"done","summary":"<one-line summary>"}  finish when the task is completely done

Rules:
1. One action per turn. Use the exact values from the task (names, emails, numbers, wording, capitalization).
2. To fill a field: click the field, then type. To replace existing text: double_click the field (selects all), then type; or click the field, press ctrl+a, then type; or click the field then click Clear.
3. Buttons that save, submit, send or delete may open a confirmation dialog. When a dialog is open, only the dialog's controls respond — read the dialog controls in the next screen list and click the right dialog button.
4. If a result line reports an error, a failed action, or that you clicked the wrong control, fix the cause; do not repeat an identical failing action.
5. Obey restrictions in the task (e.g. do NOT click Apply or send) even when the button is available.
6. Use the on-screen status messages and field values to verify every requirement before replying done.
7. Only the Files app list scrolls; if a file is not visible, scroll to reveal it. The Files list position line tells you which rows are visible."""

SYSTEM_PROMPT_V2_RULES = """8. The Calculator: check the display after every button press. After pressing "=", compare the displayed result with your own calculation of the expression; if it differs, click "C" and redo the calculation carefully, checking the display after each press.
9. Before replying done, re-read the TASK and confirm every requirement is satisfied: the exact names/values/files, and the status shows saved/applied/sent as the task requires."""

BATCH_ACTION_DOC = '- {"action":"batch","actions":[<action>, <action>, ...]}  run up to 4 actions in one reply, in order; the batch stops early if one action fails'

BATCH_HINT_TEXT = ('\n\nBATCH MODE: combine 2-4 actions you are sure about into ONE reply: '
                   '{"action":"batch","actions":[<action 1>, <action 2>, ...]} — for example [click a text field, type the value] '
                   'or several calculator button presses. Prefer batch whenever the next steps are obvious.')

COMPACT_SYSTEM_PROMPT = """You are Skydive, a GUI automation planner. You cannot see the screen; each turn you get the TASK, PREVIOUS STEPS with results, and the visible controls. Reply with EXACTLY ONE JSON object only.
Actions: {"action":"click","target":"<control>"} | {"action":"double_click","target":"<control>"} | {"action":"type","text":"..."} | {"action":"key","keys":"enter|escape|tab|backspace|ctrl+a"} | {"action":"scroll","direction":"down|up","amount":N} | {"action":"drag","from":{"x":..,"y":..},"to":{"x":..,"y":..}} | {"action":"wait"} | {"action":"done","summary":"..."}
Rules: use exact task values; click a field before typing; to replace text double_click the field or press ctrl+a, then type; when a dialog is open only its buttons respond; fix errors instead of repeating failing actions; obey do-NOT restrictions; verify every requirement before done. Calculator: check the display after every press; after "=" verify the result equals your own calculation, else press C and redo carefully."""


def build_system_prompt(cfg, vw: int = 1280, vh: int = 800) -> str:
    if cfg.observation == "vision":
        p = VISION_SYSTEM_PROMPT_TEMPLATE.format(vw=vw, vh=vh, xmax=vw - 1, ymax=vh - 1)
        if cfg.batch:
            p += ('\n- {"action":"batch","actions":[<action>, <action>, ...]}  run up to 4 actions in one reply, in order; '
                  'the batch stops early if one action fails')
        if cfg.guards == "v2":
            p += ('\n8. The Calculator: check the display after every press; after "=" compare the displayed result with '
                  'your own calculation, and if it differs click "C" and redo carefully.'
                  '\n9. Before replying done, re-check every TASK requirement against the screenshot (exact names/values, '
                  'saved/applied/sent status).')
        return p
    if cfg.compact_prompt:
        p = COMPACT_SYSTEM_PROMPT
        if cfg.batch:
            p += '\n- {"action":"batch","actions":[<action>, ...]}  run up to 4 actions in one reply (stops early on failure)'
        return p
    p = SYSTEM_PROMPT
    if cfg.batch:
        p = p.replace('- {"action":"done"', BATCH_ACTION_DOC + '\n- {"action":"done"')
    if cfg.guards == "v2":
        p += "\n" + SYSTEM_PROMPT_V2_RULES
    return p


def build_user_message(instruction: str, history_text: str, view_text: str, step: int, max_steps: int,
                       facts_lines=None, hints=None, checklist_lines=None) -> str:
    parts = [f"TASK: {instruction}", f"PREVIOUS STEPS:\n{history_text}"]
    if hints:
        parts.append("HINTS (from the loop guard — follow them):\n" + "\n".join(f"- {h}" for h in hints))
    if facts_lines:
        parts.append("VALUES SEEN ON EARLIER SCREENS (still valid after switching apps):\n" + "\n".join(facts_lines))
    if checklist_lines:
        parts.append("TASK ITEM CHECK (quoted items from the TASK vs the current screen):\n" + "\n".join(checklist_lines))
    parts.append(f"CURRENT SCREEN:\n{view_text}")
    parts.append(f"You are on step {step} of {max_steps}. Reply with the single next JSON action only.")
    return "\n\n".join(parts)


def build_append_user_message(instruction: str, view_text: str, step: int, max_steps: int,
                              last_feedback: Optional[str] = None, facts_lines=None, hints=None,
                              checklist_lines=None) -> str:
    """Append-only transcript layout (P-pipeline style): each user turn carries only the new delta."""
    parts = []
    if step == 1:
        parts.append(f"TASK: {instruction}")
    else:
        parts.append(f"RESULT OF YOUR LAST ACTION:\n{last_feedback}")
    if hints:
        parts.append("HINTS (from the loop guard — follow them):\n" + "\n".join(f"- {h}" for h in hints))
    if facts_lines:
        parts.append("VALUES SEEN ON EARLIER SCREENS (still valid after switching apps):\n" + "\n".join(facts_lines))
    if checklist_lines:
        parts.append("TASK ITEM CHECK (quoted items from the TASK vs the current screen):\n" + "\n".join(checklist_lines))
    parts.append(f"CURRENT SCREEN (step {step} of {max_steps}):\n{view_text}")
    parts.append("Reply with the single next JSON action only.")
    return "\n\n".join(parts)


VISION_SYSTEM_PROMPT_TEMPLATE = """You are Skydive, a GUI automation agent with vision. You complete the user's task one action at a time. Each turn you receive a screenshot of the screen plus your previous steps with their results.

The screenshot is {vw} x {vh} pixels; the origin (0,0) is the top-left corner.
Reply with EXACTLY ONE JSON object and nothing else (no markdown fences, no explanation).

Actions:
- {{"action":"click","x":<int>,"y":<int>}}  left-click at PIXEL coordinates (0-{xmax}, 0-{ymax}) aimed at the centre of the control
- {{"action":"double_click","x":<int>,"y":<int>}}  double-click at pixel coordinates; on a text field this selects all its text
- {{"action":"type","text":"<text>"}}  type into the focused text field (appends at the end, or replaces selected text)
- {{"action":"key","keys":"enter|escape|tab|backspace|ctrl+a"}}  press a key
- {{"action":"scroll","direction":"down|up","amount":<int>}}  scroll the Files list by N rows
- {{"action":"drag","from":{{"x":<int>,"y":<int>}},"to":{{"x":<int>,"y":<int>}}}}  press at "from" and drag to "to" in PIXEL coordinates (for sliders: drag the knob along the track)
- {{"action":"wait"}}  do nothing for one step
- {{"action":"done","summary":"<one-line summary>"}}  finish when the task is completely done

Rules:
1. One action per turn. Use the exact values from the task (names, emails, numbers, wording, capitalization).
2. Coordinates are PIXELS in the {vw}x{vh} screenshot — never 0-1000 normalized values. Aim at the CENTRE of the control. If a click misses, adjust your coordinates using the new screenshot and the result line.
3. To fill a field: click the field, then type. To replace existing text: double-click the field (selects all), then type; or click the field, press ctrl+a, then type; or click the field then click Clear.
4. Buttons that save, submit, send or delete may open a confirmation dialog. Read the next screenshot and click the right dialog button.
5. If a result line reports an error, a failed action, or that you clicked the wrong control, fix the cause; do not repeat an identical failing action.
6. Obey restrictions in the task (e.g. do NOT click Apply or send) even when the button is available.
7. Verify every requirement is visible on screen before replying done. Only the Files list scrolls."""


def vision_system_prompt(vw: int, vh: int) -> str:
    return VISION_SYSTEM_PROMPT_TEMPLATE.format(vw=vw, vh=vh, xmax=vw - 1, ymax=vh - 1)


def build_vision_user_content(instruction: str, history_text: str, step: int, max_steps: int, png: bytes,
                              vw: int = 1280, vh: int = 800, facts_lines=None, hints=None, checklist_lines=None):
    text = (
        f"TASK: {instruction}\n\n"
        f"PREVIOUS STEPS:\n{history_text}\n\n"
    )
    if hints:
        text += "HINTS (from the loop guard — follow them):\n" + "\n".join(f"- {h}" for h in hints) + "\n\n"
    if facts_lines:
        text += "VALUES SEEN ON EARLIER SCREENS (still valid after switching apps):\n" + "\n".join(facts_lines) + "\n\n"
    if checklist_lines:
        text += "TASK ITEM CHECK (quoted items from the TASK vs the current screen):\n" + "\n".join(checklist_lines) + "\n\n"
    text += (
        f"CURRENT SCREEN: screenshot attached ({vw}x{vh} pixels).\n\n"
        f"You are on step {step} of {max_steps}. Reply with the single next JSON action only."
    )
    uri = "data:image/png;base64," + base64.b64encode(png).decode()
    return [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": uri}}]


def _scaled_png(env, vw: int, vh: int) -> bytes:
    """Screenshot resized to vw x vh (LANCZOS) as PNG bytes."""
    import io
    from PIL import Image
    if (vw, vh) == (1280, 800):
        return env.screenshot_png()
    img = env.render().resize((vw, vh), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class Memory:
    """Step memory: full detail for the last `max_recent` steps, rule-based summary for older ones."""

    def __init__(self, max_recent: int = 12, max_summary_chars: int = 700):
        self.max_recent = max(0, int(max_recent))
        self.max_summary_chars = max_summary_chars
        self.entries: list = []  # (step, action_desc, result, is_hint)

    def add_action(self, step: int, action_desc: str, result: str):
        self.entries.append((step, action_desc, result, False))

    def add_hint(self, text: str):
        self.entries.append((None, text, "", True))

    @staticmethod
    def _short(s: str, n: int) -> str:
        s = " ".join(str(s).split())
        return s if len(s) <= n else s[: n - 1] + "…"

    def render(self) -> str:
        if not self.entries:
            return "(none — this is your first action)"
        if self.max_recent <= 0:
            recent, older = [], self.entries
        else:
            recent = self.entries[-self.max_recent:]
            older = self.entries[: -self.max_recent] if len(self.entries) > self.max_recent else []
        lines = []
        if older:
            acts = [f"{a} → {self._short(r, 36)}" for _, a, r, h in older if not h]
            summary = f"Summary of {len(older)} earlier steps: " + "; ".join(acts)
            if len(summary) > self.max_summary_chars:
                summary = summary[: self.max_summary_chars - 1] + "…"
            lines.append(summary)
        for step, a, r, is_hint in recent:
            if is_hint:
                lines.append(f"HINT: {a}")
            else:
                lines.append(f"Step {step}: {a} -> {self._short(r, 220)}")
        return "\n".join(lines)


def _state_sig(env) -> str:
    """Hash of the visible screen + hidden widget state (focus, drafts, calculator acc/op, ...)."""
    h = hashlib.md5()
    h.update(env.view().encode("utf-8"))
    h.update(env.screenshot_png())
    h.update(json.dumps(_state_snapshot(env), sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()[:16]


# ------------------------------------------------------------------ cross-app facts memory (guards v2)
_FIELD_RE = re.compile(r'text field "([^"]+)" value="([^"]*)"')


def update_facts(facts: dict, view: str):
    """Collect non-empty text-field values from the current screen into a persistent fact dict."""
    if view.startswith("App:") and "MODAL DIALOG OPEN" in view:
        return  # dialog views only show dialog controls; don't record dialog fields
    app = view.split("\n", 1)[0].replace("App:", "").strip() if view.startswith("App:") else "?"
    for m in _FIELD_RE.finditer(view):
        label, val = m.group(1), m.group(2)
        if not val.strip():
            continue
        if label in ("New name",):
            continue
        key = f"{app}|{label}"
        facts.pop(key, None)
        facts[key] = (app, label, val[:120])
    # cap total facts
    while len(facts) > 12:
        facts.pop(next(iter(facts)))


def render_facts(facts: dict, current_view: str, limit: int = 5):
    lines = []
    for key, (app, label, val) in list(facts.items())[-limit:]:
        if f'text field "{label}" value="{val}"' in current_view:
            continue  # already visible on the current screen
        lines.append(f'- {app} · {label} = "{val}"')
    return lines


# ------------------------------------------------------------------ task item checklist (guards v2)
_ITEM_RE = re.compile(r"'([^']{1,60})'|\"([^\"]{1,60})\"|\u2018([^\u2019]{1,60})\u2019|\u201c([^\u201d]{1,60})\u201d")


def extract_task_items(instruction: str):
    """Quoted literals in the instruction (file names, emails, values, titles)."""
    items = []
    for m in _ITEM_RE.finditer(instruction or ""):
        it = next((g for g in m.groups() if g is not None), "").strip()
        if it and it not in items:
            items.append(it)
    return items[:6]


def render_task_items(items, view: str):
    if not items:
        return []
    low = view.lower()
    out = []
    for it in items:
        out.append(f'- "{it}": ' + ("on this screen" if it.lower() in low else "NOT on this screen"))
    return out


# ------------------------------------------------------------------ calculator checklist (guards v2)
_EXPR_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?(?:\s*[+\-−×÷*/]\s*\d+(?:\.\d+)?)+)(?![\w.])")
_CALC_MULTISTEP_RE = re.compile(r"\b(first|then\s+(?:multiply|subtract|add|divide)|multiply that|times that|result\s+by|that\s+result\s+(?:by|times))\b", re.I)
# follow-up clauses in multi-step calculator tasks: "then add 18 to that result", "then multiply by 2",
# "then subtract 7 from that result", "then divide that result by 4"
_CALC_STEP_RE = re.compile(
    r"\b(?P<verb>add|subtract|multiply|multiplied|times|divide|divided)\s+"
    r"(?:(?:that|it|the)\s+(?:result\s+)?)?(?:by\s+)?(?P<num>\d+(?:\.\d+)?)",
    re.I,
)
_CALC_STEP_OP = {"add": "+", "subtract": "−", "multiply": "×", "multiplied": "×", "times": "×",
                 "divide": "÷", "divided": "÷"}


def _calc_apply(a, op, b):
    if op == "+":
        return a + b
    if op in "-−":
        return a - b
    if op in "*×":
        return a * b
    if op in "/÷":
        return None if b == 0 else a / b
    return None


def _calc_fmt(v):
    return str(int(round(v))) if abs(v - round(v)) < 1e-9 else str(round(v, 6))


def extract_calc_plan(instruction: str):
    """If the TASK contains one clean arithmetic expression (e.g. '144 ÷ 12', or a chain such as
    '250 ÷ 5, then add 18 to that result, then multiply by 2'), return {expr, buttons, expected}.
    Evaluation is left-to-right (immediate-execution calculator), matching the MockOS Calculator.
    Multi-step chains are expanded into the full button sequence (no intermediate '=' needed, since
    pressing the next operator commits the pending operation)."""
    if not instruction:
        return None
    m = _EXPR_RE.search(instruction)
    if not m:
        return None
    tail = instruction[m.end():]
    if _EXPR_RE.search(tail):
        return None  # more than one infix expression -> ambiguous, do not guess
    expr = m.group(1).strip()
    toks = re.findall(r"\d+(?:\.\d+)?|[+\-−×÷*/]", expr)
    if len(toks) < 3 or len(toks) % 2 == 0:
        return None
    buttons = []
    for t in toks:
        if re.fullmatch(r"\d+(?:\.\d+)?", t):
            buttons.extend(list(t))
        else:
            buttons.append({"*": "×", "/": "÷", "-": "−"}.get(t, t))
    expected = None
    try:
        acc = float(toks[0])
        ok = True
        for i in range(1, len(toks) - 1, 2):
            acc = _calc_apply(acc, toks[i], float(toks[i + 1]))
            if acc is None:
                ok = False
                break
        # follow-up steps ("then add 18 ...", "then multiply by 2") in order of appearance
        steps = list(_CALC_STEP_RE.finditer(tail))
        for s in steps:
            op = _CALC_STEP_OP[s.group("verb").lower()]
            num = s.group("num")
            buttons.append(op)
            buttons.extend(list(num))
            if ok:
                acc = _calc_apply(acc, op, float(num))
                if acc is None:
                    ok = False
        if ok:
            expected = _calc_fmt(acc)
    except Exception:
        expected = None
    buttons.append("=")
    return {"expr": expr, "buttons": buttons, "expected": expected}


def calc_seq_verdict(calc_plan, calc_seq, disp):
    """Classify a pressed '=' result for the guards-v2 calculator verifier (2026-12-21 fix).

    calc_seq: buttons pressed since the last clear (may include intermediate '=' presses).
    Returns (status, remaining_buttons) with status in {"match", "intermediate", "mismatch", "unknown"}.

    Fixes two bugs that made the guard tell the planner to click C on CORRECT calculations:
      1. The feedback regex captured the trailing period in the display ("71."), so the
         equality test against expected ("71") was always False.
      2. Pressing '=' mid-chain (e.g. 96÷8=12 inside 96÷8+13×3−4) was reported as
         "does NOT match!" against the FINAL expected value, pushing the planner to clear
         and restart. An intermediate result whose pressed sequence is a proper prefix of
         the canonical button list is normal and must not trigger "click C".
    """
    canon = [b for b in ((calc_plan or {}).get("buttons") or []) if b != "="]
    pressed = [b for b in (calc_seq or []) if b != "="]
    expected = (calc_plan or {}).get("expected")
    disp_s = str(disp).strip().rstrip(".")
    if expected is None or not canon:
        return ("unknown", [])
    if disp_s == "Error":
        return ("mismatch", canon)
    matches = disp_s == str(expected)
    if not matches:
        try:
            matches = abs(float(disp_s) - float(expected)) < 1e-6
        except Exception:
            matches = False
    is_prefix = len(pressed) <= len(canon) and pressed == canon[:len(pressed)]
    remaining = canon[len(pressed):] if is_prefix else []
    if is_prefix and len(pressed) < len(canon):
        return ("intermediate", remaining)
    return ("match" if matches else "mismatch", remaining)


# ------------------------------------------------------------------ verify-before-done (Round 4b)
# A `done` summary that still describes actions not yet taken (observed in premature_done failures:
# c6 "…I need to redo this", x4 "Clicking Submit order to complete the task", x8 "Now I need to open Mail…").
_DONE_INTENT_RE = re.compile(
    r"(now i (?:need|have) to|i (?:still )?need to"
    r"|need to (?:open|go|click|send|submit|save|type|fill|enter|set|select|choose|create|add|delete|edit|redo|try|scroll|switch|check|confirm|place)"
    r"|let me|i will (?:now )?(?:click|open|go|send|submit|save|type|fill|enter|set|select|choose|create|add|delete|edit|redo|try|scroll|switch|check|confirm)"
    r"|i'll (?:now )?(?:click|open|go|send|submit|save|type|fill|enter|set|select|choose|create|add|delete|edit|redo)"
    r"|next,? i|to complete the task|to finish the task|still need to|not yet (?:done|complete|submitted|sent|saved)"
    r"|which is incorrect|is incorrect|need to redo|should redo)", re.I)
_COMMIT_ORDER_RE = re.compile(r"\b(submit|place)\b.*\border\b", re.I)
_COMMIT_MAIL_RE = re.compile(r"\b(send|compose|reply)\b.*\b(e-?mail|mail|message)\b", re.I)
_SETTINGS_APPLY_RE = re.compile(r"\bapply\b", re.I)
_SETTINGS_NEG_RE = re.compile(
    r"do\s+not\s+click\s+apply|do\s+not\s+apply|without\s+(?:clicking\s+)?apply|leave\s+.*unapplied", re.I)


@dataclass
class RunConfig:
    planner: str = "qwen4"
    reasoning_effort: str = "none"
    observation: str = "ax"           # 'ax' (text control list) | 'vision' (screenshot pixels)
    grounder: str = "solfan"          # 'solfan' | 'oracle' | 'none'
    vision_scale: float = 1.0         # vision observation: screenshot scale factor (e.g. 0.75 -> 960x600)
    max_tokens: int = 1200
    temperature: float = 0.0
    parse_retries: int = 2
    repeat_hint_threshold: int = 3    # v1: same action repeated N times with no state change -> hint
    guards: str = "v2"                # 'v1' | 'v2'
    verify_done: bool = True          # Round 4b: verify-before-done guard before accepting planner `done`
    verify_done_max_vetoes: int = 2   # allow at most N done vetoes per episode, then accept `done`
    grounder_retry: bool = True       # v2: if a grounded point hits a clearly different control, retry once in fallback mode
    history_window: int = 12          # recent full steps shown verbatim (single layout)
    summary_chars: int = 700          # cap of the compressed summary of older steps
    prompt_layout: str = "single"     # 'single' (rebuilt prompt) | 'append' (append-only transcript, KV reuse)
    batch: bool = False               # allow {"action":"batch","actions":[...]}
    batch_hint: bool = False          # also actively encourage batch replies in every user message
    compact_prompt: bool = False      # short system prompt
    # ---- Round 4 (process_speed_agentloop §4 A/B) — both default on, disable with --no-ax-shortcut / --no-llm-budget
    ax_shortcut: bool = True          # resolve click(target)/drag targets from the AX text list first; Solfan only on miss
    llm_budget: bool = True           # response_format strict json_schema + max_tokens 160 + x-session-id
    stream: bool = True               # SSE streaming + early stop once a complete JSON action is followed by extra text
    run_id: str = ""                  # used for the x-session-id header (prefix-cache affinity)


def _count_actions(trace: list) -> int:
    n = 0
    for t in trace:
        a = t.get("action")
        if a is None:
            continue
        if a.get("action") == "batch":
            n += len(t.get("executed", []))
        else:
            n += 1
    return n


def run_task(task, llm, grounder, cfg: RunConfig, verbose: bool = False, shots_dir: Optional[str] = None) -> dict:
    env = task.make_env()
    memory = Memory(max_recent=cfg.history_window, max_summary_chars=cfg.summary_chars)
    t_start = time.time()
    trace: list = []
    stats = {
        "llm_calls": 0, "llm_ms": 0, "llm_queue_ms": 0, "llm_service_ms": 0, "llm_errors": 0,
        "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
        "parse_errors": 0, "parse_retries": 0, "invalid_or_rejected": 0,
        "grounder_calls": 0, "grounder_ms": 0, "grounder_cache_hits": 0, "grounder_failures": 0,
        "grounder_suspect": 0, "grounder_retries": 0, "grounder_retry_fixed": 0, "grounder_retry_ms": 0,
        # Round 4 ax-shortcut: local AX-text resolutions vs vision-grounder fallbacks
        "ax_local_hits": 0, "ax_local_ms": 0, "ax_local_exact": 0, "ax_local_substring": 0,
        "ax_local_score": 0, "ax_local_abstain": 0, "ax_fallback_calls": 0,
        # Round 4 budget: server-side compute timing (Basalt `timings`), stream early-stops
        "llm_gen_ms": 0, "llm_prompt_ms": 0, "llm_predicted_ms": 0, "llm_gen_calls": 0,
        "stream_early_stops": 0, "llm_stream_missing_usage": 0,
        "miss_clicks": 0, "noop_actions": 0, "repeat_hints": 0, "wait_actions": 0,
        "cycle_hints": 0, "confirm_verify_hints": 0, "calc_verify_hints": 0, "rename_verify_hints": 0,
        "blocked_actions": 0, "cycle_blocks": 0, "verify_done_vetoes": 0,
        "batch_calls": 0, "batch_subactions": 0,
    }
    ended_reason = "max_steps"
    done_summary = None
    prev_sig = _state_sig(env)
    last_action_sig = None
    repeat_count = 0

    guards_v2 = cfg.guards == "v2"
    vision = cfg.observation == "vision"
    append_layout = cfg.prompt_layout == "append" and not vision
    vw = int(round(1280 * cfg.vision_scale)) if vision else 1280
    vh = int(round(800 * cfg.vision_scale)) if vision else 800
    sx, sy = 1280.0 / vw, 800.0 / vh
    sys_prompt = build_system_prompt(cfg, vw, vh)

    # guards-v2 state
    facts: dict = {}
    state_hist: list = [(0, prev_sig)]   # (step_after, sig); only unique consecutive states
    sig_by_step: dict = {}
    compact_by_step: dict = {}
    blocked_sigs: set = set()
    blocked_until: int = -1
    pending_hints: list = []
    last_cycle_hint_step = -10
    last_confirm_msg = None
    last_feedback: Optional[str] = None
    task_items = extract_task_items(task.instruction) if guards_v2 else []
    calc_plan = extract_calc_plan(task.instruction) if (guards_v2 or cfg.verify_done) else None
    wid_by_step: dict = {}
    calc_seq: list = []
    done_vetoes: int = 0
    transcript: list = [{"role": "system", "content": sys_prompt}]  # append layout only

    fallback_grounder = None
    if guards_v2 and cfg.grounder_retry and isinstance(grounder, SolfanGrounder):
        other_mode = "single" if grounder.mode != "single" else "gated"
        try:
            fallback_grounder = SolfanGrounder(url=grounder.url, mode=other_mode, cache=grounder.use_cache)
        except Exception:
            fallback_grounder = None

    # Round 4 (P1): AX text-first resolver.  None when disabled (--no-ax-shortcut) or in vision mode.
    resolver = TextResolver() if (cfg.ax_shortcut and not vision) else None

    def resolve_local(target: str):
        """Try the local AX-text resolver; bump stats; return GroundResult or None (fall back)."""
        if resolver is None:
            return None
        lres = resolver.resolve(target, env)
        if lres is not None and lres.ok and lres.x is not None:
            stats["ax_local_hits"] += 1
            stats["ax_local_ms"] += lres.ms
            tier = (lres.raw or {}).get("tier")
            if tier == "exact":
                stats["ax_local_exact"] += 1
            elif tier == "substring":
                stats["ax_local_substring"] += 1
            elif tier == "score":
                stats["ax_local_score"] += 1
            return lres
        stats["ax_local_abstain"] += 1
        return None

    def llm_chat(messages: list, **kw):
        """Uniform planner call with the Round-4 budget options (gated by cfg.llm_budget / cfg.stream)."""
        kwargs = dict(reasoning_effort=cfg.reasoning_effort, max_tokens=cfg.max_tokens,
                      temperature=cfg.temperature)
        if cfg.llm_budget:
            kwargs["response_format"] = ACTION_RESPONSE_FORMAT
            kwargs["session_id"] = f"{cfg.run_id or 'agenteval'}-{task.id}"
        if cfg.stream:
            kwargs["stream"] = True
        kwargs.update(kw)
        resp = llm.chat(messages, **kwargs)
        if resp.get("early_stopped"):
            stats["stream_early_stops"] += 1
        if cfg.stream and resp.get("streamed") and not (resp.get("usage") or {}).get("prompt_tokens"):
            stats["llm_stream_missing_usage"] += 1
        return resp

    def ground_with_guard(png: bytes, target: str, rec: dict):
        """Ground `target`.  If the returned point hits no control or a control whose text clearly
        disagrees with the target (e.g. Address -> Full name), retry once with the fallback grounder
        mode (Solfan single <-> gated) and adopt the fallback if it matches the target."""
        if isinstance(grounder, OracleGrounder):
            gres = grounder.ground(png, target, env)
        else:
            gres = grounder.ground(png, target)
        stats["grounder_calls"] += 1
        stats["grounder_ms"] += gres.ms
        if gres.cached:
            stats["grounder_cache_hits"] += 1
        if not gres.ok or gres.x is None:
            return gres, None
        hit = env.hit_test(int(round(gres.x)), int(round(gres.y)))
        if fallback_grounder is None or not cfg.grounder_retry:
            return gres, hit
        mismatch = (hit is None) or (not target_matches_widget(target, hit))
        if not mismatch:
            return gres, hit
        stats["grounder_suspect"] += 1
        fb = fallback_grounder.ground(png, target)
        fb_hit = env.hit_test(int(round(fb.x)), int(round(fb.y))) if (fb.ok and fb.x is not None) else None
        fixed = fb_hit is not None and target_matches_widget(target, fb_hit)
        info = {
            "reason": ("no control at returned point" if hit is None
                       else f"hit {hit.ax!r} does not match target"),
            "primary": {"x": gres.x, "y": gres.y, "hit": hit.wid if hit else None, "ax": hit.ax if hit else None},
            "fallback": {"ok": fb.ok, "x": fb.x, "y": fb.y, "hit": fb_hit.wid if fb_hit else None,
                         "ax": fb_hit.ax if fb_hit else None, "error": fb.error},
            "adopted": bool(fixed),
        }
        stats["grounder_retries"] += 1
        stats["grounder_retry_ms"] += fb.ms
        if fixed:
            stats["grounder_retry_fixed"] += 1
            rec["grounder_retry"] = info
            return fb, fb_hit
        rec["grounder_retry"] = info
        return gres, hit

    def exec_one(action: dict, rec: dict):
        """Execute one non-batch action; fill `rec`; return (feedback, status) with status ok|fail|done."""
        a_type = action["action"]
        if a_type == "done":
            env.finish(action.get("summary", ""))
            return f"Episode finished by planner: {action.get('summary', '')}", "done"
        if a_type in ("click", "double_click"):
            if action.get("target"):
                if grounder is None and resolver is None:
                    stats["invalid_or_rejected"] += 1
                    return ("Action rejected: this agent clicks by pixel coordinates. "
                            'Reply with {"action":"click","x":<int>,"y":<int>} in 1280x800 pixel coordinates.'), "fail"
                # Round-4 P1: local AX-text resolution first (no PNG, no grounder call)
                gres = resolve_local(action["target"])
                route = "local"
                if gres is None:
                    # fallback: vision grounder (or OracleGrounder ablation) — original path
                    if grounder is None:
                        stats["invalid_or_rejected"] += 1
                        return ("Action rejected: the target is not an unambiguous visible control, and this "
                                'agent clicks by pixel coordinates. Reply with {"action":"click","x":<int>,"y":<int>}.'), "fail"
                    stats["ax_fallback_calls"] += 1
                    png = env.screenshot_png()
                    gres, _ghit = ground_with_guard(png, action["target"], rec)
                    route = "oracle" if isinstance(grounder, OracleGrounder) else "solfan"
                rec["grounder"] = {"route": route, "x": gres.x, "y": gres.y, "ms": gres.ms, "cached": gres.cached,
                                   "ok": gres.ok, "raw": gres.raw, "error": gres.error}
                if not gres.ok or gres.x is None:
                    stats["grounder_failures"] += 1
                    return (f"Action failed: the grounder could not locate target {action['target']!r} "
                            f"({gres.error}). Describe one visible control more literally."), "fail"
                x, y = gres.x, gres.y
            else:
                x, y = action.get("x"), action.get("y")
                if vision and (sx != 1.0 or sy != 1.0):
                    rec["planner_xy"] = [x, y]
                    x, y = x * sx, y * sy
                x = max(0.0, min(1279.0, x))
                y = max(0.0, min(799.0, y))
            hit = env.hit_test(int(round(x)), int(round(y)))
            rec["clicked_widget"] = hit.wid if hit else None
            rec["clicked_ax"] = hit.ax if hit else None
            if hit is None:
                stats["miss_clicks"] += 1
            else:
                cx, cy = hit.center()
                rec["offset_px"] = round(((x - cx) ** 2 + (y - cy) ** 2) ** 0.5, 1)
            fb = env.click_pixel(x, y, double=(a_type == "double_click"))
            if hit is not None:
                fb = f"Clicked control {hit.ax}. " + fb
            rec["x"], rec["y"] = x, y
            return fb, ("ok" if hit is not None else "fail")
        if a_type == "drag":
            pts = []
            for prefix in ("from", "to"):
                tgt = action.get(f"{prefix}_target")
                px, py = action.get(f"{prefix}_x"), action.get(f"{prefix}_y")
                if tgt:
                    lres = resolve_local(tgt)
                    if lres is not None and lres.ok and lres.x is not None:
                        rec.setdefault("grounder_endpoints", []).append(
                            {"endpoint": prefix, "route": "local", "x": lres.x, "y": lres.y, "ms": lres.ms,
                             "raw": lres.raw})
                        px, py = lres.x, lres.y
                    elif grounder is not None:
                        stats["ax_fallback_calls"] += 1
                        png = env.screenshot_png()
                        gres, _ = ground_with_guard(png, tgt, rec)
                        if not gres.ok or gres.x is None:
                            stats["grounder_failures"] += 1
                            return (f"Drag failed: the grounder could not locate the {prefix} target {tgt!r} "
                                    f"({gres.error})."), "fail"
                        rec.setdefault("grounder_endpoints", []).append(
                            {"endpoint": prefix,
                             "route": "oracle" if isinstance(grounder, OracleGrounder) else "solfan",
                             "x": gres.x, "y": gres.y, "ms": gres.ms, "raw": gres.raw})
                        px, py = gres.x, gres.y
                    else:
                        return (f"Drag failed: the {prefix} target {tgt!r} is not an unambiguous visible control "
                                "and no vision grounder is enabled; give from/to coordinates."), "fail"
                elif px is None or py is None:
                    return f"Drag failed: no usable '{prefix}' point (give from/to coordinates or targets).", "fail"
                elif vision and (sx != 1.0 or sy != 1.0):
                    px, py = px * sx, py * sy
                px = max(0.0, min(1279.0, float(px)))
                py = max(0.0, min(799.0, float(py)))
                pts.append((px, py))
            fb = env.drag_pixel(pts[0][0], pts[0][1], pts[1][0], pts[1][1])
            rec["x1"], rec["y1"], rec["x2"], rec["y2"] = pts[0][0], pts[0][1], pts[1][0], pts[1][1]
            ok = ("no effect" not in fb) and ("Drag start" not in fb) and ("no control" not in fb)
            return fb, ("ok" if ok else "fail")
        if a_type == "type":
            fb = env.type_text(action["text"])
            if fb.startswith("Nothing typed"):
                stats["noop_actions"] += 1
                return fb, "fail"
            return fb, "ok"
        if a_type == "key":
            return env.press_key(action["keys"]), "ok"
        if a_type == "scroll":
            fb = env.scroll(action["direction"], action["amount"])
            if fb.startswith("Nothing to scroll") or fb.startswith("Cannot scroll") or fb.startswith("Unknown"):
                stats["noop_actions"] += 1
                return fb, "fail"
            return fb, "ok"
        if a_type == "wait":
            stats["wait_actions"] += 1
            return "Waited (no change).", "ok"
        return "Unknown action.", "fail"

    def _done_summary_of(action):
        """Summary string if `action` is `done` (or a batch that contains a done), else None."""
        if not isinstance(action, dict):
            return None
        if action.get("action") == "done":
            return str(action.get("summary", "") or "")
        if action.get("action") == "batch":
            for sub in reversed(action.get("actions") or []):
                if isinstance(sub, dict) and sub.get("action") == "done":
                    return str(sub.get("summary", "") or "")
        return None

    def verify_done_guard(action):
        """Verify-before-done: return (veto, reason) for a `done` action.

        High-precision checks only (validated on 62 historical runs: 0 false vetoes on successes):
          1. Calculator: final display must equal the arithmetic in the TASK.
          2. Commit actions with verifiable state: order not submitted / email not sent / settings not applied.
          3. A modal dialog or dropdown is still open.
          4. The planner's own done summary still describes unfinished work.
        """
        if not cfg.verify_done or done_vetoes >= cfg.verify_done_max_vetoes:
            return False, ""
        summary = _done_summary_of(action)
        if summary is None:
            return False, ""
        reasons = []
        instr = task.instruction or ""
        # 1) calculator: final display must match the arithmetic in the TASK
        if env.app == "calculator" and calc_plan and calc_plan.get("expected") is not None:
            disp = str((getattr(env, "calc", None) or {}).get("display", "")).strip()
            try:
                match = abs(float(disp) - float(calc_plan["expected"])) < 1e-6
            except Exception:
                match = False
            if not match:
                reasons.append(
                    f'the Calculator display shows "{disp}", but the TASK expression "{calc_plan["expr"]}" gives '
                    f'{calc_plan["expected"]}. Click C and re-enter the buttons in order '
                    f'({", ".join(calc_plan["buttons"])}), checking the display after every press.'
                )
        # 2) commit actions that leave a verifiable state
        if _COMMIT_ORDER_RE.search(instr) and not getattr(env, "shop_orders", None):
            reasons.append('the order has not been submitted yet — click the "Submit order" button first.')
        if _COMMIT_MAIL_RE.search(instr) and not getattr(env, "outbox", None):
            if env.app != "mail":
                reasons.append('no email has been sent yet — open Mail, fill To / Subject / Message, and click "Send" '
                               '(confirm the dialog if one appears).')
            else:
                reasons.append('no email has been sent yet — click the "Send" button (and confirm the dialog) first.')
        if (_SETTINGS_APPLY_RE.search(instr) and not _SETTINGS_NEG_RE.search(instr)
                and env.app == "settings"
                and getattr(env, "settings_pending", None) != getattr(env, "settings_saved", None)):
            reasons.append('the Settings changes are not applied yet — click "Apply" first.')
        # 3) modal dialog / dropdown still open
        if getattr(env, "dialog", None) is not None:
            reasons.append('a modal dialog is still open — read it and click the correct dialog button first.')
        elif getattr(env, "dropdown", None) is not None:
            reasons.append('a dropdown menu is still open — choose an option first.')
        # 4) the planner's own summary says work remains
        m = _DONE_INTENT_RE.search(summary)
        if m:
            reasons.append(f'your summary still describes unfinished work ("{m.group(0).strip()}") — '
                           'carry out those actions before replying done.')
        if reasons:
            return True, "Action blocked by the verify-before-done guard: " + " ".join(reasons)
        return False, ""

    for step in range(1, task.max_steps + 1):
        view = env.view()
        if guards_v2:
            update_facts(facts, view)
        facts_lines = render_facts(facts, view) if guards_v2 else None
        checklist_lines = render_task_items(task_items, view) if guards_v2 else None
        history = memory.render()
        hints_now = list(pending_hints) if guards_v2 else None
        if guards_v2 and calc_plan and env.app == "calculator":
            exp = f", expected final result: {calc_plan['expected']}" if calc_plan.get("expected") else ""
            hints_now.append(
                f'CALCULATOR CHECKLIST (TASK expression "{calc_plan["expr"]}"{exp}): press these buttons IN ORDER, ending with "=": '
                + ", ".join(calc_plan["buttons"])
                + '. Intermediate displays after digit or operator presses (e.g. "7", "7.5", "4") are NORMAL and are NOT the final answer '
                  '— do NOT press C while you are still following this list. If you press "=" mid-chain, you will see an INTERMEDIATE result — '
                  'that is fine; do NOT press C, just continue with the remaining buttons from the displayed value. Only after ALL buttons in the '
                  'list (ending with "=") must the display equal the expected result; click C and restart from the first button only if that '
                  'completed sequence gives a wrong result.'
            )

        if vision:
            user_content = build_vision_user_content(task.instruction, history, step, task.max_steps,
                                                     _scaled_png(env, vw, vh), vw, vh,
                                                     facts_lines=facts_lines, hints=hints_now,
                                                     checklist_lines=checklist_lines)
            user_msg = user_content[0]["text"]
            messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_content}]
        elif append_layout:
            user_msg = build_append_user_message(task.instruction, view, step, task.max_steps,
                                                 last_feedback=last_feedback, facts_lines=facts_lines,
                                                 hints=hints_now, checklist_lines=checklist_lines)
            messages = transcript + [{"role": "user", "content": user_msg}]
        else:
            user_msg = build_user_message(task.instruction, history, view, step, task.max_steps,
                                          facts_lines=facts_lines, hints=hints_now, checklist_lines=checklist_lines)
            messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}]
        pending_hints = []
        if cfg.batch_hint and not vision:
            user_msg = user_msg + BATCH_HINT_TEXT
            if append_layout:
                messages[-1] = {"role": "user", "content": user_msg}
            else:
                messages[-1] = {"role": "user", "content": user_msg}

        resp = llm_chat(messages)
        stats["llm_calls"] += 1
        _accum_stats(stats, resp)
        if resp.get("error"):
            stats["llm_errors"] += 1
            ended_reason = "llm_error"
            trace.append({"step": step, "error": resp["error"], "llm_ms": resp.get("latency_ms")})
            break
        content = resp.get("content") or ""
        action, perr = parse_action(content)
        if action is not None and action["action"] == "batch" and not cfg.batch:
            action, perr = None, "batched actions are disabled for this run; reply with ONE single action"
        if action is None and not content.strip() and resp.get("reasoning"):
            action, perr = parse_action(resp["reasoning"][-1500:])
        parse_retries = 0
        raw_for_log = content
        retry_turns: list = []  # (user_text, assistant_raw) pairs added by corrective retries (append layout)
        last_user_text = user_msg
        while action is None and parse_retries < cfg.parse_retries:
            parse_retries += 1
            stats["parse_retries"] += 1
            example = (f'{{"action":"click","x":{vw // 2},"y":{vh // 2}}}' if vision else '{"action":"click","target":"Save button"}')
            correction = (f"Your previous reply could not be used as an action ({perr}). "
                          f"Reply with ONE valid JSON object only, for example {example}.")
            if vision:
                fix_user = [{"type": "text", "text": last_user_text + "\n\n" + correction}, user_content[1]]
                retry_messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": fix_user}]
            elif append_layout:
                retry_messages = (messages + [{"role": "assistant", "content": raw_for_log},
                                              {"role": "user", "content": correction}])
            else:
                retry_messages = [{"role": "system", "content": sys_prompt},
                                  {"role": "user", "content": last_user_text + "\n\n" + correction}]
            resp2 = llm_chat(retry_messages)
            stats["llm_calls"] += 1
            _accum_stats(stats, resp2)
            if resp2.get("error"):
                break
            action, perr = parse_action(resp2.get("content"))
            if action is not None and action["action"] == "batch" and not cfg.batch:
                action, perr = None, "batched actions are disabled for this run; reply with ONE single action"
            prev_raw = raw_for_log
            raw_for_log = resp2.get("content") or ""
            if action is not None:
                retry_turns.append((last_user_text, prev_raw))
                resp = resp2
                break
            else:
                retry_turns.append((last_user_text, prev_raw))
                last_user_text = correction

        if action is None:
            stats["parse_errors"] += 1
            fb = f"No action executed: could not parse a valid action ({perr})."
            trace.append({"step": step, "action": None, "raw": (raw_for_log or "")[:500], "parse_error": perr,
                          "parse_retries": parse_retries, "llm_ms": resp.get("latency_ms"), "feedback": fb})
            memory.add_action(step, action_compact(None, raw_for_log), fb)
            if append_layout:
                transcript.append({"role": "user", "content": user_msg})
                transcript.append({"role": "assistant", "content": raw_for_log})
            last_feedback = fb
            if verbose:
                print(f"  [{task.id}] step {step}: PARSE_ERROR {perr} | raw={raw_for_log[:120]!r}")
            continue

        # verify-before-done guard (Round 4b): reject a premature `done` action
        _veto, _why = verify_done_guard(action)
        if _veto:
            done_vetoes += 1
            stats["verify_done_vetoes"] += 1
            rec = _base_rec(step, action, raw_for_log, resp, parse_retries)
            rec["verify_done_blocked"] = True
            fb = _why + ' Do the missing steps now, then reply with a new "done" action.'
            rec["feedback"] = fb
            trace.append(rec)
            memory.add_action(step, action_compact(action), fb)
            last_feedback = fb
            pending_hints.append("The verify-before-done guard blocked your done action. " + _why)
            if append_layout:
                transcript.append({"role": "user", "content": user_msg})
                transcript.append({"role": "assistant", "content": raw_for_log})
            if verbose:
                print(f"  [{task.id}] step {step}: done -> VETO ({_why[:140]})")
            continue

        # loop-guard blocklist (guards v2): reject an action that would re-enter a short click cycle
        if (guards_v2 and blocked_sigs and step <= blocked_until and env.dialog is None
                and action_signature(action) in blocked_sigs):
            stats["blocked_actions"] += 1
            rec = _base_rec(step, action, raw_for_log, resp, parse_retries)
            rec["blocked"] = True
            fb = (f"Action blocked by the loop guard: {action_compact(action)} would re-enter the loop you were just in. "
                  "Do NOT choose it now. Pick a DIFFERENT control or action from the CURRENT SCREEN — if the item the "
                  "TASK asks for is NOT on this screen (see TASK ITEM CHECK), scroll (Files) or switch apps to find it.")
            rec["feedback"] = fb
            trace.append(rec)
            memory.add_action(step, action_compact(action), fb)
            last_feedback = fb
            pending_hints.append(
                "The loop guard BLOCKED your last action because it would re-enter a loop. Choose a different control "
                "or action now (check TASK ITEM CHECK and the CURRENT SCREEN)."
            )
            if append_layout:
                transcript.append({"role": "user", "content": user_msg})
                transcript.append({"role": "assistant", "content": raw_for_log})
            if verbose:
                print(f"  [{task.id}] step {step}: {action_compact(action)[:90]} -> BLOCKED (loop guard)")
            continue

        rec = _base_rec(step, action, raw_for_log, resp, parse_retries)
        a_type = action["action"]
        done_flag = False
        fbs: list = []

        if a_type == "batch":
            stats["batch_calls"] += 1
            rec["executed"] = []
            for sub in action["actions"]:
                sub_rec = {"action": sub}
                fb, status = exec_one(sub, sub_rec)
                sub_rec["feedback"] = fb
                rec["executed"].append(sub_rec)
                stats["batch_subactions"] += 1
                fbs.append(fb)
                if status == "done":
                    done_flag = True
                    done_summary = sub.get("summary", "")
                    ended_reason = "done"
                    break
                if status == "fail":
                    break
            fb_all = " | ".join(f"[{i + 1}] {action_compact(s['action'])} -> {s['feedback']}"
                                for i, s in enumerate(rec["executed"]))
            rec["feedback"] = fb_all
        elif a_type == "done":
            env.finish(action.get("summary", ""))
            done_summary = action.get("summary", "")
            ended_reason = "done"
            done_flag = True
            fb_all = f"Episode finished by planner: {done_summary}"
            rec["feedback"] = fb_all
            fbs.append(fb_all)
        else:
            fb_all, _status = exec_one(action, rec)
            rec["feedback"] = fb_all
            fbs.append(fb_all)

        trace.append(rec)
        memory.add_action(step, action_compact(action), fb_all)
        last_feedback = fb_all
        if append_layout:
            for (u_txt, a_raw) in retry_turns:
                transcript.append({"role": "user", "content": u_txt})
                transcript.append({"role": "assistant", "content": a_raw})
            transcript.append({"role": "user", "content": user_msg})
            transcript.append({"role": "assistant", "content": raw_for_log})
        if verbose:
            gtxt = f", ground={rec.get('grounder', {}).get('ms', 0)}ms" if rec.get("grounder") else ""
            print(f"  [{task.id}] step {step}: {action_compact(action)[:100]} -> {fb_all[:110]} "
                  f"(llm={resp.get('latency_ms')}ms{gtxt})")
        if done_flag:
            break

        # ---- after-action analysis & guards
        new_sig = _state_sig(env)
        asig = action_signature(action)
        sig_by_step[step] = asig
        compact_by_step[step] = action_compact(action)
        wids = set()
        if a_type == "batch":
            for sub in rec.get("executed", []):
                if sub.get("clicked_widget"):
                    wids.add(sub["clicked_widget"])
        elif rec.get("clicked_widget"):
            wids.add(rec["clicked_widget"])
        wid_by_step[step] = wids
        if guards_v2:
            new_hints = []
            # 1) state-cycle detection over unique consecutive states (last 8 states)
            if new_sig != prev_sig:
                match_idx = None
                for i in range(len(state_hist) - 1, max(-1, len(state_hist) - 9), -1):
                    if state_hist[i][1] == new_sig:
                        match_idx = i
                        break
                if match_idx is not None:
                    s_step = state_hist[match_idx][0]
                    cycle_steps = [k for k in range(s_step + 1, step + 1) if k in sig_by_step]
                    cyc_compacts = [compact_by_step.get(k, "?") for k in cycle_steps][-4:]
                    if step - last_cycle_hint_step >= 2:
                        new_hints.append(
                            "You are going in circles: your actions (" + "; ".join(cyc_compacts) +
                            ") brought the screen back to a state you were already in. Do NOT repeat them; choose a "
                            "DIFFERENT control or action. If the item the TASK asks for is not on this screen, scroll "
                            "(Files) or switch apps to find it."
                        )
                        stats["cycle_hints"] += 1
                        last_cycle_hint_step = step
                    # short click-cycle through nav / dialog controls -> block those click actions for the rest of the episode.
                    # (Calculator button presses are excluded: digits legitimately repeat, and a visible display can hide pending ops.)
                    eligible = any(str(w).startswith(("nav.", "dialog.")) for k in cycle_steps for w in wid_by_step.get(k, ()))
                    # If the TASK explicitly asks the planner to click Cancel, a dialog-cancel cycle is task-directed
                    # (e.g. "click Cancel ... then click Send again"), so do not arm the blocklist for it.
                    if eligible and any(str(w).startswith("dialog.cancel") for k in cycle_steps for w in wid_by_step.get(k, ())) \
                            and re.search(r"\bcancel\b", task.instruction, re.I):
                        eligible = False
                    if len(cycle_steps) <= 4 and eligible and env.dialog is None:
                        blk = set()
                        for k in cycle_steps:
                            sg = sig_by_step.get(k, "")
                            if sg.startswith(("click:", "double_click:", "type:")):
                                blk.add(sg)
                        if blk:
                            blocked_sigs = blk
                            blocked_until = step + 10
                            stats["cycle_blocks"] += 1
            # 2) confirmation-dialog target verification (quote the TASK text)
            dlg = env.dialog
            if dlg is not None and dlg.get("kind") == "confirm":
                msg = dlg.get("message", "")
                if msg != last_confirm_msg:
                    new_hints.append(
                        f'A confirmation dialog is open: "{msg}". Re-read the TASK: "{task.instruction}". If the '
                        "name/file/recipient in this dialog is not EXACTLY what the TASK asks to delete/send, click "
                        "Cancel instead of the confirm button."
                    )
                    stats["confirm_verify_hints"] += 1
                last_confirm_msg = msg
            elif dlg is not None and dlg.get("kind") == "rename":
                msg = dlg.get("message", "")
                if msg != last_confirm_msg:
                    new_hints.append(
                        f'Rename dialog: {msg} The "New name" field is pre-filled with the OLD name '
                        f'"{dlg.get("value", "")}". Before typing the new name, replace the old text: double_click the '
                        'field (selects all), or click it then press ctrl+a, or click "Clear" — otherwise your new text '
                        'is appended to the old name. Then click "Rename".'
                    )
                    stats["rename_verify_hints"] += 1
                last_confirm_msg = msg
            else:
                last_confirm_msg = None
            # 3) calculator: track pressed buttons & verify on '='
            for s in fbs:
                m = re.search(r"Pressed (.+?)\. Display: (\S+)", s)
                if m:
                    key, disp = m.group(1), m.group(2)
                    if key == "C":
                        calc_seq = []
                    else:
                        calc_seq.append(key)
                        if key == "=":
                            seq_txt = " ".join(calc_seq)
                            disp_clean = str(disp).strip().rstrip(".")
                            if calc_plan:
                                status, remaining = calc_seq_verdict(calc_plan, calc_seq, disp)
                                if status == "intermediate":
                                    new_hints.append(
                                        f'You pressed "=" on the Calculator and the display shows "{disp_clean}". The buttons you '
                                        f'pressed since the last clear were: {seq_txt}. That is an INTERMEDIATE result — you have NOT '
                                        'finished the TASK chain yet. Do NOT press "C". Continue from this displayed value with the '
                                        'remaining buttons IN ORDER: ' + ", ".join(remaining + ["="]) + '.'
                                    )
                                elif status == "match":
                                    new_hints.append(
                                        f'You pressed "=" on the Calculator and the display shows "{disp_clean}". The buttons you '
                                        f'pressed since the last clear were: {seq_txt}. The TASK expression "{calc_plan["expr"]}" '
                                        f'should give {calc_plan["expected"]} — the display MATCHES, so the calculation is correct. '
                                        'If every step of the TASK is now complete, reply with the done action (do NOT press "C").'
                                    )
                                else:
                                    req = calc_plan.get("expected")
                                    new_hints.append(
                                        f'You pressed "=" on the Calculator and the display shows "{disp_clean}". The buttons you '
                                        f'pressed since the last clear were: {seq_txt}. The TASK expression "{calc_plan["expr"]}" '
                                        f'should give {req} — the display does NOT match. Required button sequence: '
                                        + ", ".join(calc_plan["buttons"]) + '. Click "C" and re-enter the correct sequence '
                                        'carefully, checking the display after every press.'
                                    )
                                stats["calc_verify_hints"] += 1
                            else:
                                new_hints.append(
                                    f'You pressed "=" on the Calculator and the display shows "{disp_clean}". The buttons you '
                                    f'pressed since the last clear were: {seq_txt}. If the result or sequence differs '
                                    'from the TASK, click "C" and re-enter the correct sequence carefully, checking the display '
                                    "after every press."
                                )
                                stats["calc_verify_hints"] += 1
                            # keep calc_seq across '=' so a mid-chain '=' still counts as a prefix
            pending_hints.extend(new_hints)

        # anti-loop guard: identical action + unchanged state repeated
        if asig == last_action_sig and new_sig == prev_sig:
            repeat_count += 1
        else:
            repeat_count = 1 if asig == last_action_sig else 0
        if not guards_v2 and repeat_count and repeat_count % cfg.repeat_hint_threshold == 0:
            stats["repeat_hints"] += 1
            memory.add_hint(
                "You have repeated the same action several times and nothing changed on screen. "
                "Try a different control or a different approach; do not repeat it again."
            )
        elif guards_v2 and repeat_count >= 2 and repeat_count % 2 == 0:
            # same control clicked again with no visible change (e.g. clicking an already-focused field)
            stats["repeat_hints"] += 1
            pending_hints.append(
                "Your last actions selected the same control and nothing changed on screen. Do something different now "
                "(for example type into the focused field, press Tab to move to the next field, or choose another control)."
            )
        last_action_sig = asig
        prev_sig = new_sig
        if new_sig != state_hist[-1][1]:
            state_hist.append((step, new_sig))
            if len(state_hist) > 24:
                state_hist = state_hist[-24:]

    success, check_detail = task.check(env)
    total_s = time.time() - t_start
    if shots_dir:
        try:
            import os
            os.makedirs(shots_dir, exist_ok=True)
            env.render().save(os.path.join(shots_dir, f"{task.id}.png"))
        except Exception:
            pass
    if success:
        failure_category = "success"
    elif ended_reason == "done":
        failure_category = "premature_done"
    elif ended_reason == "max_steps":
        failure_category = "max_steps_exceeded"
    elif ended_reason == "llm_error":
        failure_category = "llm_error"
    else:
        failure_category = ended_reason

    return {
        "task_id": task.id,
        "category": task.category,
        "instruction": task.instruction,
        "app": task.app,
        "config": {
            "planner": cfg.planner, "reasoning_effort": cfg.reasoning_effort,
            "observation": cfg.observation, "grounder": cfg.grounder, "temperature": cfg.temperature,
            "guards": cfg.guards, "history_window": cfg.history_window, "summary_chars": cfg.summary_chars,
            "prompt_layout": cfg.prompt_layout, "batch": cfg.batch, "batch_hint": cfg.batch_hint,
            "compact_prompt": cfg.compact_prompt, "grounder_retry": cfg.grounder_retry,
            "ax_shortcut": cfg.ax_shortcut, "llm_budget": cfg.llm_budget, "stream": cfg.stream,
        },
        "success": bool(success),
        "check_detail": check_detail,
        "failure_category": failure_category,
        "ended_reason": ended_reason,
        "done_summary": done_summary,
        "steps_used": _count_actions(trace),
        "llm_turns": len([t for t in trace if t.get("action") is not None]),
        "total_steps": len(trace),
        "optimal_steps": task.optimal_steps,
        "max_steps": task.max_steps,
        "latency_s": round(total_s, 2),
        "stats": stats,
        "steps": trace,
        "final_view": env.view(),
        "final_state": _state_snapshot(env),
    }


def _base_rec(step, action, raw_for_log, resp, parse_retries):
    u = resp.get("usage") or {}
    rl = ((resp.get("metrics") or {}).get("request_latency") or {})
    queue_ms = rl.get("queue_to_start_ms")
    wall = resp.get("latency_ms") or 0
    tm = resp.get("timings") or {}
    pms = tm.get("prompt_ms") if isinstance(tm.get("prompt_ms"), (int, float)) else None
    dms = tm.get("predicted_ms") if isinstance(tm.get("predicted_ms"), (int, float)) else None
    rec = {
        "step": step, "action": action, "raw": (raw_for_log or "")[:600],
        "llm_ms": resp.get("latency_ms"), "parse_retries": parse_retries,
        "reasoning_tokens": ((u.get("completion_tokens_details") or {}).get("reasoning_tokens")),
        "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
        "cached_tokens": ((u.get("prompt_tokens_details") or {}).get("cached_tokens")),
        "queue_ms": round(queue_ms, 1) if isinstance(queue_ms, (int, float)) else None,
        "ttft_ms": round(rl.get("ttft_ms"), 1) if isinstance(rl.get("ttft_ms"), (int, float)) else None,
        "service_ms": round(max(0.0, wall - queue_ms), 1) if isinstance(queue_ms, (int, float)) else None,
        # server-side compute timing (Basalt `timings`, Splash `timings`): queue-free speed signal
        "prompt_ms": pms, "predicted_ms": dms,
        "gen_ms": round(pms + dms, 1) if (pms is not None and dms is not None) else None,
        "cache_n": tm.get("cache_n"), "prompt_n": tm.get("prompt_n"), "predicted_n": tm.get("predicted_n"),
        "early_stopped": bool(resp.get("early_stopped")),
    }
    return rec


def _accum_stats(stats: dict, resp: dict):
    u = resp.get("usage") or {}
    rl = ((resp.get("metrics") or {}).get("request_latency") or {})
    stats["prompt_tokens"] += u.get("prompt_tokens") or 0
    stats["cached_tokens"] += ((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    stats["completion_tokens"] += u.get("completion_tokens") or 0
    stats["reasoning_tokens"] += ((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    latency = resp.get("latency_ms") or 0
    stats["llm_ms"] += latency
    q = rl.get("queue_to_start_ms")
    if isinstance(q, (int, float)):
        stats["llm_queue_ms"] += q
        stats["llm_service_ms"] += max(0, latency - q)
    tm = resp.get("timings") or {}
    pms, dms = tm.get("prompt_ms"), tm.get("predicted_ms")
    if isinstance(pms, (int, float)) and isinstance(dms, (int, float)):
        stats["llm_gen_calls"] += 1
        stats["llm_prompt_ms"] += pms
        stats["llm_predicted_ms"] += dms
        stats["llm_gen_ms"] += pms + dms


def _state_snapshot(env) -> dict:
    return {
        "app": env.app,
        "notes": env.notes,
        "notes_editing": env.notes_editing,
        "notes_draft": env.notes_draft,
        "files": env.files,
        "files_scroll": env.files_scroll,
        "settings_pending": env.settings_pending,
        "settings_saved": env.settings_saved,
        "shop": env.shop,
        "shop_orders": env.shop_orders,
        "mail": env.mail,
        "outbox": env.outbox,
        "calc": env.calc,
        "focus": env.focus,
        "select_all": env.select_all,
        "dialog_open": env.dialog is not None,
        "dropdown_open": env.dropdown is not None,
        "statuses": [env.notes_status, env.settings_status, env.shop_status, env.mail_status, env.files_status],
    }