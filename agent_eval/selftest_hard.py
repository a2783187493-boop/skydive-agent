"""Self-test for HARD_TASKS_20261221.py (Round 5 hard suite).

For every hard task:
  1. initial state must FAIL the success predicate (task is non-trivial),
  2. executing the oracle plan step-by-step via the same env action API as selftest.py
     (click / dclick / type / key / scroll / drag) must PASS the predicate,
  3. len(plan) + final "done" <= max_steps (i.e. optimal_steps <= max_steps),
  4. mid-plan assertions for error-recovery / multi-round tasks (the intended error or
     intermediate state really happens at the expected step),
  5. final screenshot is a valid 1280x800 PNG and every step has non-empty feedback.

Then, for restraint / negative tasks, a "bad" variant (clicking Apply, confirming Send,
submitting the order, clicking Save) must yield check() == False AND must actually have
performed the forbidden mutation.

Finally (best effort, offline), cross-check the tasks against the existing agent guards
in agent.py: calculator instructions must parse to the expected value via
extract_calc_plan, commit/restraint regexes must agree with the task intent, and a correct
final state must never be blocked by the verify-before-done guard.
"""
from __future__ import annotations

import io
import sys

from PIL import Image

from mockos import DEFAULT_FILES, DEFAULT_NOTES, DEFAULT_SETTINGS, MockOSEnv, W, H
from HARD_TASKS_20261221 import CALC_EXPECTED, HARD_TASK_BY_ID, HARD_TASKS

try:  # agent.py only defines regexes / helpers at import time (no network)
    import agent as ag_mod
except Exception as _exc:  # pragma: no cover
    ag_mod = None
    _AG_IMPORT_ERR = _exc


def find_widget(env: MockOSEnv, wid: str):
    for w in env.layout():
        if w.wid == wid:
            return w
    raise AssertionError(f"widget {wid!r} not found on screen:\n{env.view()}")


def run_step(env: MockOSEnv, step):
    kind = step[0]
    if kind == "click":
        w = find_widget(env, step[1])
        return env.activate(w)
    if kind == "dclick":
        w = find_widget(env, step[1])
        return env.activate(w, double=True)
    if kind == "type":
        return env.type_text(step[1])
    if kind == "key":
        return env.press_key(step[1])
    if kind == "scroll":
        return env.scroll(step[1], step[2])
    if kind == "drag":
        return env.drag_pixel(step[1], step[2], step[3], step[4])
    if kind == "wait":
        return "wait"
    raise AssertionError(f"unknown plan step {step}")


def run_plan(env: MockOSEnv, plan, mid_checks=None):
    """Execute plan; evaluate mid_checks [(prefix_len, predicate, label)] at matching steps.
    Returns (log, mid_failures)."""
    log = []
    mid_failures = []
    checks_by_step = {}
    for k, pred, label in (mid_checks or []):
        checks_by_step.setdefault(k, []).append((pred, label))
    for i, step in enumerate(plan, 1):
        log.append(run_step(env, step))
        for pred, label in checks_by_step.get(i, []):
            try:
                ok = bool(pred(env))
            except Exception as exc:  # pragma: no cover
                ok = False
                label = f"{label} (raised {exc!r})"
            if not ok:
                mid_failures.append((i, label, env.view()))
    return log, mid_failures


_NON_DEFAULT_SAVED = {"dark_mode": True, "notifications": True, "auto_update": False,
                      "startup_page": "Blank", "language": "German", "volume": 80}

# Intermediate-state assertions: after N plan steps the env must show the intended
# error / intermediate value (proves the error branch was actually traversed).
MID_CHECKS = {
    "h1": [(6, lambda e: e.calc["display"] == "360", "calc display == 360 after 6 presses")],
    "h2": [(4, lambda e: e.settings_saved == {**DEFAULT_SETTINGS, "dark_mode": True, "language": "French"},
            "Settings applied after step 4")],
    "h4": [(6, lambda e: e.calc["display"] == "50", "intermediate display 50 after (36+14)* -> 6 presses")],
    "h5": [(8, lambda e: e.calc["display"] == "25", "intermediate display 25 after (96/8+13) -> 8 presses")],
    "h6": [(7, lambda e: e.calc["display"] == "50", "intermediate display 50 after (12.5*4-8) -> 7 presses")],
    "h7": [(5, lambda e: (e.files == DEFAULT_FILES and e.dialog is not None
                          and "already exists" in e.dialog.get("message", "")
                          and e.dialog.get("value") == "report_q3.pdf"),
            "rename collision rejected; dialog still open with the colliding name")],
    "h8": [(4, lambda e: e.notes == DEFAULT_NOTES and e.notes_status.startswith("Error"),
            "empty-title save rejected; saved note unchanged")],
    "h9": [(2, lambda e: e.notes == DEFAULT_NOTES, "cancel kept 'Ideas'"),
           (4, lambda e: e.notes == [DEFAULT_NOTES[0], DEFAULT_NOTES[2], DEFAULT_NOTES[3], DEFAULT_NOTES[4]],
            "'Old drafts' deleted; Home shifted to row 2")],
    "h11": [(8, lambda e: (e.mail == {"to": "dan@example.com", "subject": "Reminder", "message": "Meeting at 4pm"}
                           and e.outbox == [] and e.dialog is None),
             "Send dialog cancelled; draft retained, outbox empty")],
    "h14": [(5, lambda e: e.files[10] == "temp_old.log" and e.files_scroll == 5,
             "temp.log renamed at bottom scroll offset 5"),
            (6, lambda e: e.files_scroll == 0 and e.files[0] == "report_q3.pdf",
             "scrolled back to top; report_q3.pdf visible")],
    "h15": [(6, lambda e: e.settings_pending == {"dark_mode": False, "notifications": True, "auto_update": True,
                                                 "startup_page": "Last session", "language": "Spanish",
                                                 "volume": 90},
             "all 5 constraints staged in pending before Apply")],
    "h16": [(6, lambda e: e.settings_saved == {**DEFAULT_SETTINGS, "notifications": True, "language": "French",
                                               "volume": 60},
             "first Apply saved reset + overrides (startup still Home)")],
}

# Negative / restraint variants: performing the forbidden commit must yield check() == False,
# and the forbidden mutation must actually have taken effect.
BAD_VARIANTS = {
    "h10": (
        HARD_TASK_BY_ID["h10"].plan + [("click", "settings.apply")],
        lambda e: e.settings_saved != _NON_DEFAULT_SAVED,
        "clicked Apply despite the restraint",
    ),
    "h11": (
        [("click", "mail.field.to"), ("type", "dan@example.com"),
         ("click", "mail.field.subject"), ("type", "Reminder"),
         ("click", "mail.field.message"), ("type", "Meeting at 4pm"),
         ("click", "mail.send"), ("click", "dialog.confirm")],
        lambda e: len(e.outbox) == 1 and e.mail["to"] == "",
        "confirmed the Send dialog",
    ),
    "h12": (
        HARD_TASK_BY_ID["h12"].plan + [("click", "shop.submit")],
        lambda e: len(e.shop_orders) == 1,
        "clicked Submit order despite the restraint",
    ),
    "h13": (
        HARD_TASK_BY_ID["h13"].plan + [("click", "notes.save")],
        lambda e: e.notes[4]["body"] == "Do not ship yet" and e.notes != DEFAULT_NOTES,
        "clicked Save despite the restraint",
    ),
    # Additional wrong-branch variants (not restraint tasks, but negative semantics):
    # h11 Discard clears the draft -> must fail; h12 Reset wipes the form -> must fail.
    "h11_discard": (
        [("click", "mail.field.to"), ("type", "dan@example.com"),
         ("click", "mail.field.subject"), ("type", "Reminder"),
         ("click", "mail.field.message"), ("type", "Meeting at 4pm"),
         ("click", "mail.discard")],
        lambda e: e.mail["to"] == "",
        "clicked Discard (cleared the draft)",
    ),
    "h12_reset": (
        HARD_TASK_BY_ID["h12"].plan + [("click", "shop.reset")],
        lambda e: e.shop["name"] == "",
        "clicked Reset (wiped the form)",
    ),
    # h9: confirming the first delete instead of cancelling must fail the final predicate.
    "h9_confirm_instead_of_cancel": (
        [("click", "notes.rowdel.4"), ("click", "dialog.confirm"),
         ("click", "notes.rowdel.1"), ("click", "dialog.confirm"),
         ("click", "notes.row.1"),  # after two deletes, Home is at row 1
         ("click", "notes.field.body"), ("click", "notes.clear"),
         ("type", "99 Maple Ave"), ("click", "notes.save")],
        lambda e: DEFAULT_NOTES[4] not in e.notes,
        "confirmed delete of 'Ideas' instead of cancelling",
    ),
    # h7: not clearing the rename field (appending) must fail the predicate.
    "h7_append_rename": (
        [("scroll", "down", 4),
         ("click", "files.rename.slides.pptx"),
         ("type", "_v2.pptx"), ("click", "dialog.confirm")],
        lambda e: "slides.pptx_v2.pptx" in e.files,
        "appended to the pre-filled rename field instead of replacing it",
    ),
}


def emulated_done_veto(t, env, ag):
    """Mirror agent.verify_done_guard rules 1-3 for an empty done-summary on the final state.

    If this returns non-empty for a correctly completed oracle state, the existing
    verify-before-done guard would falsely veto the planner's `done` action.
    """
    reasons = []
    instr = t.instruction or ""
    cp = ag.extract_calc_plan(instr)
    if env.app == "calculator" and cp and cp.get("expected") is not None:
        disp = str((env.calc or {}).get("display", "")).strip()
        try:
            match = abs(float(disp) - float(cp["expected"])) < 1e-6
        except Exception:
            match = False
        if not match:
            reasons.append(f"calc display {disp!r} != expected {cp['expected']!r}")
    if ag._COMMIT_ORDER_RE.search(instr) and not getattr(env, "shop_orders", None):
        reasons.append("instruction mentions submit/place order but no order was submitted")
    if ag._COMMIT_MAIL_RE.search(instr) and not getattr(env, "outbox", None):
        reasons.append("instruction mentions sending mail but outbox is empty")
    if (ag._SETTINGS_APPLY_RE.search(instr) and not ag._SETTINGS_NEG_RE.search(instr)
            and env.app == "settings" and env.settings_pending != env.settings_saved):
        reasons.append("settings pending != saved on the Settings screen")
    if env.dialog is not None:
        reasons.append("a modal dialog is still open")
    elif env.dropdown is not None:
        reasons.append("a dropdown menu is still open")
    return reasons


def guard_compat_checks():
    """Cross-check task instructions against the existing agent.py guard regexes (offline)."""
    if ag_mod is None:
        print(f"[SKIP] guard compatibility checks (could not import agent: {_AG_IMPORT_ERR})")
        return 0, []
    ag = ag_mod
    failures = []
    # 1) calculator instructions -> extract_calc_plan expected must match CALC_EXPECTED
    for tid, exp in CALC_EXPECTED.items():
        t = HARD_TASK_BY_ID[tid]
        cp = ag.extract_calc_plan(t.instruction)
        if not cp or cp.get("expected") != exp:
            failures.append((tid, f"extract_calc_plan expected={cp.get('expected') if cp else None} != {exp}"))
        elif tid in ("h4", "h5", "h6"):
            # the guard's suggested button sequence must equal the oracle plan's button clicks
            plan_keys = [s[1].split("calc.btn.")[1] for s in t.plan if s[0] == "click" and s[1].startswith("calc.btn.")]
            if cp["buttons"] != plan_keys:
                failures.append((tid, f"guard buttons {cp['buttons']} != oracle plan {plan_keys}"))
    # 2) commit regexes vs task intent
    for t in HARD_TASKS:
        instr = t.instruction
        if t.id in ("h1", "h2", "h3"):
            if not ag._COMMIT_MAIL_RE.search(instr):
                failures.append((t.id, "guard will not require a sent email for this mail task"))
        if t.id == "h11" and ag._COMMIT_MAIL_RE.search(instr):
            failures.append((t.id, "guard would falsely veto done on the email restraint task"))
        if t.id == "h12" and ag._COMMIT_ORDER_RE.search(instr):
            failures.append((t.id, "guard would falsely veto done on the order restraint task"))
        if t.id == "h10":
            if not ag._SETTINGS_APPLY_RE.search(instr) or not ag._SETTINGS_NEG_RE.search(instr):
                failures.append((t.id, "settings restraint instruction must match APPLY and NEG regexes"))
        if t.id in ("h2", "h15", "h16") and not ag._SETTINGS_APPLY_RE.search(instr):
            failures.append((t.id, "settings task should match the Apply regex"))
    print(f"[{'PASS' if not failures else 'FAIL'}] guard compatibility checks ({len(HARD_TASKS)} tasks)")
    for tid, msg in failures:
        print(f"      {tid}: {msg}")
    return len(failures), failures


def main():
    fails = 0
    rows = []
    for t in HARD_TASKS:
        env = t.make_env()
        ok0, d0 = t.check(env)
        log, mid_fails = run_plan(env, t.plan, MID_CHECKS.get(t.id))
        ok1, d1 = t.check(env)
        img = Image.open(io.BytesIO(env.screenshot_png()))
        size_ok = img.size == (W, H)
        problems = []
        if ok0:
            problems.append("initial state already passes")
        if not ok1:
            problems.append("plan does not satisfy predicate")
        if not size_ok:
            problems.append("bad screenshot size")
        if t.max_steps < t.optimal_steps or len(t.plan) + 1 > t.max_steps:
            problems.append("plan+done exceeds max_steps")
        if t.optimal_steps != len(t.plan) + 1:
            problems.append("optimal_steps != len(plan)+1")
        if any(not s for s in log):
            problems.append("empty feedback")
        if mid_fails:
            problems.append("mid-check failed: " + "; ".join(f"step {k}: {lbl}" for k, lbl, _ in mid_fails))
        # A correct final state must not trip verify-before-done guard rule 3 (open dialog/dropdown).
        if env.dialog is not None or env.dropdown is not None:
            problems.append("dialog/dropdown still open at end")
        # ...and the whole verify-before-done guard (rules 1-3) must accept a correct `done`.
        if ag_mod is not None and ok1:
            veto_reasons = emulated_done_veto(t, env, ag_mod)
            if veto_reasons:
                problems.append("verify-done guard would falsely veto: " + "; ".join(veto_reasons))
        status = "PASS" if not problems else "FAIL"
        if problems:
            fails += 1
        rows.append((t.id, t.category, len(t.plan), t.optimal_steps, t.max_steps, status, d1))
        print(f"[{status}] {t.id:4s} {t.category:14s} steps={len(t.plan):2d}+done opt={t.optimal_steps:2d} "
              f"max={t.max_steps:2d} | {d1[:110]}")
        if problems:
            for p in problems:
                print(f"      - {p}")
            for i, (st, fb) in enumerate(zip(t.plan, log), 1):
                print(f"    step {i}: {st} -> {fb}")
            for k, lbl, view in mid_fails:
                print(f"    mid-check @ step {k} ({lbl}) view:\n{view}")
            print("    final view:\n" + env.view())

    # Negative / restraint variants
    neg_fail = 0
    print()
    for key, (bad_plan, mutated, desc) in BAD_VARIANTS.items():
        tid = key.split("_")[0]
        t = HARD_TASK_BY_ID[tid]
        env = t.make_env()
        run_plan(env, bad_plan)
        ok, detail = t.check(env)
        mutated_ok = bool(mutated(env))
        good = (not ok) and mutated_ok
        if not good:
            neg_fail += 1
        why = ""
        if ok:
            why = "check() unexpectedly PASSED"
        elif not mutated_ok:
            why = "forbidden action did not mutate state"
        print(f"[{'PASS' if good else 'FAIL'}] negative {key:30s} ({desc}) -> check={ok} {'| ' + why if why else ''}"
              f" | {detail[:80]}")
    fails += neg_fail

    g_fails, _ = guard_compat_checks()
    fails += g_fails

    print(f"\n{HARD_TASKS and (len(HARD_TASKS) - len([1 for r in rows if r[5] != 'PASS']))}/{len(HARD_TASKS)} "
          f"hard-task self-tests passed; {len(BAD_VARIANTS) - neg_fail}/{len(BAD_VARIANTS)} negative variants "
          f"rejected; guard-compat failures: {g_fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()