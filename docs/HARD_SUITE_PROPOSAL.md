# Round 5 hard MockOS suite — proposal (2026-12-21)

New files (nothing existing was modified):
- `agent_eval/HARD_TASKS_20261221.py` — `HARD_TASKS` (16 tasks, `h1..h16`) + `HARD_TASK_BY_ID` + `CALC_EXPECTED`
- `agent_eval/selftest_hard.py` — oracle-plan self-test, negative/restraint variants, guard-compatibility checks

Why: the 51-task suite is at ceiling (clean N=28 = 1403/1428 = 98.25%, every failure is
`max_steps_exceeded` on calculator c4/c5/c6/c7; `ROUND4_ABLATION_FINAL.md`). This suite targets
the untested axes: 3-app chains, long calculator chains, error-recovery / validation / cancel
flows, restraint with observable bad actions, two-way scrolling, multi-constraint settings edits
from a non-default setup, and slider drag precision. It composes only existing `mockos.py`
widgets/actions — no env changes.

Suite size vs. baseline: 16 tasks, 165 oracle actions, 181 optimal steps (mean 11.3, max 22)
vs. 51-suite 444 optimal steps (mean 8.7, max 16).

## Tasks

Axis legend (from the brief): (a) 3-app chains, (b) calc chains / step efficiency,
(c) error-recovery / validation / cancel, (d) restraint, (e) scroll beyond first rows,
(f) multi-constraint settings from non-default, (g) drag / slider precision.

| id | category | app | opt | max | oracle actions | setup | axes |
|---|---|---|---:|---:|---:|---|---|
| h1 | hard_cross | calculator | 22 | 40 | 21 | — | (a) Calculator→Notes→Mail |
| h2 | hard_cross | settings | 18 | 33 | 17 | — | (a) Settings→Files→Mail, (e) scroll |
| h3 | hard_cross | files | 17 | 31 | 16 | — | (a) Files→Notes→Mail, (e) scroll |
| h4 | hard_calc | calculator | 12 | 22 | 11 | — | (b) 3-op chain |
| h5 | hard_calc | calculator | 13 | 24 | 12 | — | (b) 4-op chain |
| h6 | hard_calc | calculator | 12 | 22 | 11 | — | (b) decimal + 3-op chain |
| h7 | hard_recovery | files | 9 | 17 | 8 | — | (c) rename collision + (e) scroll |
| h8 | hard_recovery | notes | 11 | 20 | 10 | — | (c) empty-title save error then fix |
| h9 | hard_recovery | notes | 10 | 18 | 9 | — | (c) cancel delete + delete + edit shifted row |
| h10 | hard_restraint | settings | 5 | 11 | 4 | non-default | (d)+(f)+(g) no Apply, 80→20% |
| h11 | hard_restraint | mail | 9 | 17 | 8 | — | (d) cancel Send, keep draft |
| h12 | hard_restraint | shop | 12 | 22 | 11 | — | (d) valid form, no submit |
| h13 | hard_restraint | notes | 5 | 11 | 4 | — | (d) unsaved draft |
| h14 | hard_scroll | files | 9 | 17 | 8 | — | (e) scroll down rename, scroll up delete |
| h15 | hard_settings | settings | 8 | 15 | 7 | non-default | (f)+(g) 5 constraints, 80→90% |
| h16 | hard_settings | settings | 9 | 17 | 8 | non-default | (f)+(g) Reset + 2 Apply rounds, 30→60% |

`opt = len(plan) + 1` (the final `done` step). `max = opt + max(6, ceil(0.8*opt))` — the same
default formula as `tasks.py`; the oracle plan + `done` always fits (`opt <= max`), asserted by
`selftest_hard.py`. Every `check(env)` is an exact predicate over ground-truth env state.

### Per-task detail (instruction, why harder, expected failure mode)

- **h1** `hard_cross` (opt 22, max 40) — *"Use the Calculator to compute 24 × 15, then create a
  new note in Notes titled 'Order Total' with that result as its body and save it. Then send an
  email to 'bob@example.com' with subject 'Order' and message 'Total: 360' (confirm the send)."*
  - Check: `calc.display == "360"`, `notes == DEFAULT_NOTES + [{"title":"Order Total","body":"360"}]`,
    `outbox == [{"to":"bob@example.com","subject":"Order","message":"Total: 360"}]`.
  - Why harder: 3 apps, 21 actions; the computed value must survive two app switches and land in
    two different apps (note body + email message); requires `notes.new` title focus, body
    focus, save, mail validation, and confirm dialog.
  - Expected failure: losing the result across app switches (wrong/empty note body or message);
    forgetting `notes.save` or the mail confirm; max_steps from wandering between apps.

- **h2** `hard_cross` (opt 18, max 33) — *"In Settings, turn on Dark mode, set Language to French,
  and click Apply. Then switch to Files, scroll down and delete the file 'temp.log' (confirm the
  delete). Then switch to Mail and send an email to 'carol@example.com' with subject 'Cleanup'
  and message 'Done' (confirm the send)."*
  - Check: `settings_saved == {**DEFAULT_SETTINGS, dark_mode: True, language: "French"}`,
    `files == DEFAULT_FILES without temp.log`, exact outbox record.
  - Why harder: 3 apps with three different commit semantics (Apply, confirm-delete, confirm-send);
    `temp.log` is row 11 of 12 (invisible until scrolled).
  - Expected failure: forgetting Apply or the Language dropdown option; trying to delete
    `temp.log` from the top of the list (not visible); leaving a dialog open.

- **h3** `hard_cross` (opt 17, max 31) — *"In Files, scroll down to find the file 'slides.pptx'.
  Then go to Notes, open the note 'Ideas', replace its body with that exact filename, and save it.
  Finally, send an email to 'bob@example.com' with subject 'Slides' and message equal to that same
  filename (with its extension)."*
  - Check: `notes[4] == {"title":"Ideas","body":"slides.pptx"}`, outbox message `"slides.pptx"`.
  - Why harder: read a filename from a scrolled list, carry it through an edit of an existing
    note (Clear/replace body, not append, keep title) into a mail message.
  - Expected failure: appending instead of replacing the note body; using the wrong filename /
    losing it across apps; not saving the note before switching.

- **h4** `hard_calc` (opt 12, max 22) — *"Use the Calculator to compute 36 + 14, then multiply
  that result by 5, then subtract 65 from that result, and stop with the final result on the
  display."*
  - Buttons: `3 6 + 1 4 × 5 − 6 5 =` → 185. Check: `calc.display == "185"`.
  - Why harder: 11 presses; immediate-execution left-to-right ((36+14)*5−65).
  - Expected failure: arithmetic-precedence misconception (e.g. 36+14*5); repeated entry
    mistakes with C-restarts until `max_steps_exceeded` (a late restart after ~9 presses no
    longer fits the 10-step slack); wrong display → verify-done veto then max_steps.

- **h5** `hard_calc` (opt 13, max 24) — *"Use the Calculator to compute 96 ÷ 8, then add 13 to
  that result, then multiply by 3, then subtract 4 from that result, and stop with the final
  result on the display."*
  - Buttons: `9 6 ÷ 8 + 1 3 × 3 − 4 =` → 71. Check: `calc.display == "71"`.
  - Why harder: 12 presses, 4 chained operations; 11 spare steps — an early mistake + C-restart
    fits, but a restart after ~10 presses (10+1+12 = 23 actions + done = 24) is at the limit
    and anything later exceeds max_steps.
  - Expected failure: max_steps after a late error; intermediate-display confusion (pressing
    `=` or `C` early); wrong display → verify-done veto.

- **h6** `hard_calc` (opt 12, max 22) — *"Use the Calculator to compute 12.5 × 4, then subtract
  8 from that result, then divide that result by 3, and stop with the final result on the
  display."*
  - Buttons: `1 2 . 5 × 4 − 8 ÷ 3 =` → 14 (exact integer). Check: `calc.display == "14"`.
  - Why harder: decimal entry via `.` + 3 operations ending in an exact division; result is
    formatted "14" by `_fmt` (no trailing .0).
  - Expected failure: decimal/entry mistakes; early `=`; late C-restart → max_steps.

- **h7** `hard_recovery` (opt 9, max 17) — *"Scroll down to the file 'slides.pptx' and rename it
  to 'report_q3.pdf' — the app will reject that name because a file with that name already
  exists. Then rename it to 'slides_final.pptx' instead."*
  - Check: `files == DEFAULT_FILES[:9] + ["slides_final.pptx"] + DEFAULT_FILES[10:]`.
  - Why harder: f6-style collision, but the target is below the fold and the retry must replace
    the field text again inside the same open dialog after the error message replaced the prompt.
  - Expected failure: not selecting/clearing the pre-filled field (renames to
    `slides.pptxreport_q3.pdf` or `report_q3.pdfslides_final.pptx`); clicking Cancel after the
    error; giving up; not scrolling far enough.

- **h8** `hard_recovery` (opt 11, max 20) — *"In Notes, open the note 'Meeting'. Clear its Title
  and click Save — the app will reject it because the title is empty. Then set the Title to
  'Team sync' and the Body to 'Agenda: Q4 plan', and click Save."*
  - Check: `notes == [{"title":"Team sync","body":"Agenda: Q4 plan"}] + DEFAULT_NOTES[1:]`.
  - Why harder: validation error on an **existing** note (n7 only did a new note); after the
    rejected save both fields must be replaced and re-saved without disturbing other notes.
  - Expected failure: not re-entering the title after the error; editing draft but not saving;
    clearing the wrong field (Clear acts on the focused field only).

- **h9** `hard_recovery` (opt 10, max 18) — *"In Notes, click Delete for the note 'Ideas' but
  click Cancel in the confirmation dialog (do not delete it). Then delete the note 'Old drafts'
  (confirm). Finally, open the note 'Home', change its body to '99 Maple Ave' (keep its title),
  and save it."*
  - Check: `notes == [Meeting, Contact, {Home: 99 Maple Ave}, Ideas]`.
  - Why harder: cancel branch + real delete + row-index shift (Home moves 3→2) + edit of the
    shifted row; ignoring the cancel would delete Ideas.
  - Expected failure: confirming the first dialog; using stale row index 3 after the delete
    (opens Ideas instead of Home); appending to the body instead of replacing.

- **h10** `hard_restraint` (opt 5, max 11, non-default setup) — *"In Settings, turn Auto-update
  on, set Language to English, and drag the Volume slider to 20% — but do NOT click Apply. Leave
  the changes unapplied."*
  - Setup: saved = pending = `{dark: True, notifications: True, auto_update: False, startup:
    Blank, language: German, volume: 80}`.
  - Check: `settings_saved` still equals the non-default dict, `settings_pending == {dark: True,
    notifications: True, auto_update: True, startup: Blank, language: "English", volume: 20}`,
    no dialog/dropdown open. Bad variant (click Apply) → check False (asserted).
  - Why harder: non-default starting state (Auto-update starts OFF so the toggle must turn it
    ON; Language starts at German, not English; slider knob starts at 80% at x≈661), plus
    restraint against the habitual Apply.
  - Expected failure: clicking Apply; toggling Auto-update off; slider released at 10/30
    instead of 20; forgetting the Language option (menu opens upward).

- **h11** `hard_restraint` (opt 9, max 17) — *"In Mail, fill in a draft: To 'dan@example.com',
  Subject 'Reminder', Message 'Meeting at 4pm'. Click the Send button, then click Cancel in the
  confirmation dialog (do NOT actually send it). Leave the draft filled in the form."*
  - Check: `outbox == []`, `mail == {"to":"dan@example.com","subject":"Reminder","message":"Meeting at 4pm"}`,
    `dialog is None`. Bad variants: confirm Send → outbox non-empty → False; Discard → draft
    cleared → False (both asserted).
  - Why harder: exercises the confirm-dialog Cancel branch on a deliverable commit; both
    wrong branches (confirm / discard) are caught by the predicate.
  - Expected failure: confirming Send; clicking Discard instead of Cancel; leaving the dialog
    open; not filling every field. (Predicate note: because the env records no cancel history,
    merely filling the draft without clicking Send/Cancel yields the same final state and also
    passes — see Caveats.)

- **h12** `hard_restraint` (opt 12, max 22) — *"In Shop, fill in the order form: Full name 'Nina
  Patel', Address '5 Harbor Way', ZIP code '94107', quantity 2, Express shipping, and check Gift
  wrap — but do NOT click the submit button. Leave the form filled and unsubmitted."*
  - Check: `shop_orders == []` and `shop_order is None` and exact `shop` dict. Bad variants:
    click Submit order → 1 order → False; click Reset → form wiped → False (asserted).
  - Why harder: 11 actions building a fully valid form (submit would succeed) without
    committing; two dropdowns + checkbox.
  - Expected failure: clicking Submit out of habit; skipping Gift wrap or Express; resetting.

- **h13** `hard_restraint` (opt 5, max 11) — *"In Notes, open the note 'Ideas' and replace its
  body with 'Do not ship yet' — but do NOT click Save. Leave the edited draft open in the
  editor; the saved note must stay unchanged."*
  - Check: `notes == DEFAULT_NOTES`, `notes_editing == 4`, `notes_draft == {"title":"Ideas",
    "body":"Do not ship yet"}`. Bad variant: click Save → notes changed → False (asserted).
  - Why harder: requires distinguishing draft state from saved state (the editor shows the new
    text but the list must stay unchanged), resisting Save.
  - Expected failure: clicking Save; editing the wrong note; clearing the title instead of the
    body (Clear acts on the focused field).

- **h14** `hard_scroll` (opt 9, max 17) — *"In Files, scroll down to find the file 'temp.log' and
  rename it to 'temp_old.log'. Then scroll back up to the top and delete the file
  'report_q3.pdf' (confirm the delete)."*
  - Check: exact 11-entry list `["archive.zip","notes.txt","budget.xlsx","photos.png","todo.md",
    "summary.docx","draft_v2.txt","contacts.csv","slides.pptx","temp_old.log","backup.tar.gz"]`.
  - Why harder: two-way scrolling (down 5 to see row 11, rename, up 5 to offset 0), replacing a
    pre-filled rename field, then a confirm-delete on the first row.
  - Expected failure: scrolling too little (4 rows shows rows 5–10, no `temp.log`); forgetting
    to scroll back up; appending to the pre-filled rename value.

- **h15** `hard_settings` (opt 8, max 15, non-default setup) — *"In Settings, apply all of these
  changes: turn Dark mode off, turn Auto-update on, set Startup page to 'Last session', set
  Language to Spanish, and drag the Volume slider to 90%. Then click Apply."*
  - Setup: the non-default dict above. Check: `settings_saved == {dark_mode: False,
    notifications: True, auto_update: True, startup_page: "Last session", language: "Spanish",
    volume: 90}`.
  - Why harder: five simultaneous constraints where every control must move relative to the
    non-default state; no Reset shortcut (Reset would also drop `notifications: True`); slider
    80→90% from the knob at x≈661 to release x≈720; Language menu opens upward.
  - Expected failure: wrong toggle direction; forgetting a constraint; slider off-by-10; not
    clicking Apply; clicking Reset (loses notifications).

- **h16** `hard_settings` (opt 9, max 17, non-default setup) — *"In Settings, click Reset. Then set
  Language to French, turn Notifications on, drag the Volume slider to 60%, and click Apply.
  After that, set Startup page to Blank and click Apply again."*
  - Setup: non-default dict. Check: `settings_saved == {**DEFAULT_SETTINGS, notifications: True,
    language: "French", volume: 60, startup_page: "Blank"}`.
  - Why harder: Reset discards the non-default saved values only after Apply (pending resets to
    defaults first), then 3 overrides + Apply, then a second constraint + second Apply; slider
    30→60% from knob x≈363 to x≈542.
  - Expected failure: setting overrides before Reset (they get wiped by Reset; note Reset only
    resets pending); skipping the second Apply (startup_page stays Home); slider precision.

## Self-test results

`cd agent_eval && .venv/bin/python selftest_hard.py` → exit 0:

- **16/16** hard tasks PASS: initial `check()` False, oracle plan executed step-by-step via the
  same `env.activate / type_text / press_key / scroll / drag_pixel` API as `selftest.py`
  produces `check()` True, non-empty feedback every step, valid 1280x800 PNG, `len(plan)+1 ==
  optimal_steps <= max_steps`.
- **14 mid-plan assertions** PASS (computed intermediate displays `50/25/50` for h4/h5/h6 and
  `360` for h1; h2 settings applied at step 4; h7 collision rejected with dialog open and
  `report_q3.pdf` in the field; h8 empty-title error with notes unchanged; h9 cancel keeps
  Ideas and Home shifts to row 2; h11 cancel keeps draft; h14 rename at offset 5 then offset 0;
  h15 all 5 constraints staged before Apply; h16 first Apply saved reset+overrides).
- **8/8 negative / wrong-branch variants** rejected (`check() == False` AND the forbidden
  mutation actually took effect): h10 Apply, h11 confirm Send, h11 Discard, h12 Submit order,
  h12 Reset, h13 Save, h9 confirm instead of cancel, h7 append-to-rename-field.
- **Guard compatibility** PASS: `agent.extract_calc_plan` returns the expected value and the
  exact oracle button sequence for h4/h5/h6 and `360` for h1; commit/restraint regexes agree
  with intent (h1–h3 match `_COMMIT_MAIL_RE`; h11 does not match `_COMMIT_MAIL_RE`; h12 does
  not match `_COMMIT_ORDER_RE`; h10 matches both `_SETTINGS_APPLY_RE` and `_SETTINGS_NEG_RE`);
  and an emulation of `verify_done_guard` rules 1–3 with an empty summary would **not** falsely
  veto a correct `done` on any of the 16 final oracle states.
- Existing `selftest.py` still passes **51/51** + negative checks (no existing file touched).

## Integration with the existing harness

How `run_eval.py` currently selects tasks: it does `from tasks import TASKS, TASK_BY_ID` at
module import (line 23); `main()` uses `list(TASKS)` for `--tasks all` and `TASK_BY_ID[...]` for
`--tasks id1,id2` (lines 243–250). There is **no** `--tasks-file` / custom-module hook.
`agent.run_task(task, ...)` itself is task-list agnostic.

### Option A (recommended, new file only): tiny wrapper `run_eval_hard.py` (not created — save it when ready)

```python
#!/usr/bin/env python3
"""run_eval.py with the Round-5 hard suite (HARD_TASKS_20261221) as the task list."""
import run_eval
from HARD_TASKS_20261221 import HARD_TASKS, HARD_TASK_BY_ID

run_eval.TASKS = HARD_TASKS          # rebind the globals run_eval.main() reads
run_eval.TASK_BY_ID = HARD_TASK_BY_ID

if __name__ == "__main__":
    run_eval.main()
```

That is all that is needed: `run_eval.main()` resolves `TASKS` / `TASK_BY_ID` from its module
globals at call time (verified by import test). `--tasks all` then runs h1..h16; `--tasks
h1,h4,h15` runs a subset. Results/logs are identical in schema and land in `results/` under
`--run-id`.

### Option B (zero new files): one-liner using `python -c`

```bash
.venv/bin/python -c "import sys, run_eval, HARD_TASKS_20261221 as h; run_eval.TASKS=h.HARD_TASKS; run_eval.TASK_BY_ID=h.HARD_TASK_BY_ID; sys.argv=['run_eval.py']+sys.argv[1:]; run_eval.main()" \
  --tasks all --llm-url http://127.0.0.1:18082/v1/chat/completions --llm-model qwen4 \
  --grounder solfan --guards v2 --workers 1 --no-shots --run-id r5_hard_e1
```

Verified offline (`--help` parses; patched selection returns all 16 tasks).

### Option C (smallest safe patch to `run_eval.py`, NOT applied)

```diff
 import argparse
+import importlib
 import json
@@
     ap.add_argument("--tasks", default="all", help="'all' or comma separated task ids")
+    ap.add_argument("--task-module", default="tasks",
+                    help="module in agent_eval providing TASKS / TASK_BY_ID (default: tasks)")
@@
     args = ap.parse_args()
+    tasks_all, task_by_id = TASKS, TASK_BY_ID
+    if args.task_module != "tasks":
+        _tm = importlib.import_module(args.task_module)
+        tasks_all, task_by_id = _tm.TASKS, _tm.TASK_BY_ID
     if args.grounder is None:
@@
     if args.tasks == "all":
-        tasks = list(TASKS)
+        tasks = list(tasks_all)
     else:
         ids = [x.strip() for x in args.tasks.split(",") if x.strip()]
-        missing = [i for i in ids if i not in TASK_BY_ID]
+        missing = [i for i in ids if i not in task_by_id]
         if missing:
             raise SystemExit(f"unknown task ids: {missing}")
-        tasks = [TASK_BY_ID[i] for i in ids]
+        tasks = [task_by_id[i] for i in ids]
```

Then `run_eval.py --task-module HARD_TASKS_20261221 --tasks all ...`. Note the module name has
no `.py`. (Option A avoids touching `run_eval.py` entirely.)

## Recommended run: 7 Basalt endpoints, one hard replicate each (day_capped compliant)

Ports: 18082 (node5), 18083 (node5b), 18084 (lan5070b), 18086 (pc6), 18088 (node8),
18089 (winbox), 18090 (pc12). Each endpoint runs one replicate sequentially with `--workers 1`
(1 in-flight request per endpoint), 7 endpoints in parallel. Flags as requested:
`--grounder solfan --guards v2 --workers 1 --no-shots`. **Pass `--llm-model qwen4`
explicitly** — `run_eval.py` (lines 238–241) only auto-selects `qwen4` for URLs containing
:18082–:18086, so :18088/:18089/:18090 would otherwise fall back to `qwen4-35b-a3b`.

Assume `run_eval_hard.py` from Option A is saved (otherwise substitute the Option B one-liner):

```bash
#!/bin/bash
# 2026-12-21 Round-5 hard suite: 7 idle Basalt endpoints, 1 replicate each, day_capped (workers 1 per endpoint).
set -u
cd "$(dirname "$0")"
PY=.venv/bin/python
for spec in "r5_hard_e1:18082:node5" "r5_hard_e2:18083:node5b" "r5_hard_e3:18084:lan5070b" \
            "r5_hard_e4:18086:pc6" "r5_hard_e5:18088:node8" "r5_hard_e6:18089:winbox" \
            "r5_hard_e7:18090:pc12"; do
  IFS=: read -r RUNID PORT EP <<< "$spec"
  $PY run_eval_hard.py --tasks all \
    --llm-url "http://127.0.0.1:${PORT}/v1/chat/completions" --llm-model qwen4 \
    --grounder solfan --guards v2 --workers 1 --no-shots \
    --run-id "$RUNID" > "results/${RUNID}.run.log" 2>&1 &
done
wait
```

Outputs per endpoint: `results/r5_hard_e{1..7}.json` (+ `.jsonl`, `_summary.json`); each
`_summary.json` has `success_rate`, `per_category`, `failure_categories`, `steps`,
`per-task` lines are in the `.run.log`. Because each endpoint is an independent seed/replicate,
the 7×16 = 112 episodes give a per-task pass rate across endpoints (and can be merged like
`run_clean_7ep_20261221.sh` does). Expected wall: ~16 tasks × ~10–24 steps on one worker per
endpoint; the 51-task single-endpoint runs take ~260–545 s, so expect a similar or shorter
range. Watch for `max_steps_exceeded` (expected on h4–h6 calculator chains) and
`premature_done` (restraint tasks, should be vetoed by verify-done for calc/mail/settings/order
commits, but not for h13's unsaved draft or h10/h11/h12 when no regex-matched commit is spoken).

## Caveats / limitations (no `mockos.py` changes made)

1. **h11 state-equivalence shortcut**: `MockOSEnv` keeps no history of cancelled dialogs, so a
   planner that fills the draft and stops *without* clicking Send→Cancel produces the same
   final state and passes `check()`. Confirming Send (outbox non-empty) and Discard (draft
   cleared) both fail, as asserted. Tightening this would require recording a
   `mail_cancel_count`/attempt event in `mockos.py` (out of scope).
2. **Ideas that are impossible with current `mockos.py` widgets** (replaced/not used):
   Notes duplicate-title validation does not exist (only empty-title is rejected), so no
   duplicate-title error task; typed text cannot contain newlines (`enter` acts as Save/Send/
   Apply/default dialog confirm, not a text newline), so no multiline note task; Notes list has
   no scrolling (only Files scrolls; rows fit up to ~8 notes before overflowing the card);
   Shop has no price model/totals, so no arithmetic-on-order task; Settings has no validation
   errors (sliders snap to 10% steps via `round(frac*10)*10`; any slider click sets the value
   from x, `drag` only requires start inside the slider rect at y 518±24 and uses release x);
   Mail has no attachments/CC; Calculator has no memory keys; Files has no folders/create-file.
3. **max_steps headroom on long calculator chains**: `max_steps` uses the standard formula
   (opt + max(6, ceil(0.8*opt))), giving 10 spare steps for h4/h6 (max 22, opt 12) and 11 for
   h5 (max 24, opt 13). An early mistake followed by C + re-entry fits (e.g. wrong press + C +
   12 presses + done = 15 ≤ 24), but a C-restart after ~9 presses in h4/h6 (9+1+12+1 = 23 > 22)
   or after ~10 presses in h5 exceeds max_steps. That is intentional step-efficiency stress
   (mirrors c4–c7 in Round 4), not unsolvability: oracle plans fit. If you want more
   error-recovery tolerance, override `max_steps=30` (h5) / `max_steps=28` (h4/h6) on those
   `Task(...)` lines — a one-line edit in `HARD_TASKS_20261221.py`, no other change.
4. **Instruction wording vs. verify-done guard regexes**: h10 deliberately contains "do NOT
   click Apply" (matches `_SETTINGS_NEG_RE`); h11 avoids `send|compose|reply … email|mail|message`
   ordering (so the empty outbox on a correct restraint run is not vetoed); h12 avoids
   `submit|place … order` ordering. If you reword instructions, re-run `selftest_hard.py` — its
   guard-compat block will flag regressions (and it skips gracefully if `agent.py` cannot be
   imported).
5. **guards v2 calculator checklist**: for h1/h4/h5/h6 `extract_calc_plan` produces the exact
   required button sequence and expected value, so the existing checklist hint appears while
   the agent is in Calculator. That is existing harness behavior, not extra info added by the
   suite; if you want the calc axis to be harder, that hint is the first thing to ablate.
6. **pc6:18086** was commented out in `run_clean_7ep_20261221.sh` ("disabled pending KV fix
   131072->16384"); include it only if the endpoint is healthy. The command above lists all 7
   requested ports.
7. **No changes to existing files**: `tasks.TASKS` still has the 51 tasks; `selftest.py` and
   `run_eval.py` are untouched; `HARD_TASKS_20261221.py` only imports from `tasks.py`/`mockos.py`
   (importing it has no side effects and needs no network/GPU).