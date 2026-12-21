# Stage 5 — Multi-step Agent Loop + End-to-End Eval (MockOS) — Pilot Report

*Date: 2026-12-20 (CST) · Dir: `scratch/agent_eval/` · Status: runnable harness · Round 1: 23/26 · Round 2 guards v2: 26/26 · Round 3 (grounder-retry, slider/drag, 51 tasks): 50/51*

## TL;DR

- Built **MockOS**: a deterministic synthetic desktop (1280×800 PNG rendered with PIL, 6 apps, widgets, dialogs, dropdown menus, scrollable list, validation errors) with **26 end-to-end tasks** whose success predicates check ground-truth environment state (not pixels).
- Built the **agent loop** (`agent.py`): text observation → planner LLM → JSON action → executor (LAN Solfan vision grounder for `click(target)` or direct pixel coords) → feedback/memory → guards (max_steps, parse retries, loop guards) → `done` → predicate check. Full per-step tracing, disk cache for grounder calls, replay-based failure attribution (`analyze.py`).
- **Round-1 pilot (Qwen4-35B-A3B, reasoning_effort=none + Solfan gated grounder, 26 tasks): 23/26 = 88.5% task success** (95% Wilson CI 70.8–95.8%), 225 steps vs 201 reference (+12%), 18/26 at or under reference steps. **All 3 failures were planner-side**: 1 premature `done` (`f4`), 2 max_steps loops (`c2` operand slip, `x2` Notes↔Mail working-memory ping-pong).
- **Round-2 (guards/memory v2 — §4): 26/26 = 100% task success** on the same 26 tasks, 213 steps vs 201 reference (21/26 at exact reference), 0 failures. `f4` 15→12 steps, `c2` 15→8, `x2` 20→11. New guards: task-item visibility checklist, state-cycle detection over visible+hidden widget state, loop blocklist for nav/dialog click cycles, confirmation/rename dialog verification hints, calculator key-sequence + expected-result checklist, and a cross-app facts memory. All hint/guard firings are counted per step; 9 confirm hints, 6 calc hints, 2 rename hints, 2 cycle hints, 1 cycle block (0 actions needed blocking in the final run; 4 blocks fired in an earlier isolated run).
- **Efficiency/latency ablations (§5, serial, 2-task subset `c1,x1` = 20 ref steps, `:8080` shared so wall time is queue-dominated)**: all configs 2/2 success, 20/20 steps except batched. History window 12 vs 6 vs 0 changes prompt tokens only slightly (1158 → 1148 → 1105/step, +11% completion with summary); `--compact-prompt` cuts prompt tokens 36% (738/step) at no accuracy cost; `--batch` alone was never adopted (0 calls) while `--batch --batch-hint` cut LLM turns 25% (20→15) but inflated actions to 43 (batched calculator presses lost track of the display); P-pipeline style **append-only transcript** raises KV reuse to 87.6% of prompt tokens (steps ≥ 2; 93.3% at step 13) vs flat 640 cached tokens/step (61.3%) in fresh single-layout, at 2.3× prompt volume and no measurable service-time gain here.
- **Vision planner** (`--observation vision`, Qwen4 screenshot→pixel): implemented + probed (5/9 single-step pointing hits vs Solfan's 18/18; 2.4–5.6 s/call when idle). A small live comparison run was not launched because `lsof` showed other clients on `:8080` at every check (§6, §7.6); command is ready.
- **Round 3 (§7)**: **grounder-retry guard** — after Solfan returns a point, the harness checks the widget actually hit against the planner's target (role + token match); on a clear mismatch it retries once in the other Solfan mode (`gated` ↔ `single`) and adopts the fallback. `sh3` **18 → 11 steps**; fixed 4 real misresolutions across the 51-task run (`sh3`, `n5`, `x3`, `x8`). MockOS gained a **Volume slider + `drag` action** (AX text exposes track geometry; click-to-set also works) and an upward-opening dropdown menu. Task set expanded **26 → 51** (25 harder tasks: validation-error recovery, confirm/cancel and discard branches, dropdown re-select, two orders, slider drag, multi-op calculator, cross-app read→act chains). Full 51-task run (Qwen4-none + Solfan gated + guards v2 + grounder-retry): **50/51 = 98.0%** — 43/43 on `:8080`, then 7/8 on the offered `:8081` backup endpoint after the host ran out of RAM mid-run (Splash 23 GB + llama-server@8081 8.5 GB → 17 GB compressor + 15 GB swap, TTFT 120–267 s). 473 steps vs 444 reference (39/51 at or under), 0 parse/LLM/grounder errors; sole failure `c6` = multi-step calculator slip (entered 25÷5 instead of 250÷5, then premature `done`).

---

## 1. Design

### 1.1 Loop

```
            ┌─────────────────────────────── repeat until done() or max_steps ──────────────────────────────┐
            │                                                                                                │
  env.view()│  planner (Qwen4, local 127.0.0.1:8080)                 action executor                        │
  ─────────►│  • obs = text control list  (--observation ax)   ───►  click(target)  → Solfan grounder (LAN) │
            │    or screenshot image      (--observation vision)      click(x,y)    → env.click_pixel      │
            │  • prompt = system + TASK + memory.render() + obs       double_click / type / key / scroll    │
            │  • reply = ONE JSON action → parse_action()             wait / done                            │
            │  • unparseable → up to 2 corrective retries      ◄───   feedback string (hit control + result) │
            │  • Memory: last 12 steps verbatim + compressed          env state updates, renders new PNG     │
            │    summary of older steps                               screenshot_png() (used by grounder /   │
            │  • guards: max_steps, same-action-no-change hint         vision planner)                        │
            └────────────────────────────────────────────────────────────────────────────────────────────────┘
                                             after loop: task.check(env) → (success, detail)
```

### 1.2 Action schema

| action | fields | semantics |
|---|---|---|
| `click` | `target` (semantic description) **or** `x`,`y` (pixels) | if `target`: screenshot → Solfan grounder → (x,y) → hit-test → widget action. If only coords: click directly. |
| `double_click` | `target` or `x`,`y` | on a text field = focus + select all (so next `type` replaces). |
| `type` | `text` | append to focused field (replaces selected text). |
| `key` | `keys`: `enter`, `escape`, `tab`, `backspace`, `ctrl+a` | enter = default primary button of the page/dialog; escape cancels dialog/dropdown; tab cycles fields. |
| `scroll` | `direction`: up/down, `amount` | scrolls the Files list by N rows. |
| `wait` | — | no-op step. |
| `done` | `summary` | ends episode; success is decided by the exact task predicate, **not** by the planner. |

Parsing (`llm.py: parse_action`) is deliberately tolerant: code fences, trailing prose, single-key dicts, aliases (`dclick`, `press_key`, `finish`, `scroll_down`), coordinate variants (`x`,`y`, `point:[x,y]`, single-element lists like Qwen4's `{"x":[102],"y":[170]}`, numeric strings).

### 1.3 System prompts

**AX mode (`SYSTEM_PROMPT`)** — planner cannot see pixels; it gets the visible control list (AX-like: role, label, value, focused/selected flags, dialog context, status/error banners) and must emit semantic targets:

```
You are Skydive, a careful GUI automation planner. You complete the user's task one action at a time in a desktop app.
You cannot see the screen directly. Each turn you receive the TASK, your PREVIOUS STEPS with their results, and the list of controls currently visible on screen.
Reply with EXACTLY ONE JSON object and nothing else (no markdown fences, no explanation).
Actions: click(target) / double_click(target) / click(x,y) / type(text) / key(keys) / scroll(direction, amount) / wait / done(summary)
Rules: exact task values; click field then type; double_click or ctrl+a to replace text; dialogs block background — click the right dialog button;
fix errors instead of repeating a failing action; obey "do NOT Apply/send" restrictions; verify on-screen state before done; only Files scrolls.
```

**Vision mode (`VISION_SYSTEM_PROMPT_TEMPLATE`)** — planner gets the screenshot (scalable via `--vision-scale`, coords mapped back to env pixels) and outputs pixel coordinates directly (`{"action":"click","x":<int>,"y":<int>}`); prompt states screenshot dimensions, top-left origin, "PIXELS not 0–1000 normalized", "aim at centre". `click(target)` is rejected in this mode when `--grounder none`.

**User message (AX mode)**: `TASK: … / PREVIOUS STEPS: … / CURRENT SCREEN: … / You are on step k of max. Reply with the single next JSON action only.` Vision mode sends the same text (without the control list) plus the PNG as an `image_url` data URI, text part first.

### 1.4 Memory, retry & error handling

- **Memory** (`agent.py: Memory`): full steps for the last 12 steps (`Step k: click(target='Save button') -> Clicked control button "Save". Saved …`), older steps compressed into a single rule-based summary line (`Summary of N earlier steps: …`).
- **Parse retry**: unparseable reply → up to 2 corrective re-prompts ("Your previous reply could not be used as an action (…). Reply with ONE valid JSON object only…"); if still bad the step is recorded as `parse_error` and the loop continues.
- **LLM client**: 3 attempts with backoff on HTTP/network errors/timeouts.
- **Grounder client**: 2 attempts, disk cache keyed by (url, mode, target, screenshot PNG hash) — 99/162 calls were cache hits; a grounder failure feeds back "grounder could not locate target '<t>'; describe one visible control more literally" without consuming an env action.
- **Action validation**: unknown action / missing fields → feedback error, no env mutation (`invalid_or_rejected`).
- **Anti-loop guard**: v1 = identical action signature + unchanged state (view+screenshot hash) repeated → injected `HINT:` line. (In the Round-1 pilot it never fired because the failing loops were *alternating* — see §3; v2 guards in §4 fix this: state-cycle detection over visible+hidden widget state, loop blocklist for nav/dialog click cycles, task-item checklist, confirm/rename/calculator verification hints, cross-app facts memory.)
- **max_steps guard**: per task = `optimal + max(6, ceil(0.8·optimal))` (9–24). Episode ends `max_steps_exceeded` if `done` never arrives.
- **Feedback** on every click names the control actually hit (`Clicked control button "Save". …`), so wrong clicks/grounder misresolutions are visible to the planner on the next step. This is what enabled recovery in `sh3`.
- **Observation/prompt options (Round 2)**: `--guards v1|v2`, `--history-window N` (recent steps verbatim; 0 = summary-only), `--summary-chars`, `--prompt-layout single|append` (append-only multi-turn transcript for KV prefix reuse), `--batch` (`batch(actions=[...])` up to 4 sub-actions per reply), `--compact-prompt`. Every LLM response records prompt/cached/completion tokens plus server `queue_to_start_ms`, `ttft_ms` and queue-corrected `service_ms`.

### 1.5 MockOS environment (`mockos.py`)

- Single source of truth: `layout()` derives visible `Widget`s (rect, label, AX text, action) from state; the same list drives PIL rendering, pixel→widget hit-testing and `view()`.
- 6 apps in a top nav bar: **Notes** (list/editor/New note/Save/Clear/Delete+confirm, title-required validation), **Settings** (3 toggles, 3-option radio group, dropdown menu, Apply vs Reset — pending vs saved state), **Shop** (3 text fields, 2 dropdowns, checkbox, Submit with validation for empty name/address and `^\d{5}$` ZIP, Reset), **Files** (12 files, 6-row viewport, scroll up/down, Rename dialog pre-filled + Clear, Delete confirm), **Calculator** (C, ÷ × − + =, 0-9, ., immediate-execution semantics, div-by-zero error), **Mail** (To/Subject/Message, validation incl. `@`, Send → confirm dialog → outbox, Discard).
- Modal **dialogs** dim+blur the background; **dropdown menus** dim the page and are modal; AX view lists only the active layer.
- Widget hitboxes are generous (text fields include their label area, toggles/radios/checkboxes span the row) to avoid unfair boundary noise.
- Deterministic: identical action sequence ⇒ identical state, screenshots and predicate outcome (`selftest.py` proves this with reference plans: **26/26 pass**, initial states fail, restraint negative checks pass).

### 1.6 Perception paths / ablation switches

| mode | flags | planner input | pointing | purpose |
|---|---|---|---|---|
| hybrid (pilot) | `--observation ax --grounder solfan` | text control list | LAN Solfan grounder | main pipeline: small vision grounder in the loop |
| oracle-ground | `--observation ax --grounder oracle` | same | text-match `OracleGrounder` over the widget list (no vision) | isolates planner from perception errors |
| pure vision | `--observation vision --grounder none [--vision-scale s]` | 1280×800 screenshot (+downscale) | planner's own pixel coords | monolithic Qwen4 vision agent |
| reasoning ablation | `--reasoning-effort none\|low\|high\|xhigh` | — | — | cost/accuracy of thinking |

`OracleGrounder` was sanity-checked on 54 realistic target phrasings across all apps: 54/54 resolved to the intended widget.

### 1.7 Eval set (`tasks.py`, 26 tasks)

Exact predicates over env state; reference plans give `optimal_steps`. Categories: notes 4, settings 4, shop 4, files 4, calculator 4, mail 4, cross_app 2. Difficulty ranges from 3-step dialog confirm to 13-step cross-app chains; includes restraint tasks (`s3` do-not-Apply, `m3` do-not-send), validation-recovery (`sh3` bad ZIP, `m4` bad email), scroll-to-find (`f1`,`f2`,`f4`), dropdown menus (`s1`,`sh1`,`sh4`), pre-filled rename dialog (`f2`,`f4`), cross-app state carry-over (`x1`: calculator → notes; `x2`: notes → mail).

| id | cat | task (abridged) | opt/max |
|---|---|---|---|
| n1 | notes | create note 'Groceries' body 'Milk, eggs, bread', save | 6/12 |
| n2 | notes | change body of 'Meeting' to 'Moved to 3pm' | 6/12 |
| n3 | notes | delete note 'Old drafts' (confirm dialog) | 3/9 |
| n4 | notes | rename title of 'Ideas' → 'Final report', keep body | 6/12 |
| s1 | settings | Dark mode on, Notifications on, Language Spanish, Apply | 6/12 |
| s2 | settings | Startup page Blank, Auto-update off, Apply | 4/10 |
| s3 | settings | Dark mode on + Language French, do NOT Apply | 4/10 |
| s4 | settings | Reset defaults then Apply (starts non-default) | 3/9 |
| sh1 | shop | full order: Jane Doe, 42 Elm Street, 94107, qty 2, Express, gift wrap | 13/24 |
| sh2 | shop | standard order: Sam Lee, 9 Oak Ave, 10001, 1 item | 8/15 |
| sh3 | shop | Maya Chen order, ZIP 9410 rejected → fix to 94107 | 12/22 |
| sh4 | shop | Reset dirty form; Overnight ×3 for Ana Kim, 7 Pine Rd, 60601 | 13/24 |
| f1 | files | delete 'draft_v2.txt' (scroll) | 4/10 |
| f2 | files | rename 'slides.pptx' → 'final_deck.pptx' (scroll + dialog) | 6/12 |
| f3 | files | delete 'archive.zip' | 3/9 |
| f4 | files | delete 'temp.log' AND rename 'todo.md' → 'tasks.md' | 8/15 |
| c1 | calculator | 23 × 47 = 1081 | 7/13 |
| c2 | calculator | 144 ÷ 12 = 12 | 8/15 |
| c3 | calculator | 87 + 256 − 19 = 324 | 11/20 |
| c4 | calculator | (12 + 8) × 7 = 140 | 8/15 |
| m1 | mail | send bob@example.com / Lunch / See you at noon | 9/17 |
| m2 | mail | send carol@example.com / Report / Attached is the report | 9/17 |
| m3 | mail | draft dan@example.com / Test / Ignore this, do NOT send | 7/13 |
| m4 | mail | send to 'sam' (rejected) → fix to sam@example.com and send | 13/24 |
| x1 | cross_app | calc 15 × 24 → Notes 'Total' body '360' saved | 13/24 |
| x2 | cross_app | read email from note 'Contact' → send Help / Please reset my password | 11/20 |

*(`opt` = reference actions + `done`.)*

---

## 2. Pilot result — Qwen4 (none) + Solfan grounder, AX observation

Run: `results/ax_q4none_solfan.json` · 26 tasks, 2 workers, 382.6 s wall · 2026-12-20 01:52–01:58 CST.
Config: planner `qwen4-35b-a3b` @ Splash `127.0.0.1:8080`, `reasoning_effort=none`, `temperature=0`, `max_tokens=1200`; grounder Solfan @ `<lan-ip>:8790`, mode `gated`, disk cache on.

### 2.1 Headline numbers

| metric | value |
|---|---|
| **task success** | **23 / 26 = 88.5%** (Wilson 95% CI 70.8–95.8%) |
| failure categories | `premature_done` 1 (`f4`), `max_steps_exceeded` 2 (`c2`, `x2`) |
| steps | 225 total vs 201 reference; mean 8.65/task (success: 7.61); 18/26 at or under reference |
| step delta vs reference | −1: 3 · 0: 18 · +1: 1 · +3: 1 · +7: 2 · +9: 1 |
| latency | mean 27.9 s/task · mean 3.22 s/step · LLM median 1.81 s, mean 2.69 s, max 30.5 s/call · grounder median 1.52 s (uncached, p90 2.28 s), 571 ms/call effective with 99/162 cache hits |
| tokens | prompt 228,347 · completion 5,035 (22.4/step) · reasoning 0 |
| clicks | 162 clicks · 162 hit a control (0 empty-area) · 158 the intended control (label attribution) · 4 grounder misresolutions (all in `sh3`, recovered) · |offset from widget centre| mean 18.6 px, median 3.6 px |
| robustness signals | parse retries 8 (all recovered; `f4` 2, `x2` 6) · parse errors 0 · LLM errors 0 · grounder failures 0 · no-op actions 0 · repeat hints 0 |

*Latency caveat*: `:8080` is shared with other workstreams. Server log shows concurrent requests from other clients during the run (own prefill 0.6–17 s, claim waits); LLM time is therefore a queueing-inflated number, not a clean benchmark. Grounder time (LAN, dedicated) and token counts are clean.

### 2.2 Per category

| category | n | success | rate | avg steps | avg latency |
|---|---|---|---|---|---|
| notes | 4 | 4 | 100% | 4.75 | 10.8 s |
| settings | 4 | 4 | 100% | 4.25 | 13.5 s |
| shop | 4 | 4 | 100% | 12.25 | 49.5 s |
| files | 4 | 3 | 75% | 7.00 | 37.2 s |
| calculator | 4 | 3 | 75% | 10.50 | 33.2 s |
| mail | 4 | 4 | 100% | 9.25 | 16.2 s |
| cross_app | 2 | 1 | 50% | 16.50 | 41.5 s |

### 2.3 Per task

| id | cat | steps / opt / max | latency (s) | outcome |
|---|---|---|---|---|
| n1 | notes | 6 / 6 / 12 | 13.5 | ✅ success |
| n2 | notes | 5 / 6 / 12 | 12.3 | ✅ success |
| n3 | notes | 3 / 3 / 9 | 4.2 | ✅ success |
| n4 | notes | 5 / 6 / 12 | 13.4 | ✅ success |
| s1 | settings | 6 / 6 / 12 | 15.3 | ✅ success |
| s2 | settings | 4 / 4 / 10 | 11.1 | ✅ success |
| s3 | settings | 4 / 4 / 10 | 10.2 | ✅ success |
| s4 | settings | 3 / 3 / 9 | 17.2 | ✅ success |
| sh1 | shop | 13 / 13 / 24 | 55.8 | ✅ success |
| sh2 | shop | 8 / 8 / 15 | 21.5 | ✅ success |
| sh3 | shop | 15 / 12 / 22 | 46.4 | ✅ success (4 wasted steps: grounder misresolution) |
| sh4 | shop | 13 / 13 / 24 | 74.3 | ✅ success |
| f1 | files | 4 / 4 / 10 | 38.3 | ✅ success |
| f2 | files | 6 / 6 / 12 | 16.4 | ✅ success |
| f3 | files | 3 / 3 / 9 | 10.8 | ✅ success |
| f4 | files | 15 / 8 / 15 | 83.3 | ❌ `premature_done` |
| c1 | calculator | 7 / 7 / 13 | 14.3 | ✅ success |
| c2 | calculator | 15 / 8 / 15 | 74.9 | ❌ `max_steps_exceeded` |
| c3 | calculator | 11 / 11 / 20 | 26.6 | ✅ success |
| c4 | calculator | 9 / 8 / 15 | 16.9 | ✅ success |
| m1 | mail | 9 / 9 / 17 | 14.5 | ✅ success |
| m2 | mail | 9 / 9 / 17 | 15.5 | ✅ success |
| m3 | mail | 7 / 7 / 13 | 11.8 | ✅ success |
| m4 | mail | 12 / 13 / 24 | 23.1 | ✅ success |
| x1 | cross_app | 13 / 13 / 24 | 28.2 | ✅ success |
| x2 | cross_app | 20 / 11 / 20 | 54.8 | ❌ `max_steps_exceeded` |

All restraint tasks (`s3`, `m3`) and both validation-recovery tasks (`sh3`, `m4`) succeeded. All 4 multi-step shop orders and 4/4 mail tasks succeeded; all scroll tasks succeeded.

### 2.4 Preliminary vision-planner probe (not a full run)

After the coordinator enabled vision on `:8080`, a single-step probe of 9 pointing requests on MockOS screens (1280×800, 2.4–5.6 s/call, ≈1,590 prompt tokens) gave **5/9 hits**: New note (130,171) ✓, Save (516,497) ✓, Mail tab (1044,35) ✓, plus 4 near-misses — Body field clicked at y=447 (field ends 436), "Delete next to 'Old drafts'" clicked the row (x=260 vs button 294–368), "×" button hit `9`, "=" clicked at y=636 (2 px below the button); one reply was unparseable. Pointing precision is clearly below Solfan (which was 18/18 in its own probe and effectively 158/162 in the live loop). Vision mode is implemented (`--observation vision [--vision-scale]`), including downscaled screenshots; a full vision run was attempted but the shared server degraded to 17–24 s TTFT under 2-way concurrency and then 19–60 s+ timeouts for all clients, so it was aborted (outputs deleted).

---

## 3. Failure analysis (all 3 are planner-side)

Attribution = deterministic replay of the trace (`analyze.py`), comparing each grounder-clicked widget against `OracleGrounder`'s match for the planner's target string. Replay reproduced all 26 predicate outcomes exactly (0 divergences). Step kinds across the run: `planner_choice_ok` 158, `type` 33, `scroll` 6, `grounding_wrong_element` 4, `done` 24 (the two `max_steps_exceeded` episodes never emitted `done`).

### F1 — `f4` files · `premature_done` (15/8 steps)

Task: delete `temp.log` AND rename `todo.md` → `tasks.md`.
Trace: planner clicked Delete on **`todo.md`** (wrong file, step 1) → Cancel (2) → Delete `todo.md` (3) → Cancel (4) → Delete `todo.md` (5) → Cancel (6) → scroll down (7) → Delete `todo.md` + **confirm** (8–9: deletes the wrong file for good) → scroll up/down (10–12) → Delete `temp.log` + confirm (13–14) → **`done("Deleted 'temp.log' and renamed 'todo.md' to 'tasks.md'.")`** (15) — no rename was ever performed and `todo.md` was destroyed.
Root causes: (a) planner confused which file to delete vs rename; (b) Delete/Cancel oscillation for 6 steps — the repeat-hint guard only counts *consecutive identical* actions, so alternating cycles slip through; (c) `done` was emitted without verifying its own history against the task checklist.

### F2 — `c2` calculator · `max_steps_exceeded` (15/8 steps; display `1` ≠ `12`)

Task: compute 144 ÷ 12.
Trace: pressed `1, 4, ÷, 1, 2, =` → display `1.166667` (it entered **14 ÷ 12**, not 144 ÷ 12). It then pressed `C` and repeated the identical 6-step sequence twice more; at step 15 the display was `1`.
Root causes: (a) operand slip (dropped a digit); (b) the planner could not diagnose the wrong result despite the feedback showing each digit press (`Pressed 4. Display: 14.` … `Pressed =. Display: 1.166667`); (c) the repeated identical sequence (steps 7–13) again did not trip the anti-loop guard until the 3rd identical consecutive state (the `C` reset changed state, resetting the counter).

### F3 — `x2` cross_app · `max_steps_exceeded` (20/11 steps; outbox empty)

Task: open note 'Contact', read its email address, send mail to it.
Trace: opened 'Contact' (step 1, screen showed `Body value="support@acme.io"`), switched to Mail (2), then **Notes↔Mail 18 times** (steps 3–20).
Root cause: **working-memory loss across app switches** — the email was visible only in the Notes screen view; the feedback line `Opened note "Contact" in the editor.` does not contain the body text, and the planner never wrote the address into its reasoning/history, so on the Mail screen it went back to "check" and forgot again. State-repeat detection would have broken this loop by step 4–5.

### F4 — `sh3` shop · recovered grounder misresolution (15/12 steps, success)

Planner target `text field "Address"` was sent to Solfan gated mode. Pass 1 predicted `[496, 368]` (norm) → pixel (635, 294) = **correct** Address field, but `lp1 = −0.4316 ≤ −0.35` triggered the zoom pass; zoom predicted `[499, 258]` → pixel (634, 197) = **Full name field**, and because `lp2 = −0.4184 > lp1` the winner-stays gate adopted it. Same screenshot+target was served from cache for steps 3–6 (planner retried click, click, click, double_click) until the tiny rendering change from focus/selection altered the zoom pass (`lp2 = −0.618`, not adopted) and pass 1 (`[496, 368]`) was returned → correct field at step 7.
Takeaway: the zoom gate is fragile on this flat synthetic UI where adjacent labeled fields are 90 px apart; the agent's hit-control feedback + retry saved the task. Candidate fixes: run Solfan in `single` mode on MockOS, or compare modes on a grounder-only probe set.

---

## 4. Round 2 — guards / memory v2 → 26/26

All Round-2 code defaults to `--guards v2`; `--guards v1` reproduces the Round-1 behaviour exactly. Run: `results/r2_ax_v2_solfan.json` (26 tasks, 2 workers, 497.8 s wall, 2026-12-20 03:04–03:12 CST; same task set, same `max_steps`, same planner/grounder as Round 1).

### 4.1 What was added (generic mechanisms, not task-specific)

| guard (v2) | trigger | mechanism | firings in final run |
|---|---|---|---|
| **Task-item checklist** | every step when the TASK has quoted literals (`'temp.log'`, `'sample@x'`) | `TASK ITEM CHECK`: lists each quoted item and whether it is *on this screen* (`on this screen` / `NOT on this screen`) | every step of 15 tasks |
| **State-cycle detection** | state signature returns to a state seen in the last 8 unique states | state sig = view + screenshot + hidden widget snapshot (`focus`, `notes_draft`, `calc acc/op/fresh`, statuses…). Emits a specific hint listing the cycle actions (`click Delete todo.md; click Cancel`…) + advice to scroll/switch apps if the TASK item is not on screen | 2 hints (`f4`) |
| **Loop blocklist** | a short (≤4-action) cycle that passed through a `nav.*` or `dialog.*` control and ended outside a dialog | those click/type signatures are blocked for the rest of the episode; a blocked action is rejected *before touching env* with an explanatory feedback line; calculator buttons are never blocked (digits legitimately repeat, and pending `÷/×` is hidden from the display) | 1 block set (`f4`), 0 blocked actions (hint sufficed); 4 blocks fired in earlier isolated run `r2b` |
| **Confirmation-dialog verify** | any `confirm` dialog opens | hint quotes the dialog message **and the full TASK text**: "if the name/file/recipient in this dialog is not EXACTLY what the TASK asks to delete/send, click Cancel" | 9 hints (n3, f1, f3, f4×2, m1, m2, m4, x2) |
| **Rename-dialog verify** | any `rename` dialog opens | warns the `New name` field is pre-filled with the old name → double_click / ctrl+a / Clear before typing, else text is appended | 2 hints (`f2`, `f4`) |
| **Calculator checklist** | TASK contains exactly one clean arithmetic expression (not multi-step phrasing like "first… then multiply") | parses the expression → required button sequence + expected result (left-to-right, matching MockOS immediate-execution semantics), shown while the Calculator app is open; after `=` the hint compares display vs expected and lists the keys actually pressed since the last `C` | 6 hints (c1, c2, c3, c4×2, x1) |
| **Cross-app facts memory** | every step | non-empty text-field values seen on earlier screens persist in a `VALUES SEEN ON EARLIER SCREENS` block (excluded when already visible or inside a dialog); only values actually displayed are recorded | present in `x2` after switching Notes→Mail |

Two bugs found & fixed while developing the guards (kept as a cautionary note):
1. **Visible-only state signature** created a false 3-step cycle in `c2`: display `1` after `1, 4, ÷, 1` (pending 14÷) is pixel-identical to display `1` after a fresh `1`. The blocklist then blocked digits `1`/`4`, breaking the task. Fixed by folding the hidden widget state (calculator `acc/op/fresh`, focus, drafts, statuses) into the signature.
2. **Blocklist scope**: after the fix, blocking is restricted to cycles that pass through nav/dialog controls; an earlier isolated `f4` run (`r2b`, before the checklist and rename hint, 2-step block) still failed at 15 steps because the block expired and the planner re-entered the Delete→Cancel loop.

### 4.2 Round 1 (v1) vs Round 2 (v2) — same 26 tasks

| metric | Round 1 (`ax_q4none_solfan`, v1) | Round 2 (`r2_ax_v2_solfan`, v2) |
|---|---|---|
| **task success** | 23/26 = 88.5% | **26/26 = 100%** |
| failure categories | premature_done 1, max_steps 2 | none |
| steps total / mean per task | 225 / 8.65 | **213 / 8.19** |
| tasks at exact reference steps | 18/26 | **21/26** |
| step deltas vs reference | −1:3 · 0:18 · +1:1 · +3:1 · +7:2 · +9:1 | −1:1 · 0:21 · +1:1 · +2:1 · +4:1 · +6:1 (n4 +2, f4 +4, sh3 +6, c4 +1, m4 −1) |
| clicks hit / miss | 162 / 0 (mean offset 18.6 px) | 141 / 0 (mean offset 22.3 px) |
| parse retries / unrecovered parse errors | 8 / 0 | 1 / 0 |
| guard hints fired (cycle / confirm / calc / rename) | 0 / 0 / 0 / 0 | 2 / 9 / 6 / 2 (+1 cycle block, 0 actions blocked) |
| prompt tokens total (per step) | 228,347 (1,015) | 236,705 (1,111) |
| cached prompt tokens (fraction) | not recorded | 147,456 (**62.3%**) |
| completion tokens total (per step) | 5,035 (22.4) | 3,613 (17.0) |
| LLM wall ms/call (shared server) | 2,697 (median 1,809) | 4,256 (service mean **1,105**, queue mean **3,160**; median service 864) |
| grounder ms/call (hits / calls) | 571 (99 / 162) | 140 (123 / 141) |
| wall time | 382.6 s @ 2 workers | 497.8 s @ 2 workers |

*The wall-time/LLM numbers reflect other clients' queueing on `:8080` (service mean 1.1 s vs queue mean 3.2 s); token counts, steps and hints are deterministic workload measures. Temperature-0 outputs still vary slightly run-to-run under shared-server batching (e.g. `f4` opened with Delete in one run and Rename first in another).*

### 4.3 Failure → fix mapping

- **`f4` (premature_done, 15/8 → 12/8 ✓).** Full-run trace: scroll down, scroll up → cycle hint; `Delete "todo.md"` → confirm hint; `Cancel` → cycle block set; **scroll down 6** (cycle hint + `TASK ITEM CHECK: "temp.log": NOT on this screen`) → rows 7–12; `Delete temp.log` → confirm → deleted; `Rename todo.md` (rename hint) → double_click New name → type `tasks.md` → Rename → `done`. (Isolated `r2c` run: 11 steps, same clean path.) In the earlier `r2_fix_3tasks` (v2.0 generic hints) and `r2b` (v2.1, 2-step block) runs the model still flailed (15 steps max_steps) — the checklist + rename hint + longer block were what closed it.
- **`c2` (max_steps, 15/8 → 8/8 ✓).** Calculator checklist supplied `1, 4, 4, ÷, 1, 2, =` (expected 12); the planner pressed it exactly, `=` displayed `12`, verify hint said "display MATCHES", `done`. (Intermediate v2.0 run: after generic '=' hint it cleared and re-entered `1,4,1` — wrong digit again; the explicit key-sequence checklist fixed it. Isolated `r2e`: 8/8 ✓.)
- **`x2` (max_steps, 20/11 → 11/11 ✓).** Open Contact note → switch to Mail: facts block showed `Notes · Body = "support@acme.io"`; planner typed it directly into To, then Subject `Help`, Message `Please reset my password`, Send → confirm → done. No Notes↔Mail ping-pong. (Isolated `r2d`: 11/11 ✓.)

### 4.4 Remaining inefficiencies in the 26/26 run

- **`sh3` 18/12 steps (+6, success)** — purely grounder-side: Solfan `gated` zoom misresolved `text field "Address"` to the Full name field at (634,197) on 5 consecutive steps (pass 1 was correct at [496,368]=(635,294); zoom pass `lp2=−0.4184 > lp1=−0.4316` pulled it up; the response was cache-served). At step 8 the planner switched to a **raw coordinate click** `{"action":"click","x":400,"y":292}` (its own coordinate fallback) and hit Address; later it double-clicked ZIP before `ctrl+a`. Suggested harness fix: if the same grounder target returns the identical cached (x,y) twice with no state change, drop the cache / retry with a rephrased instruction (e.g. append "input field") or fall back to Solfan `single` mode; optionally allow the planner to block a target signature.
- `n4` +2 (Clear/title dance), `f4` +4 (guard-driven scrolls), `c4` +1; `m4` −1 (no redundant focus click).

### 4.5 Focused retest runs (kept in `results/`)

| run id | guards / variant | tasks | result |
|---|---|---|---|
| `r2_fix_3tasks` | v2.0: generic cycle/confirm/calc hints + facts, no checklist/blocklist | f4 (c2,x2 aborted: server stall) | ❌ f4 15 steps max_steps (hints fired 4+4, model ignored) |
| `r2b_fix_3tasks` | v2.1: + checklist + 2-step blocklist | f4 (aborted) | ❌ f4 15 steps (4 actions blocked, then re-entered loop) |
| `r2c_fix_3tasks` | v2.2: episode-long blocklist + rename hint | f4 | ✅ 11 steps |
| `r2d_fix_c2x2` | v2.2 + hidden-state sig | c2, x2 | ❌ c2 (blocklist misfire — fixed), ✅ x2 11 steps |
| `r2e_fix_c2` | v2.3: + calculator checklist/expected (blocklist restricted) | c2 | ✅ 8 steps |
| `r2_ax_v2_solfan` | final v2.3, all 26 tasks | 26 | ✅ 26/26, 213 steps |

---

## 5. Round 2 — efficiency / latency ablations (serial, small subset)

**Setup.** Baseline `abl_win12`: 5 tasks `n1, f2, c1, m1, x1` (41 reference steps) — 5/5 success, 41/41 steps. The remaining configs ran on the trimmed subset **`c1, x1`** (20 reference steps; the two longest tasks: 7 and 13 steps) to fit the shared-server queue; every number below is restricted to the common tasks `c1, x1` (`ablation_compare.py results/abl_*.json`). All runs strictly serial (`--workers 1`, `--guards v2`, AX + Solfan, Solfan answers cache-hit, so grounder time ≈ 0). `:8080` stayed shared with `ax_loop`/`q4_worker` for the whole window: **queue mean 9.8–21 s/call vs service mean 0.7–2.5 s/call**, so wall time is not a clean latency benchmark — we compare queue-corrected `service_ms`, tokens, LLM turns and steps.

| run (`results/abl_*.json`) | config | succ | actions / opt | LLM turns | prompt tok/action | cached | uncached tok/action | completion tok/action | service ms/call | queue ms/call | wall s/task |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `abl_win12` | window 12, single (5-task baseline: 5/5, 41/41) | 2/2 | 20/20 | 20 | 1158 | 98.3% † | ~20 † | 15.7 | 1643 | 10736 | 124.0 |
| `abl_win6s` | `--history-window 6` | 2/2 | 20/20 | 20 | 1148 | 83.2% † | 193 | 16.1 | 701 | 12720 | 134.4 |
| `abl_win0s` | `--history-window 0 --summary-chars 900` (summary-only) | 2/2 | 20/20 | 20 | 1105 | 61.0% † | 431 | 17.6 | 1012 | 9750 | 107.8 |
| `abl_appends` | `--prompt-layout append` (P-pipeline style transcript) | 2/2 | 20/20 | 20 | 2693 | 86.7% | 357 | 15.8 | 1041 | 11867 | 129.3 |
| `abl_batchs` | `--batch` (documented in system prompt only) | 2/2 | 20/20 | 20 | 1198 | 53.3% | 559 | 16.1 | 1355 | 12928 | 143.0 |
| `abl_batchhs` | `--batch --batch-hint` (batch encouraged every turn) | 2/2 | **43**/20 | **15** | 513 /action (1470 /turn) | 47.2% | 777 /turn | 47 /turn | 2514 | 20965 | 179.7 |
| `abl_compacts` | `--compact-prompt` (short system prompt) | 2/2 | 20/20 | 20 | **738** | 28.8% | 525 | 16.3 | 1128 | 11053 | 124.7 |
| *fresh reference* `r2_ax_v2_solfan` (26 tasks, window 12, single) | — | 26/26 | 213/201 | 213 | 1111 | 62.3% | 419 | 17.0 | 1105 | 3160 | 35.9 |

† **Cache artifact**: `abl_win12` (and the early steps of `abl_win6s`/`abl_win0s`) ran the same tasks minutes after the full 26-task run, so Splash matched the *previous identical prompts* (cross-run warm cache: 98.3%). In a **fresh** single-layout run (`r2_ax_v2_solfan`) the cached count is a constant **640 tokens/step** (the fixed system prompt; 71.6% of step-1 prompts, 61.3% of steps ≥ 2) because the rebuilt prompt diverges right after the system prompt once the history grows — the single layout does **not** reuse its growing history prefix across steps. Fresh uncached work is ~419 tok/action.

### 5.1 Findings

**(a) History window 12 vs 6 vs summary-only.**
All three variants solved `c1` and `x1` at optimal steps (20/20; identical action sequences), so compressing older steps into a one-line summary caused **no accuracy loss**. On these short episodes (≤13 steps) the token differences are small: prompt/step 1158 → 1148 → 1105 (−4.6%), completion/step 15.7 → 17.6 (+11%, the summary line and slightly more deliberation). Cache behaviour: because the single layout only caches the fixed system prompt in fresh runs, window size does not affect KV reuse much; the 83%/61% figures above are cross-run warmth (steps 8–13 of `abl_win6s` drop to cached 640 like a fresh run). Summary-only is the most compact and stayed accurate here, but a 900-char summary cap on long tasks (15–30 steps) will lose detail — window 6 is a reasonable middle ground; keep window 12 for safety when prompt budget is not binding (the full run uses only ~1.1 K prompt tokens/step).

**(b) Batched actions / short output.**
- `--batch` alone (schema documented in the system prompt): **never adopted** (0 batch calls, 20/20 turns unchanged) — the model defaults to one action per reply.
- `--batch --batch-hint` (a per-turn "BATCH MODE" reminder): **adopted** — 12 batch calls / 40 sub-actions over the two tasks. LLM turns dropped 20 → **15 (−25%)**, but environment actions rose 20 → **43 (+115%)**: on the calculator the planner batched 4 key presses at a time (`1,5,×,2`, `2,4,=` …) and lost track of the intermediate display (pressed `C` and restarted repeatedly: c1 took 24 actions vs 7); completion tokens per turn tripled (47 vs 16) and service ms/call rose (2.5 s, noisy). Both tasks still ended successful. Takeaway: batching is only a win for "blind" micro-sequences (click field → type, open dropdown → click option) with the batch stopped after any state-changing click; free-form multi-step batching without intermediate feedback is counter-productive for a weak planner.
- `--compact-prompt` (short system prompt, also shorter replies): **prompt tokens/step 1158 → 738 (−36%)**, same 20/20 optimal steps, same completion (16.3/step). Cached fraction is lower (28.8%) only because the cacheable system prefix shrank, but total prefill tokens/step is the lowest of all configs in a fresh single-layout run. Cheapest efficiency win measured.

**(c) KV prefix reuse (P-pipeline style append-only transcript).**
Porting P's picker pattern — a persistent multi-turn transcript `[system, user(obs1), assistant(action1), user(feedback+screen2), …]` — to the multi-step agent loop **works**: cached tokens grow with every turn on `x1` (step 1: 640 → step 13: 4704 of 5042 = **93.3%**; steps ≥ 2 average **87.6%**, overall 86.7%), versus a flat 640 tokens/step in the fresh single layout (61.3% on the full run). Uncached prefill per step falls from ~419 (fresh single, 26-task run) to 358 on average (and ~338 at step 13 vs ~705). The catch: the append layout must re-send the whole transcript, so **prompt tokens/step are 2.3× higher** (2693 vs 1158), which offsets the cache gain in this small-prompt environment — service time showed no measurable improvement (1,041 ms vs 701–1,643 ms across configs, dominated by server noise). P's 96.3% is higher because their picker history grows to 17 K tokens with 7-token replies; our agent adds a 300–900-token screen view plus feedback every step, capping reuse around 88–93%. Append layout is the right choice if history gets long or prefill speed is the bottleneck, and needs a truncation/summary policy above a token threshold (not yet implemented).

---

## 6. Round 2 — vision-planner comparison status

- **Idle check performed**: `lsof -nP -i :8080 | grep ESTABLISHED` was run repeatedly between 03:00 and 03:35 CST; every check showed **1–2 established connections from another client** (e.g. PID 31864) with vision-sized requests (3–4 K prompt tokens, 400–500 MiB `vision_arena`) in the server log, alongside `q4_worker`'s queue. The "`:8080` idle" condition never held, so **no live vision-observation comparison run was launched** (per the instruction to run it only when idle).
- **Ready to run** (single command, 5–8 tasks):
  `run_eval.py --observation vision --grounder none --tasks n3,n1,s2,f1,c1,m1 --workers 1` (pure Qwen4 vision, pixel clicks) or `--grounder solfan` (screenshot for reading state, Solfan for pointing) — both with `--vision-scale 0.75` (960×600) if prefill is the bottleneck; results land in `results/<run-id>_summary.json` and `analyze.py compare` lines them up with the 26/26 AX+Solfan baseline.
- **Preliminary single-step probe** (§2.4, when the server was briefly idle): 5/9 pointing hits, near-misses by 2–35 px, 2.4–5.6 s/call at 1280×800 (~1,590 prompt tokens). Expect a vision-only run to score clearly below the hybrid pipeline; the interesting comparison is the **hybrid** (vision planner + Solfan pointing), which combines Qwen4's screenshot reading with Solfan's accurate localisation.

---

## 7. Round 3 — grounder-retry guard, Volume slider + drag, task expansion to 51

### 7.1 Grounder-retry guard (`sh3`: 18 → 11 steps)

Mechanism (in `agent.py`, active with `--guards v2`; disable with `--no-grounder-retry`):
after Solfan returns `(x, y)` for a target-based `click` / `double_click` / `drag` endpoint, the harness hit-tests the point and checks the widget actually hit against the planner's target via `target_matches_widget()`: role words in the target (`button`, `text field`, `option`, `toggle`, `checkbox`, `dropdown`, `slider`) must match the widget role, and at least half of the content tokens of the target must appear in the widget's label + AX text + id. If the point hits **no control** or a **clearly different control** (e.g. `Address` → `Full name`), the harness retries once with the **other Solfan mode** (`gated` ↔ `single`, separate cache key), adopts the fallback only if it hits a matching widget, and records `grounder_retry = {reason, primary, fallback, adopted}` in the trace. If both fail, the planner gets a normal grounder-failure feedback line.

- Calibration: replaying the Round-2 26-task trace through the matcher flags exactly the 5 `sh3` `Address`→`Full name` steps (and nothing else once the Settings layout change from §7.2 is accounted for).
- **Retest (`results/r3_sh3_retry.json`, 1 worker): `sh3` 18 → 11 steps (reference 12), success.** Step 3: primary `gated` returned (634,197) → hit `shop.field.name` ("Full name") → mismatch → fallback `single` returned (635,294) → hit `shop.field.address` → adopted; stats `grounder_suspect=1, grounder_retries=1, grounder_retry_fixed=1, grounder_retry_ms=905`. The planner then entered the address, hit the ZIP validation error, fixed it and submitted in 11 steps.
- In the 43-task full run the guard fired twice (`sh3` 14 steps, `n5`) and fixed both.

### 7.2 MockOS additions — Volume slider + `drag` action

- **Settings** now has a **Volume slider** (`0–100`, step 10, default 30; drawn as track + knob; AX text: `slider "Volume" value=30 (range 0-100, step 10; track x 184..780 at y 518)`). It participates in pending/saved settings, Apply, Reset and the state snapshot; `DEFAULT_SETTINGS["volume"] = 30`. The Language dropdown now opens **upward** when a downward menu would overflow the 800-px window (new layout pushes it near the bottom).
- **New `drag` action**: `{"action":"drag","from":{"x":..,"y":..},"to":{"x":..,"y":..}}` (also `from_x/from_y/to_x/to_y`, `x1/y1/x2/y2`, or `from_target`/`to_target` resolved through the grounder; drag endpoints go through the same grounder-retry guard). `env.drag_pixel` moves the slider to the value implied by the release x (clamped to the track, rounded to 10 %); dragging any non-slider control returns "no effect" and counts as a failed action. A plain click on the track also sets the value. Parser, signature/compact, replay attribution, selftest plan step `("drag", x1, y1, x2, y2)` and AX/vision/compact prompts were updated.
- 3 slider/drag tasks (all solved): `s5` drag 30→70 % + Notifications + Apply (**4/4 steps**), `s7` two Apply rounds incl. drag to 50 % (**9/9**), `s6` Apply twice with the upward Language menu (**8/8**).

### 7.3 Task expansion: 26 → 51 (25 new harder tasks; selftest 51/51)

All new tasks pass `selftest.py` (initial state fails, reference plan satisfies the predicate, `max_steps ≥ optimal`) plus new negative branch checks (`f5` array-confirm must fail; `sh5` Express+gift-wrap must fail).

| id | new task (abridged) | features exercised | opt | Qwen4-none steps |
|---|---|---|---|---|
| n5 | create 'Plan'/'Draft', save; edit body to 'Final', save | create-then-edit same note | 10 | 9 ✅ |
| n6 | delete notes 'Old drafts' and 'Ideas' | two deletes, list index shift | 5 | 5 ✅ |
| n7 | save empty note (Title required error) then create 'Shopping'/'Coffee, tea' | Notes validation error | 8 | 7 ✅ |
| n8 | edit 'Ideas' body to 'Ship Round 3', save; delete 'Home' | edit + delete | 8 | 7 ✅ |
| s5 | drag Volume to 70 %, Notifications on, Apply | slider drag | 4 | 4 ✅ |
| s6 | Startup 'Last session', Notifications on, Language German, Apply; Notifications off, Apply | upward dropdown, double Apply | 8 | 8 ✅ |
| s7 | Spanish + Blank, Apply; Volume 50 % + English, Apply | two rounds incl. drag | 9 | 9 ✅ |
| sh5 | Overnight + gift wrap, then uncheck gift wrap, switch to Express, submit | dropdown re-select, toggle off | 14 | 15 ✅ |
| sh6 | submit with Full name empty (error), then fill name and submit (qty 2) | Shop validation error | 11 | 12 ✅ |
| sh7 | Reset; Standard order ×1 for Emma Stone; then qty 2, Overnight, gift wrap, submit second order | two orders | 15 | 15 ✅ |
| f5 | Delete 'archive.zip' → Cancel; delete 'notes.txt' → confirm | confirm/cancel branch | 5 | 5 ✅ |
| f6 | scroll to 'temp.log', rename to 'archive.zip' (duplicate error), then 'old_temp.log' | rename validation error | 9 | 11 ✅ |
| f7 | rename 'budget.xlsx' → 'budget_final.xlsx'; scroll; delete 'summary.docx' | rename + scroll + delete | 8 | 8 ✅ |
| m5 | send with empty Subject (error), then Subject 'Update', send, confirm | Mail validation error | 10 | 10 ✅ |
| m6 | compose 'frank' draft, Discard; compose+send 'grace' | discard branch | 16 | 16 ✅ |
| m7 | send 'heidi'; Cancel in confirm dialog; Send again and confirm | confirm-cancel branch | 11 | 20 ✅ (blocklist misfire, fixed below) |
| c5 | 19 × 3, then subtract 7 (immediate-execution chain) | multi-op arithmetic | 8 | 9 ✅ |
| c6 | 250 ÷ 5, then +18, then ×2 | multi-op arithmetic | 12 | 13 ❌ `premature_done`† (display 46) |
| c7 | 7.5 × 4 | decimal input | 7 | 13 ✅† |
| x3 | read 'Home' address in Notes → Standard Shop order for Maya Chen | cross-app read→form | 10 | 10 ✅† (grounder-retry fixed 1) |
| x4 | read 'Contact' email → use as Full name in Shop order | cross-app read→form | 10 | 10 ✅† |
| x5 | Calculator 48 × 12 → Mail to bob@example.com, message = result (576) | Calculator→Mail | 16 | 16 ✅† |
| x6 | Files: scroll to 'slides.pptx' → new note 'Slides file' body = filename | Files→Notes | 8 | 9 ✅† |
| x7 | Settings Language German + Apply → note 'Language' body 'German' | Settings→Notes | 10 | 10 ✅† |
| x8 | read 'Home' body → Mail to carol@example.com, message = body | Notes→Mail | 11 | 11 ✅† (grounder-retry fixed 1) |

† `c6, c7, x3–x8` (8 tasks) ran on the **backup endpoint** `:8081` (llama.cpp RPC pool, same Qwen4-35B-A3B Q3_K_XL GGUF, text-only, no reasoning-effort control, ~10–25 s/call) because `:8080` degraded from 04:00 CST (see §7.4). They are labelled separately and are not strictly comparable to the `:8080` numbers (e.g. `c7` needed 13 steps on `:8081`); the **`c6` failure** is a planner error: it entered `25 ÷ 5` instead of `250 ÷ 5` (dropped a `0`), pressing `=` after each sub-result (5 → 23 → 46) and then emitted `done` claiming 136. `c6` uses multi-step phrasing ("then add … then multiply …"), which the calculator-checklist extractor deliberately skips (`_CALC_MULTISTEP_RE`), so it got only the generic `=` key-sequence hint — the same operand-slip failure family as Round-1 `c2` (§3).

### 7.4 Full-run results — 51-task set, Qwen4-none + Solfan gated + guards v2 (+ grounder-retry)

Runs: `results/r3_ax_v2_solfan_51.*` (43 tasks on `:8080`, workers 2, 03:43–04:03 CST) + `results/r3_ax_v2_51_part2_8081.*` / `part3_8081.*` (8 tasks on backup `:8081`, workers 1, 04:21–05:07 CST) + merged `results/r3_ax_v2_solfan_51_combined.*`.

**Why the split**: from ~04:00 CST the host exceeded 32 GB RAM — Splash 23 GB + another workstream's `llama-server` on `:8081` (8.5 GB) → ~17 GB compressor + 14–16 GB swap → `:8080` TTFT 120–267 s and decode ~0.1 tok/s (requests timed out at 300 s; a "Say OK" ping timed out at 30 s even at 04:56). The remaining 8 tasks were therefore completed on the offered backup Qwen4 endpoint `:8081` (`--llm-url http://127.0.0.1:8081/v1/chat/completions`), serially, with identical tasks/prompts/guards/grounder. Treat the backup rows as a separate, labelled slice.

| metric | `:8080` slice (43 tasks) | backup `:8081` slice (8 tasks) | **combined (51 tasks)** |
|---|---|---|---|
| **task success** | **43 / 43 = 100%** (26/26 original, 17/17 new) | **7 / 8 = 87.5%** (only `c6`) | **50 / 51 = 98.0%** (49/50 completed + 1 planner error) |
| steps vs reference | 381 / 360 (+5.8%) | 92 / 84 (+9.5%) | **473 / 444 (+6.5%)**; mean 9.27, median 9 |
| at or under reference | 34 / 43 | 5 / 8 | **39 / 51 (76%)** |
| step deltas vs reference | −1:6 · 0:28 · +1:4 · +2:3 · +8:1 (`m2`) · +9:1 (`m7`) | 0:5 · +1:2 (`c6`, `x6`) · +6:1 (`c7`) | −1:6 · 0:33 · +1:6 · +2:3 · +6:1 (`c7`) · +8:1 (`m2`) · +9:1 (`m7`) |
| clicks hit / miss | 251 / 0 (7 blocked actions excluded) | 66 / 0 | 317 / 0 (all clicks that executed hit a control) |
| tokens | prompt 457,339 (1,200/step) · cached 59.1% · completion 6,660 (17.5/step) | prompt 112,790 · cached ~66% · completion 1,528 | prompt 570,129 (1,205/step) · cached 345,555 (**60.6%**) · completion 8,188 (17.3/step) · reasoning 0 |
| LLM latency | service mean 1,080 ms (median 915) vs queue mean 3,809 ms | ~10–25 s/call wall (no queue metrics) | — (queue-dominated; not a speed benchmark) |
| grounder-retry | suspect 2 · retries 2 · **fixed 2** (`sh3`, `n5`) | suspect 2 · retries 2 · **fixed 2** (`x3`, `x8`) | suspect 4 · retries 4 · **fixed 4** |
| guard hints | confirm 18 · calc 8 · rename 5 · cycle 5 · cycle blocks 2 · blocked actions 7 (`m7`) | confirm 2 · calc 4 · cycle 3 · retry 2 | confirm 20 · calc 13 · rename 5 · cycle 8 · cycle blocks 2 · blocked 7 (all `m7`) |
| errors | parse 0 · LLM 0 · grounder failure 0 · miss clicks 0 | 0 · 0 · 0 · 0 | 0 · 0 · 0 · 0 |

Notes: (1) `grounder-retry` fixed **4 distinct real misresolutions** across the run — `sh3` & `n5` (target `Address`/text field wrongly hit `Full name`) and on the backup slice `x3` (same `Address`→`Full name`) and `x8` (target `Message` wrongly hit `Subject`); in every case the fallback Solfan `single` point hit the right widget. (2) `blocked_actions 7` are all the `m7` misfire described below (pre-fix). (3) The `:8081` backup slice had higher step counts on 3 tasks (`c7` 13/7, `c6` 13/12, `x6` 9/8) — partly backend differences (different chat template/runtime), partly planner slip; not directly comparable.

### 7.5 New findings from the expanded set → two guard refinements

1. **`m7` blocklist misfire (20 steps vs 11)**: TASK says "click Cancel (do not send yet). Then click Send again and confirm." After Cancel the screen returns to the pre-Send state → state-cycle detector armed the blocklist for `{click Send, click Cancel}`; the planner's next 7 `Send` attempts were blocked (steps 9–16) until it bypassed the blocklist with raw coordinate clicks (steps 13/17/18) and finished. **Fix applied**: if the TASK text itself mentions "cancel", a dialog-cancel cycle is task-directed and no longer arms the blocklist (the cycle hint is still emitted).
2. **`m2` repeated no-op click (17 steps vs 9)**: the planner clicked the already-focused Subject field 6 times (state unchanged → the cycle detector is silent; the v1 repeat hint had been disabled under v2). **Fix applied**: v2 now also emits the "same control again, nothing changed — type, Tab, or choose another control" hint after 2 identical no-op repeats.
3. **`c6` (calculator, multi-step phrasing) — the only failure in 51 tasks**: the planner entered `25 ÷ 5` instead of `250 ÷ 5`, pressed `=` after every sub-step (5 → 23 → 46) and then claimed success with `done` ("…78×2=136" in its summary while the display showed 46). The calculator checklist only extracts a *single clean expression* (it deliberately skips "first/then multiply/then subtract…" phrasing to avoid wrong sequences), so this task had only the generic `=` hint. **Next fix**: extend the calculator checklist to multi-result phrasings (e.g. parse `N op N` + `then (add|subtract|multiply|divide) N [to/from/by] …` into one button sequence + expected result), and make the `=` hint explicitly say "display does NOT match the TASK result — do not click done".
4. **Positive**: grounder-retry fixed 4 real misresolutions (`sh3`, `n5`, `x3`, `x8`); the confirm/calc/rename hint families fired 33 times across the new tasks; all restraint / validation / cancel-branch / discard / two-order / slider-drag / upward-menu tasks (`f5`, `f6`, `m5`, `m6`, `sh5`, `sh6`, `sh7`, `n7`, `s5`, `s6`, `s7`) passed.
5. **Guard-fix retests (`m7`, `m2`) on the backup `:8081`** after applying fixes 1–2: results in §7.7.

### 7.6 Vision comparison (Round 3)

`lsof -nP -i :8080 | grep ESTABLISHED` was checked repeatedly (03:38–05:07 CST): other clients (`q4_worker` PID 31864, plus a second client in bursts) held connections every time, and after 04:00 the server was degraded by memory pressure (ping timed out at 30 s even at 04:56). **No idle window occurred, so no live vision-observation run was launched**; the command in §6 remains ready (`--observation vision --grounder none|solfan --tasks <5–8 ids> --vision-scale 0.75`).

### 7.7 Guard-fix verification (`m7` blocklist cancel-skip, `m2` v2 repeat hint)

- A live retest on the `:8081` backup was attempted (04:57–05:10) but aborted: the backup planner copies AX lines verbatim into targets (`text field "Subject" value=""`), which made Solfan repeatedly hit the Wrong field (To/Subject) and slowed the run to ~20 s/call. The backup retest was therefore replaced by **deterministic offline replay** of the recorded `m7` and `m2` reply traces (`ReplayLLM` + `ReplayGrounder` feeding the recorded grounder coordinates, current `agent.py`):
  - **`m7`** (TASK mentions "click Cancel"): with the cancel-skip rule, steps 7–10 replay as `Send → Cancel → Send (executed, dialog opens) → Send (confirm) → Message sent`; `blocked_actions = 0` (pre-fix run: 7 blocked actions, 20 steps). The blocklist is no longer armed for task-directed cancels.
  - **`m2`**: the v2 repeat hint fires at step 6, right after the second identical no-op click on the already-focused Subject field (`repeat_hints = 1`), with the message "Your last actions selected the same control and nothing changed on screen. Do something different now (for example type into the focused field, press Tab…)".
- Both fixes are in `agent.py` and covered by the 51/51 selftest; a same-endpoint live retest of `m7`, `m2` (and the 8 backup tasks) on `:8080` is the first item of §9.

---

## 8. Interpretation & limitations

- **What is being measured**: multi-step task completion of a *planner + small vision grounder* pipeline on a deterministic synthetic desktop. Success is exact state verification, so numbers are trustworthy for this environment.
- **Not yet real Skydive**: the pilot planner receives a text control list (AX-like), not raw pixels, because local Qwen4 vision pointing is currently weaker than Solfan; in the real product the small vision model is the grounder and the planner may be stronger/vision-capable. The same loop supports both; the hybrid result is the relevant baseline.
- **Scale**: 51 tasks (3–16 steps, max 29), one simulated desktop, 6 apps. Long-horizon tasks (20+ steps), multi-window apps, and real-app flakiness are under-represented. Even so the expanded set exercised validation errors, cancel/discard/confirm branches, dropdown re-select, two-order forms, slider drag, scroll+rename, and 6 cross-app read→act chains.
- **Shared server noise**: LLM latency numbers include other workstreams' queueing on `:8080`; do not treat them as model speed. Vision mode could not be benchmarked end-to-end because `:8080` was never idle and then ran out of memory (§7.4).
- **Backend split in Round 3**: 43 tasks ran on `:8080` (Splash, vision-enabled server, text-only chat) and 8 on `:8081` (llama.cpp RPC pool, same GGUF). The backup slice's step counts (`c7` 13/7, `c6` 13/12, `x6` 9/8) are not strictly comparable; the one failure (`c6`) is a genuine planner arithmetic slip, but its rate could differ on `:8080`.
- **Grounder**: Solfan `gated` is primary, Solfan `single` is the guard's fallback. UI-Venus 8791 (23–50 s/call at 2560×1440) and the oracle grounder were not run on the full set. `target_matches_widget()` is a role+token heuristic: it caught all 4 observed Address/Message misresolutions without false positives in the 51-task run, but ambiguous targets (e.g. two controls sharing a label) could be mis-flagged.
- **Guard heuristics need task-level exceptions**: the blocklist misfired on `m7` ("click Cancel … then click Send again"), fixed by skipping dialog-cancel cycles when the TASK mentions "cancel"; the v2 repeat hint was added after `m2`. These show that generic loop guards must treat task-directed repeats as legitimate.

---

## 9. Next steps (ranked)

1. **Multi-step calculator checklist + verify-before-done (from `c6`)**: extend the calculator checklist to multi-result phrasings ("250 ÷ 5, then add 18 to that result, then multiply by 2" → button sequence + expected 136), and require the planner to quote the final display when replying `done` (or reject `done` on the Calculator while the last `=` display does not equal the planned result). This is the only remaining failure family in 51 tasks.
2. **Run the 8 backup tasks on `:8080`** in a quiet window to replace the `:8081` slice with same-endpoint numbers (especially `c6`, `c7`, `x6`), and re-run the full 51-task set once as a stability check (guard variances like `c7`/`m2`).
3. **Verify-before-done** generally: a checklist turn over TASK + final screen before `done` (all Round-1/2 failures were fixed by guards, but `premature_done` is still the dominant failure mode: Round-1 `f4`, Round-3 `c6`).
4. **Reasoning-effort ablation** (`none` vs `low`/`high`) and **oracle-grounder ablation** — implemented, not yet run on the full set.
5. **Vision planner / hybrid runs** when `:8080` is idle: `--observation vision --grounder none` (screenshot → pixel clicks) and `--observation vision --grounder solfan` (screenshot to read state, Solfan to point) on a 6–10 task subset, vs the 50/51 AX+Solfan baseline.
6. **Extend the ablation**: more tasks (≤10) and repeated runs to separate guard effects from run-to-run variance; history window 4; batch + compact combined; append layout + window trimming.
7. **Real desktop**: a **macOS executor adapter** (same Env interface: Quartz screenshot + CGEvent clicks + real AX tree as the observation) so the same loop drives real apps; extend to 100+ tasks with 20–30-step chains.

---

## 10. Files & usage

```
scratch/agent_eval/
  mockos.py        MockOS environment: state, widgets (incl. Volume slider), layout/view, PIL renderer, hit-test, actions incl. drag
  tasks.py         51 tasks (26 base + 25 Round-3 harder) with exact predicates, setups, reference plans, max_steps
  selftest.py      validates env + predicates + reference plans (51/51) + restraint/branch negatives
  llm.py           Qwen4Client (+metrics, --llm-url), SolfanGrounder (disk cache, single/gated), OracleGrounder,
                   parse/validate_action (+batch, +drag)
  agent.py         system prompts (AX + vision), Memory(window/summary/append), guards v1/v2, grounder-retry guard,
                   target_matches_widget, run_task loop, tracing, stats
  run_eval.py      CLI runner (--observation, --grounder, --reasoning-effort, --tasks, --workers, --guards, --history-window,
                   --summary-chars, --prompt-layout, --batch, --batch-hint, --compact-prompt, --vision-scale,
                   --no-grounder-retry, --llm-url/--llm-model)
  analyze.py       run: replay attribution & failure traces; compare: side-by-side summary table
  run_pilot.sh     selftest + 26-task v2 pilot command (add `--guards v1` for the Round-1 baseline)
  ablation_compare.py  table of ablation runs on their common task subset (queue vs service ms, tokens, cache%)
  run_ablations.sh / run_ablations2.sh   serial ablation chains (5-task / trimmed 2-task)
  results/
    ax_q4none_solfan.*        Round-1 pilot (v1 guards, 23/26)
    r2_ax_v2_solfan.*         Round-2 full rerun (v2 guards, 26/26)
    r2_fix_3tasks.*, r2b_*, r2c_*, r2d_*, r2e_*   focused retest runs (§4.5)
    abl_*.*                   efficiency/latency ablation runs (§5)
    r3_sh3_retry.*            grounder-retry guard retest (sh3 18 -> 11 steps)
    r3_ax_v2_solfan_51.*      51-task run, part 1: 43 tasks on :8080
    r3_ax_v2_51_part2_8081.*  51-task run, part 2: c6,c7,x3-x6 on :8081 backup
    r3_ax_v2_51_part3_8081.*  51-task run, part 3: x7,x8 on :8081 backup
    r3_ax_v2_solfan_51_combined.*  merged 51-task results + summary (§7.4)
    r3_retest_m7_m2_8081.*    guard-fix retests (m7, m2) on backup endpoint (§7.7)
    <run>_shots/              final screenshots (one per task)
  cache/grounder/  Solfan grounder response cache
  AGENT_EVAL_REPORT.md
```

```bash
cd ~/claude-code/scratch/agent_eval
.venv/bin/python selftest.py                                   # 51/51 env + predicate checks
.venv/bin/python run_eval.py --observation ax --reasoning-effort none --grounder solfan \
    --guards v2 --run-id ax_v2_solfan_51 --workers 2             # Round-3 full run (51 tasks)
.venv/bin/python run_eval.py --tasks c6,c7,x3,x4,x5,x6,x7,x8 --llm-url http://127.0.0.1:8081/v1/chat/completions \
    --grounder solfan --guards v2 --workers 1                    # backup endpoint when :8080 is busy
.venv/bin/python run_eval.py --tasks sh3 --guards v2 --verbose   # grounder-retry retest
.venv/bin/python run_eval.py --tasks f4,c2,x2 --guards v2 --verbose   # focused retest
.venv/bin/python run_eval.py --tasks n1,f2,c1,m1,x1 --guards v2 --history-window 6 --workers 1
.venv/bin/python run_eval.py --tasks c1,x1 --guards v2 --prompt-layout append --workers 1
.venv/bin/python run_eval.py --tasks c1,x1 --guards v2 --batch --workers 1
.venv/bin/python run_eval.py --observation vision --run-id vision_q4none --vision-scale 0.75
.venv/bin/python analyze.py run results/r2_ax_v2_solfan.json --failures-only
.venv/bin/python analyze.py compare results/ax_q4none_solfan_summary.json results/r2_ax_v2_solfan_summary.json
```

Notes: `.venv` holds `pillow` + `requests`; Qwen4 key is read from `~/tools/qwen4.env`; Solfan grounder at `<lan-ip>:8790` (must be up for `--grounder solfan`; cached calls still work). `:8080` is shared with `ax_loop` and `q4_worker` — run serial (`--workers 1`) for latency-sensitive comparisons and use the queue-corrected `service_ms` fields. Results JSONL contains a final `{"_summary": …}` line; `results/<run>.json` has full traces including `raw` replies, per-step `prompt/cached/completion` tokens, `queue_ms/service_ms`, grounder pass-1/zoom/lp details and clicked widget ids.