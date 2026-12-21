#!/usr/bin/env python3
"""Post-hoc analysis of MockOS eval runs.

  analyze.py run  results/<run>.json [--failures-only]
      Detailed per-task view.  For every click step, deterministically replays the episode and
      compares the widget the vision grounder actually clicked against the widget the planner's
      target string *meant* (OracleGrounder match) -> attributes clicks to:
          planner_choice_ok        grounder clicked the control the planner asked for
          grounding_wrong_element  grounder clicked a different widget than intended
          grounder_miss            click landed on empty area / non-control
          grounder_fail            grounder returned no coordinates
  analyze.py compare results/<a>_summary.json results/<b>_summary.json ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from llm import OracleGrounder
from tasks import TASK_BY_ID


def attribute_episode(record):
    task = TASK_BY_ID[record["task_id"]]
    env = task.make_env()
    og = OracleGrounder()
    attrib = []
    for tr in record["steps"]:
        a = tr.get("action")
        if a is None:
            attrib.append({"step": tr.get("step"), "kind": "parse_error"})
            continue
        if a["action"] == "batch":
            subs = tr.get("executed", [])
            done_in_batch = False
            for sub in subs:
                sa = sub.get("action")
                if sa is None:
                    continue
                kind, done_in_batch = _apply_one(env, og, sa, sub, attrib, tr.get("step"))
                if done_in_batch:
                    break
            if done_in_batch:
                break
            continue
        kind, is_done = _apply_one(env, og, a, tr, attrib, tr.get("step"))
        if is_done:
            break
    ok, detail = task.check(env)
    return attrib, ok, detail


def _apply_one(env, og, a, rec, attrib, step):
    """Replay one (non-batch) action into env and record its attribution kind. Returns (kind, is_done)."""
    k = a["action"]
    if k == "done":
        return "done", True
    if k in ("click", "double_click"):
        if a.get("target"):
            orc = og.ground(env.screenshot_png(), a["target"], env)
            ow = env.hit_test(orc.x, orc.y) if orc.ok else None
            ow_id = ow.wid if ow else None
            g = rec.get("grounder") or {}
            if g and not g.get("ok"):
                kind = "grounder_fail"
            elif rec.get("clicked_widget") is None:
                kind = "grounder_miss"
            elif ow_id is None:
                kind = "unattributed"
            elif rec.get("clicked_widget") == ow_id:
                kind = "planner_choice_ok"
            else:
                kind = "grounding_wrong_element"
            attrib.append({
                "step": step, "kind": kind, "target": a["target"],
                "oracle_widget": ow_id, "clicked_widget": rec.get("clicked_widget"),
                "clicked_ax": rec.get("clicked_ax"), "feedback": (rec.get("feedback") or "")[:140],
            })
            if "x" in rec:
                env.click_pixel(rec["x"], rec["y"], double=(k == "double_click"))
            return kind, False
        else:
            if "x" in rec:
                env.click_pixel(rec["x"], rec["y"], double=(k == "double_click"))
            attrib.append({"step": step, "kind": "coord_click", "clicked_widget": rec.get("clicked_widget")})
            return "coord_click", False
    elif k == "type":
        env.type_text(a["text"])
        attrib.append({"step": step, "kind": "type"})
        return "type", False
    elif k == "key":
        env.press_key(a["keys"])
        attrib.append({"step": step, "kind": "key"})
        return "key", False
    elif k == "scroll":
        env.scroll(a["direction"], a["amount"])
        attrib.append({"step": step, "kind": "scroll"})
        return "scroll", False
    elif k == "drag":
        if "x1" in rec:
            env.drag_pixel(rec["x1"], rec["y1"], rec["x2"], rec["y2"])
        attrib.append({"step": step, "kind": "drag", "feedback": (rec.get("feedback") or "")[:140]})
        return "drag", False
    elif k == "wait":
        attrib.append({"step": step, "kind": "wait"})
        return "wait", False
    return "unknown", False


def cmd_run(path, failures_only=False):
    data = json.load(open(path))
    s = data["summary"]
    print(f"run: {s['config']['run_id']}  |  {s['config']['reasoning_effort']} / {s['config']['grounder']}")
    print(f"success {s['n_success']}/{s['n_tasks']} = {s['success_rate']*100:.1f}%  "
          f"steps={s['steps']['total']} (opt {s['steps']['optimal_total']})  "
          f"latency mean/task={s['latency']['mean_task_s']}s mean/step={s['latency']['mean_step_s']}s")
    for r in data["results"]:
        if failures_only and r["success"]:
            continue
        mark = "OK  " if r["success"] else "FAIL"
        print(f"\n[{mark}] {r['task_id']} ({r['category']}) steps={r['steps_used']}/{r['optimal_steps']} "
              f"max={r['max_steps']} lat={r['latency_s']}s -> {r['failure_category']}")
        print(f"  task: {r['instruction']}")
        print(f"  check: {r['check_detail'][:220]}")
        attrib, ok, detail = attribute_episode(r)
        if bool(ok) != bool(r["success"]):
            print(f"  !! replay diverged: replay_ok={ok} recorded_ok={r['success']} ({detail[:120]})")
        kinds = {}
        for a in attrib:
            kinds[a["kind"]] = kinds.get(a["kind"], 0) + 1
        print(f"  step kinds: {kinds}")
        for a in attrib:
            if a["kind"] in ("grounding_wrong_element", "grounder_miss", "grounder_fail", "parse_error", "unattributed", "drag"):
                print(f"    ! step {a['step']}: {a['kind']}: target={a.get('target')!r} "
                      f"oracle={a.get('oracle_widget')} clicked={a.get('clicked_widget')} "
                      f"({a.get('clicked_ax')})")
        if not r["success"]:
            print("  trace:")
            for tr in r["steps"]:
                if tr.get("action") is None:
                    print(f"    {tr.get('step')}: PARSE_ERROR raw={(tr.get('raw') or '')[:100]!r}")
                else:
                    a = tr["action"]
                    g = tr.get("grounder") or {}
                    gt = f" g=({g.get('x')},{g.get('y')}) clicked={tr.get('clicked_widget')}" if g else ""
                    print(f"    {tr['step']}: {json.dumps(a, ensure_ascii=False)[:150]}{gt} -> {(tr.get('feedback') or '')[:110]}")


def cmd_compare(paths):
    rows = []
    for p in paths:
        s = json.load(open(p))
        rows.append(s)
    names = [r["config"]["run_id"] for r in rows]
    w = max(len(n) for n in names) + 2

    def line(label, vals, fmt=str):
        print(f"{label:<34}" + "".join(f"{fmt(v):>{w}}" for v in vals))

    line("run", [r["config"]["run_id"] for r in rows])
    line("effort / obs / grounder", [f'{r["config"]["reasoning_effort"]}/{r["config"].get("observation","ax")}/{r["config"]["grounder"]}' for r in rows])
    line("success", [r["success_rate"] * 100 for r in rows], lambda v: f"{v:.1f}%")
    line("  n_success/n", [f'{r["n_success"]}/{r["n_tasks"]}' for r in rows])
    cats = sorted({k for r in rows for k in r["per_category"]})
    for c in cats:
        line(f"  cat {c}", [r["per_category"].get(c, {}).get("rate", 0) * 100 for r in rows], lambda v: f"{v:.1f}%")
    line("steps total (optimal)", [f'{r["steps"]["total"]} ({r["steps"]["optimal_total"]})' for r in rows])
    line("steps mean/all", [r["steps"]["mean_all"] for r in rows], lambda v: f"{v:.2f}")
    line("steps mean/success", [r["steps"]["mean_success"] for r in rows], lambda v: f"{v:.2f}")
    line("lat mean/task s", [r["latency"]["mean_task_s"] for r in rows], lambda v: f"{v:.1f}")
    line("lat mean/step s", [r["latency"]["mean_step_s"] for r in rows], lambda v: f"{v:.2f}")
    line("llm ms/call (wall)", [r["latency"]["llm_ms_per_call"] for r in rows], lambda v: f"{v:.0f}")
    line("llm service ms/call", [r["latency"].get("llm_service_ms_mean") for r in rows], lambda v: f"{v:.0f}" if v else "-")
    line("llm queue ms/call", [r["latency"].get("llm_queue_ms_mean") for r in rows], lambda v: f"{v:.0f}" if v else "-")
    line("grounder ms/call", [r["latency"]["grounder_ms_per_call"] for r in rows], lambda v: f"{v:.1f}")
    line("llm turns total", [r["steps"].get("llm_turns_total") for r in rows])
    line("prompt tokens/step", [r["tokens"].get("prompt_per_step") for r in rows])
    line("KV cache fraction", [(r["tokens"].get("cache_fraction") or 0) * 100 for r in rows], lambda v: f"{v:.1f}%")
    line("clicks hit/miss", [f'{r["click_accuracy"]["hits"]}/{r["click_accuracy"]["misses"]}' for r in rows])
    line("click hit rate", [r["click_accuracy"]["hit_rate"] * 100 for r in rows], lambda v: f"{v:.1f}%")
    line("mean click offset px", [r["click_accuracy"]["mean_offset_px"] for r in rows])
    line("prompt tokens total", [r["tokens"]["prompt"] for r in rows])
    line("completion tok total", [r["tokens"]["completion"] for r in rows])
    line("completion tok/step", [r["tokens"]["completion_per_step"] for r in rows])
    line("reasoning tok total", [r["tokens"]["reasoning"] for r in rows])
    line("fail categories", [json.dumps(r["failure_categories"]) for r in rows])
    line("parse errors", [r["signals"]["parse_errors"] for r in rows])
    line("parse retries", [r["signals"]["parse_retries"] for r in rows])
    line("grounder failures", [r["signals"]["grounder_failures"] for r in rows])
    line("grounder retries (fixed)", [f'{r["signals"].get("grounder_retries", 0)}({r["signals"].get("grounder_retry_fixed", 0)})' for r in rows])
    line("miss clicks", [r["signals"]["miss_clicks"] for r in rows])
    line("noop actions", [r["signals"]["noop_actions"] for r in rows])
    line("repeat hints", [r["signals"]["repeat_hints"] for r in rows])
    line("cycle / confirm / calc hints", [f'{r["signals"].get("cycle_hints", 0)}/{r["signals"].get("confirm_verify_hints", 0)}/{r["signals"].get("calc_verify_hints", 0)}' for r in rows])
    line("batch calls / subactions", [f'{r["signals"].get("batch_calls", 0)}/{r["signals"].get("batch_subactions", 0)}' for r in rows])
    line("grounder cache hits", [r["signals"]["grounder_cache_hits"] for r in rows])
    # per-task grid
    print("\nper-task steps (X = fail):")
    r0 = rows[0]
    for i, res in enumerate(r0.get("results", [])):
        cells = []
        for r in rows:
            if i < len(r["results"]):
                x = r["results"][i]
                cells.append(f'{x["steps_used"]}{"X" if not x["success"] else ""}')
            else:
                cells.append("-")
        line(f"  {res['task_id']:4s} {res['category']}", cells)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "compare"])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--failures-only", action="store_true")
    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args.paths[0], args.failures_only)
    else:
        cmd_compare(args.paths)


if __name__ == "__main__":
    main()