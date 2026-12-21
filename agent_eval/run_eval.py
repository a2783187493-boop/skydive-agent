#!/usr/bin/env python3
"""CLI runner for the MockOS end-to-end agent evaluation.

Examples:
    .venv/bin/python run_eval.py --reasoning-effort none --run-id q4_none_solfan --workers 2
    .venv/bin/python run_eval.py --reasoning-effort low  --run-id q4_low_solfan  --workers 2
    .venv/bin/python run_eval.py --grounder oracle --reasoning-effort none --run-id q4_none_oracle
    .venv/bin/python run_eval.py --tasks n1,f2,c1 --verbose
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from agent import RunConfig, run_task
from llm import OracleGrounder, Qwen4Client, SolfanGrounder
from tasks import TASKS, TASK_BY_ID

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")


def make_grounder(kind: str):
    if kind == "solfan":
        return SolfanGrounder()
    if kind == "oracle":
        return OracleGrounder()
    if kind in (None, "none"):
        return None
    raise SystemExit(f"unknown grounder {kind!r}")


def summarize(records: list, cfg_info: dict) -> dict:
    n = len(records)
    succ = [r for r in records if r["success"]]
    cats = {}
    for r in records:
        c = cats.setdefault(r["category"], {"n": 0, "success": 0, "steps": [], "latency": []})
        c["n"] += 1
        c["success"] += int(r["success"])
        c["steps"].append(r["steps_used"])
        c["latency"].append(r["latency_s"])
    per_cat = {}
    for k, v in cats.items():
        per_cat[k] = {"n": v["n"], "success": v["success"], "rate": round(v["success"] / v["n"], 4),
                      "avg_steps": round(sum(v["steps"]) / v["n"], 2),
                      "avg_latency_s": round(sum(v["latency"]) / v["n"], 2)}
    fail_cats = {}
    for r in records:
        if not r["success"]:
            fail_cats[r["failure_category"]] = fail_cats.get(r["failure_category"], 0) + 1

    def tot(key):
        return sum(r["stats"].get(key, 0) for r in records)

    def affected(key):
        return sum(1 for r in records if r["stats"].get(key, 0) > 0)

    llm_calls = tot("llm_calls")
    g_calls = tot("grounder_calls")
    total_steps = sum(r["steps_used"] for r in records)
    total_latency = sum(r["latency_s"] for r in records)
    step_success = [r["steps_used"] for r in succ]
    llm_turns_total = sum(r.get("llm_turns", len([t for t in r["steps"] if t.get("action") is not None])) for r in records)
    offs = []
    clicks_hit, clicks_miss = 0, 0
    services, queues = [], []
    for r in records:
        for tr in r["steps"]:
            if tr.get("service_ms") is not None:
                services.append(tr["service_ms"])
            if tr.get("queue_ms") is not None:
                queues.append(tr["queue_ms"])
            cands = []
            if tr.get("action") and tr["action"]["action"] == "batch":
                cands = tr.get("executed", [])
            elif tr.get("action"):
                cands = [tr]
            for c in cands:
                if c.get("action") and c["action"]["action"] in ("click", "double_click"):
                    if c is tr and tr.get("blocked"):
                        continue  # rejected by the loop guard, never executed
                    if c.get("clicked_widget"):
                        clicks_hit += 1
                        if c.get("offset_px") is not None:
                            offs.append(c["offset_px"])
                    else:
                        clicks_miss += 1
    click_acc = {"hits": clicks_hit, "misses": clicks_miss,
                 "hit_rate": round(clicks_hit / (clicks_hit + clicks_miss), 4) if (clicks_hit + clicks_miss) else None,
                 "mean_offset_px": round(sum(offs) / len(offs), 1) if offs else None,
                 "median_offset_px": round(statistics.median(offs), 1) if offs else None}
    return {
        "config": cfg_info,
        "n_tasks": n,
        "n_success": len(succ),
        "success_rate": round(len(succ) / n, 4) if n else 0.0,
        "per_category": per_cat,
        "failure_categories": fail_cats,
        "steps": {
            "total": total_steps,
            "llm_turns_total": llm_turns_total,
            "steps_per_turn": round(total_steps / llm_turns_total, 2) if llm_turns_total else None,
            "mean_all": round(total_steps / n, 2) if n else 0,
            "mean_success": round(sum(step_success) / len(step_success), 2) if step_success else None,
            "median_success": statistics.median(step_success) if step_success else None,
            "optimal_total": sum(r["optimal_steps"] for r in records),
        },
        "latency": {
            "total_s": round(total_latency, 1),
            "mean_task_s": round(total_latency / n, 2) if n else 0,
            "mean_step_s": round(total_latency / total_steps, 2) if total_steps else 0,
            "llm_ms_per_call": round(tot("llm_ms") / llm_calls, 1) if llm_calls else 0,
            "llm_ms_median": round(statistics.median(services), 0) if services else None,
            "llm_queue_ms_mean": round(sum(queues) / len(queues), 1) if queues else None,
            "llm_service_ms_mean": round(tot("llm_service_ms") / llm_calls, 1) if llm_calls else 0,
            "llm_service_ms_median": round(statistics.median(services), 1) if services else None,
            "llm_prompt_ms_mean": round(tot("llm_prompt_ms") / tot("llm_gen_calls"), 1) if tot("llm_gen_calls") else None,
            "llm_predicted_ms_mean": round(tot("llm_predicted_ms") / tot("llm_gen_calls"), 1) if tot("llm_gen_calls") else None,
            "llm_gen_ms_mean": round(tot("llm_gen_ms") / tot("llm_gen_calls"), 1) if tot("llm_gen_calls") else None,
            "grounder_ms_per_call": round(tot("grounder_ms") / g_calls, 1) if g_calls else 0,
            "ax_local_ms_mean": round(tot("ax_local_ms") / tot("ax_local_hits"), 2) if tot("ax_local_hits") else None,
        },
        "click_accuracy": click_acc,
        "tokens": {
            "prompt": tot("prompt_tokens"), "cached": tot("cached_tokens"),
            "cache_fraction": round(tot("cached_tokens") / tot("prompt_tokens"), 4) if tot("prompt_tokens") else None,
            "prompt_per_step": round(tot("prompt_tokens") / total_steps, 1) if total_steps else 0,
            "completion": tot("completion_tokens"),
            "reasoning": tot("reasoning_tokens"),
            "completion_per_step": round(tot("completion_tokens") / total_steps, 1) if total_steps else 0,
        },
        "signals": {
            "parse_errors": tot("parse_errors"), "parse_retries": tot("parse_retries"),
            "llm_errors": tot("llm_errors"), "grounder_failures": tot("grounder_failures"),
            "grounder_suspect": tot("grounder_suspect"), "grounder_retries": tot("grounder_retries"),
            "grounder_retry_fixed": tot("grounder_retry_fixed"),
            "miss_clicks": tot("miss_clicks"), "noop_actions": tot("noop_actions"),
            "wait_actions": tot("wait_actions"), "repeat_hints": tot("repeat_hints"),
            "cycle_hints": tot("cycle_hints"), "confirm_verify_hints": tot("confirm_verify_hints"),
            "calc_verify_hints": tot("calc_verify_hints"), "rename_verify_hints": tot("rename_verify_hints"),
            "blocked_actions": tot("blocked_actions"),
            "cycle_blocks": tot("cycle_blocks"),
            "batch_calls": tot("batch_calls"), "batch_subactions": tot("batch_subactions"),
            "grounder_cache_hits": tot("grounder_cache_hits"),
            "ax_local_hits": tot("ax_local_hits"),
            "ax_local_exact": tot("ax_local_exact"),
            "ax_local_substring": tot("ax_local_substring"),
            "ax_local_score": tot("ax_local_score"),
            "ax_local_abstain": tot("ax_local_abstain"),
            "ax_fallback_calls": tot("ax_fallback_calls"),
            "stream_early_stops": tot("stream_early_stops"),
            "llm_stream_missing_usage": tot("llm_stream_missing_usage"),
            "tasks_with_parse_error": affected("parse_errors"),
            "tasks_with_grounder_failure": affected("grounder_failures"),
            "tasks_with_miss_click": affected("miss_clicks"),
        },
    }


def print_summary(s: dict, records: list):
    print("\n=== SUMMARY ===")
    print(f"config: {s['config']}")
    print(f"success: {s['n_success']}/{s['n_tasks']} = {s['success_rate']*100:.1f}%")
    print(f"steps: total={s['steps']['total']} (optimal {s['steps']['optimal_total']}), llm_turns={s['steps'].get('llm_turns_total')}, "
          f"mean_all={s['steps']['mean_all']}, mean_success={s['steps']['mean_success']}")
    print(f"latency: mean_task={s['latency']['mean_task_s']}s, mean_step={s['latency']['mean_step_s']}s, "
          f"llm/call={s['latency']['llm_ms_per_call']}ms (service mean {s['latency'].get('llm_service_ms_mean')}ms, "
          f"queue mean {s['latency'].get('llm_queue_ms_mean')}ms, server gen mean {s['latency'].get('llm_gen_ms_mean')}ms), "
          f"grounder/call={s['latency']['grounder_ms_per_call']}ms")
    sg = s["signals"]
    print(f"ax-shortcut: local={sg.get('ax_local_hits')} (exact {sg.get('ax_local_exact')}/sub {sg.get('ax_local_substring')}/"
          f"score {sg.get('ax_local_score')}), abstain={sg.get('ax_local_abstain')}, grounder fallbacks={sg.get('ax_fallback_calls')}")
    print(f"click accuracy: {s.get('click_accuracy')}")
    print(f"tokens: {s['tokens']}")
    print(f"failures: {s['failure_categories']}")
    print(f"signals: {s['signals']}")
    print("per-category:", json.dumps(s["per_category"]))
    print("\nper-task:")
    for r in records:
        mark = "OK  " if r["success"] else "FAIL"
        print(f"  [{mark}] {r['task_id']:4s} {r['category']:10s} steps={r['steps_used']:2d}/{r['optimal_steps']:2d} "
              f"(max {r['max_steps']:2d}) {r['latency_s']:5.1f}s cat={r['failure_category']} "
              f"| {str(r['check_detail'])[:70]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--reasoning-effort", default="none", choices=["none", "low", "high", "xhigh"])
    ap.add_argument("--observation", default="ax", choices=["ax", "vision"],
                    help="ax = text control list + vision grounder; vision = screenshot -> pixel clicks")
    ap.add_argument("--grounder", default=None, choices=["solfan", "oracle", "none"],
                    help="default: solfan for ax, none for vision")
    ap.add_argument("--vision-scale", type=float, default=1.0,
                    help="screenshot scale for vision observation (0.75 -> 960x600)")
    ap.add_argument("--tasks", default="all", help="'all' or comma separated task ids")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="planner reply cap; default 160 with --llm-budget, 1200 with --no-llm-budget")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--guards", default="v2", choices=["v1", "v2"],
                    help="v2 = cycle detection + dialog/calc verify hints + cross-app facts memory")
    ap.add_argument("--verify-done", action=argparse.BooleanOptionalAction, default=True,
                    help="Round 4b: verify-before-done guard — reject premature done (calc/order/email/settings/dialog/summary checks; default on)")
    ap.add_argument("--history-window", type=int, default=12, help="recent steps shown verbatim")
    ap.add_argument("--summary-chars", type=int, default=700, help="cap of compressed older-step summary")
    ap.add_argument("--prompt-layout", default="single", choices=["single", "append"],
                    help="append = append-only multi-turn transcript for KV prefix reuse")
    ap.add_argument("--batch", action="store_true", help="allow batch(actions=[...]) in one reply")
    ap.add_argument("--batch-hint", action="store_true", help="also encourage batch replies in every user message")
    ap.add_argument("--llm-url", default=None, help="override planner endpoint (e.g. http://127.0.0.1:18084/v1/chat/completions for a Basalt tunnel)")
    ap.add_argument("--llm-model", default=None,
                    help="planner model name (default qwen4-35b-a3b for :8080 Splash, qwen4 for a Basalt tunnel 18082-18086)")
    ap.add_argument("--ax-shortcut", action=argparse.BooleanOptionalAction, default=True,
                    help="Round 4: resolve click(target)/drag targets from the AX text list first; call the grounder only on abstain (default on)")
    ap.add_argument("--llm-budget", action=argparse.BooleanOptionalAction, default=True,
                    help="Round 4: response_format strict json_schema + max_tokens 160 + x-session-id (default on)")
    ap.add_argument("--stream", action=argparse.BooleanOptionalAction, default=True,
                    help="Round 4: SSE streaming with early stop after a complete JSON action (default on)")
    ap.add_argument("--no-grounder-retry", action="store_true",
                    help="disable the v2 grounder-retry guard (suspect hit -> retry in Solfan single<->gated fallback)")
    ap.add_argument("--compact-prompt", action="store_true", help="short system prompt (short-output mode)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--no-shots", action="store_true")
    args = ap.parse_args()
    if args.grounder is None:
        args.grounder = "none" if args.observation == "vision" else "solfan"
    if args.max_tokens is None:
        args.max_tokens = 160 if args.llm_budget else 1200
    if args.llm_model is None:
        if args.llm_url and any(p in args.llm_url for p in (":18082", ":18083", ":18084", ":18085", ":18086")):
            args.llm_model = "qwen4"
        else:
            args.llm_model = "qwen4-35b-a3b"

    if args.tasks == "all":
        tasks = list(TASKS)
    else:
        ids = [x.strip() for x in args.tasks.split(",") if x.strip()]
        missing = [i for i in ids if i not in TASK_BY_ID]
        if missing:
            raise SystemExit(f"unknown task ids: {missing}")
        tasks = [TASK_BY_ID[i] for i in ids]

    run_id = args.run_id or f"q4_{args.reasoning_effort}_{args.grounder}_{time.strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(RESULTS_DIR, exist_ok=True)
    shots_dir = None if args.no_shots else os.path.join(RESULTS_DIR, f"{run_id}_shots")
    jsonl_path = os.path.join(RESULTS_DIR, f"{run_id}.jsonl")

    cfg_info = {
        "run_id": run_id, "planner": (f"qwen4-35b-a3b@{(args.llm_url or 'http://127.0.0.1:8080/v1/chat/completions').split('//')[1].split('/')[0]}"),
        "reasoning_effort": args.reasoning_effort, "observation": args.observation, "grounder": args.grounder,
        "vision_scale": (args.vision_scale if args.observation == "vision" else None),
        "temperature": args.temperature, "max_tokens": args.max_tokens, "workers": args.workers,
        "guards": args.guards, "history_window": args.history_window, "summary_chars": args.summary_chars,
        "prompt_layout": args.prompt_layout, "batch": args.batch, "batch_hint": args.batch_hint,
        "compact_prompt": args.compact_prompt, "grounder_retry": (not args.no_grounder_retry),
        "ax_shortcut": args.ax_shortcut, "llm_budget": args.llm_budget, "stream": args.stream,
        "llm_model": args.llm_model, "verify_done": args.verify_done,
    }
    cfg = RunConfig(planner="qwen4", reasoning_effort=args.reasoning_effort, observation=args.observation,
                    grounder=args.grounder, vision_scale=args.vision_scale,
                    max_tokens=args.max_tokens, temperature=args.temperature,
                    guards=args.guards, verify_done=args.verify_done,
                    history_window=args.history_window, summary_chars=args.summary_chars,
                    prompt_layout=args.prompt_layout, batch=args.batch, batch_hint=args.batch_hint,
                    compact_prompt=args.compact_prompt, grounder_retry=(not args.no_grounder_retry),
                    ax_shortcut=args.ax_shortcut, llm_budget=args.llm_budget, stream=args.stream, run_id=run_id)

    write_lock = threading.Lock()
    records_by_id = {}
    t0 = time.time()

    def run_one(task):
        llm = Qwen4Client(url=args.llm_url, model=args.llm_model) if args.llm_url else Qwen4Client()
        grounder = make_grounder(args.grounder)
        rec = run_task(task, llm, grounder, cfg, verbose=args.verbose, shots_dir=shots_dir)
        with write_lock:
            with open(jsonl_path, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            records_by_id[task.id] = rec
            mark = "OK" if rec["success"] else "FAIL"
            print(f"[{mark}] {task.id:4s} {rec['category']:10s} steps={rec['steps_used']:2d}/{task.optimal_steps:2d} "
                  f"{rec['latency_s']:5.1f}s {rec['failure_category']}" + (f" | {str(rec['check_detail'])[:80]}" if not rec["success"] else ""),
                  flush=True)
        return rec

    if args.workers <= 1:
        for t in tasks:
            run_one(t)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_one, t) for t in tasks]
            for f in as_completed(futs):
                f.result()

    records = [records_by_id[t.id] for t in tasks if t.id in records_by_id]
    # append summary to jsonl as last line with _summary marker
    summary = summarize(records, cfg_info)
    summary["wall_s"] = round(time.time() - t0, 1)
    with open(jsonl_path, "a") as f:
        f.write(json.dumps({"_summary": summary}, ensure_ascii=False) + "\n")
    with open(os.path.join(RESULTS_DIR, f"{run_id}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(os.path.join(RESULTS_DIR, f"{run_id}.json"), "w") as f:
        json.dump({"summary": summary, "results": records}, f, ensure_ascii=False)
    print_summary(summary, records)
    print(f"\nresults: {jsonl_path}  ({summary['wall_s']}s wall)")


if __name__ == "__main__":
    main()