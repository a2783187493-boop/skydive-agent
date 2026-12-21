#!/usr/bin/env python3
"""Summarise Round-2 efficiency/latency ablation runs on a common task subset.

Usage:  ablation_compare.py results/abl_win12.json results/abl_win6s.json ...
Prints one row per run, restricted to the intersection of tasks present in all runs (default c1, x1),
plus the full-run token/step details.  Latency is split into queue vs service (shared :8080).
"""
from __future__ import annotations

import json
import statistics
import sys


def load(path):
    d = json.load(open(path))
    return d["summary"], {r["task_id"]: r for r in d["results"]}


def main(paths):
    runs = [(p, *load(p)) for p in paths]
    common = None
    for _, s, res in runs:
        ids = set(res)
        common = ids if common is None else (common & ids)
    common = sorted(common or [])
    print("common tasks:", common)
    cols = ["run", "guards/win/layout/flags", "succ", "steps/opt", "llm_turns", "prompt/step", "cached%",
            "compl/step", "service_ms", "queue_ms", "wall_s/task", "batch(sub)", "extra"]
    widths = [26, 34, 7, 10, 10, 11, 8, 10, 10, 10, 11, 11, 28]
    print("".join(c.ljust(w) for c, w in zip(cols, widths)))
    for path, s, res in runs:
        rs = [res[t] for t in common]
        cfg = s["config"]
        succ = sum(r["success"] for r in rs)
        steps = sum(r["steps_used"] for r in rs)
        opt = sum(r["optimal_steps"] for r in rs)
        turns = sum(r.get("llm_turns", 0) for r in rs)
        ptok = sum(r["stats"].get("prompt_tokens", 0) for r in rs)
        ctok = sum(r["stats"].get("cached_tokens", 0) for r in rs)
        otok = sum(r["stats"].get("completion_tokens", 0) for r in rs)
        llm_calls = sum(r["stats"].get("llm_calls", 0) for r in rs)
        svc = sum(r["stats"].get("llm_service_ms", 0) for r in rs)
        q = sum(r["stats"].get("llm_queue_ms", 0) for r in rs)
        wall = sum(r["latency_s"] for r in rs)
        b = sum(r["stats"].get("batch_calls", 0) for r in rs)
        bs = sum(r["stats"].get("batch_subactions", 0) for r in rs)
        flags = f'{cfg.get("guards","?")}/w{cfg.get("history_window","?")}/{cfg.get("prompt_layout","?")}'
        if cfg.get("batch"):
            flags += "/batch"
        if cfg.get("compact_prompt"):
            flags += "/compact"
        extra = []
        for k in ("cycle_hints", "blocked_actions", "parse_retries"):
            v = sum(r["stats"].get(k, 0) for r in rs)
            if v:
                extra.append(f"{k}={v}")
        row = [
            cfg["run_id"], flags, f"{succ}/{len(rs)}", f"{steps}/{opt}", str(turns),
            f"{ptok / max(1, steps):.0f}", f"{100 * ctok / max(1, ptok):.1f}%", f"{otok / max(1, steps):.1f}",
            f"{svc / max(1, llm_calls):.0f}", f"{q / max(1, llm_calls):.0f}", f"{wall / max(1, len(rs)):.1f}",
            f"{b}({bs})", " ".join(extra),
        ]
        print("".join(str(c).ljust(w) for c, w in zip(row, widths)))
    # per-task steps matrix
    print("\nper-task steps (X = fail):")
    for t in common:
        line = f"  {t}: " + "  ".join(f'{r[2][t]["steps_used"]}{"" if r[2][t]["success"] else "X"}' for r in runs)
        print(line)


if __name__ == "__main__":
    main(sys.argv[1:])