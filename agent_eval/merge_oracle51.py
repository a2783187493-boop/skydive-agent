#!/usr/bin/env python3
"""Merge the 5 partitioned r4_oracle51_e* summaries into one full-51 summary."""
import json, glob, os, sys

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
parts = []
for i in range(1, 6):
    p = os.path.join(RES, f"r4_oracle51_e{i}_summary.json")
    if not os.path.exists(p):
        print("MISSING", p)
        sys.exit(1)
    parts.append(json.load(open(p)))

keep = lambda x: x[0] if isinstance(x, list) and x else None

def avg(key):
    vals = [d["latency"].get(key) for d in parts if d["latency"].get(key) is not None]
    return round(sum(vals) / len(vals), 2) if vals else None

def wavg(sec, key):
    num = sum(d[sec].get(key, 0) * d["n_tasks"] for d in parts)
    return round(num / sum(d["n_tasks"] for d in parts), 2)

per_cat = {}
for d in parts:
    for cat, v in d["per_category"].items():
        c = per_cat.setdefault(cat, {"n": 0, "success": 0, "steps_sum": 0.0, "lat_sum": 0.0})
        c["n"] += v["n"]; c["success"] += v["success"]
        c["steps_sum"] += v["avg_steps"] * v["n"]; c["lat_sum"] += v["avg_latency_s"] * v["n"]
for cat, c in per_cat.items():
    per_cat[cat] = {"n": c["n"], "success": c["success"], "rate": round(c["success"] / c["n"], 4),
                    "avg_steps": round(c["steps_sum"] / c["n"], 2), "avg_latency_s": round(c["lat_sum"] / c["n"], 2)}

fail_cat = {}
for d in parts:
    for k, v in d.get("failure_categories", {}).items():
        fail_cat[k] = fail_cat.get(k, 0) + v

signals = {}
keys = set()
for d in parts:
    keys |= set(d.get("signals", {}))
for k in sorted(keys):
    vals = [d["signals"].get(k) for d in parts if k in d.get("signals", {})]
    signals[k] = sum(v for v in vals if isinstance(v, (int, float)))

n_tasks = sum(d["n_tasks"] for d in parts)
n_success = sum(d["n_success"] for d in parts)
steps_total = sum(d["steps"]["total"] for d in parts)
optimal_total = sum(d["steps"]["optimal_total"] for d in parts)
wall_s = sum(d.get("wall_s", 0) for d in parts)
tokens = {k: sum(d["tokens"].get(k, 0) for d in parts) for k in ("prompt", "cached", "completion", "reasoning")}
tokens["cache_fraction"] = round(tokens["cached"] / tokens["prompt"], 4) if tokens["prompt"] else 0.0
tokens["prompt_per_step"] = round(tokens["prompt"] / steps_total, 1) if steps_total else 0
tokens["completion_per_step"] = round(tokens["completion"] / steps_total, 1) if steps_total else 0

merged = {
    "config": {"run_id": "r4_oracle51_merged", "endpoints": ["18082", "18083", "18085", "18086", "18088"],
               "grounder": "oracle", "ax_shortcut": False, "llm_budget": True, "stream": True,
               "workers_per_endpoint": 2, "llm_model": "qwen4", "parts": [d["config"]["run_id"] for d in parts]},
    "n_tasks": n_tasks, "n_success": n_success, "success_rate": round(n_success / n_tasks, 4),
    "per_category": per_cat, "failure_categories": fail_cat,
    "steps": {"total": steps_total, "mean_all": round(steps_total / n_tasks, 2), "optimal_total": optimal_total},
    "latency": {
        "total_s": round(sum(d["latency"]["total_s"] for d in parts), 1),
        "sum_wall_s": round(wall_s, 1),
        "mean_task_s": round(sum(d["latency"]["mean_task_s"] * d["n_tasks"] for d in parts) / n_tasks, 2),
        "mean_step_s": round(sum(d["latency"]["total_s"] for d in parts) / steps_total, 2),
        "llm_ms_per_call": wavg("latency", "llm_ms_per_call"),
        "llm_prompt_ms_mean": wavg("latency", "llm_prompt_ms_mean"),
        "llm_predicted_ms_mean": wavg("latency", "llm_predicted_ms_mean"),
        "llm_gen_ms_mean": wavg("latency", "llm_gen_ms_mean"),
        "grounder_ms_per_call": wavg("latency", "grounder_ms_per_call"),
    },
    "click_accuracy": {
        "hits": sum(d["click_accuracy"]["hits"] for d in parts),
        "misses": sum(d["click_accuracy"]["misses"] for d in parts),
    },
    "tokens": tokens,
    "signals": signals,
}
merged["click_accuracy"]["hit_rate"] = round(merged["click_accuracy"]["hits"] / max(1, merged["click_accuracy"]["hits"] + merged["click_accuracy"]["misses"]), 4)

out = os.path.join(RES, "r4_oracle51_merged_summary.json")
json.dump(merged, open(out, "w"), ensure_ascii=False, indent=1)
print("MERGED", out, "n_tasks", n_tasks, "success", n_success, "steps", steps_total, "sum_wall_s", round(wall_s, 1))
for p in parts:
    print(" ", p["config"]["run_id"], "n=", p["n_tasks"], "ok=", p["n_success"], "wall_s=", p.get("wall_s"))