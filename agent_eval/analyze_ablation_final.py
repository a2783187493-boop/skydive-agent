#!/usr/bin/env python3
"""Aggregate R4 51-task agent-eval ablation replicates and write ROUND4_ABLATION_FINAL.md."""
import glob
import json
import math
import os
import statistics

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
GROUPS = [
    ("clean", "r4_clean", "default: ax-shortcut + llm-budget + verify-done + stream"),
    ("noax", "r4_noax", "--no-ax-shortcut"),
    ("nobudget", "r4_nobudget", "--no-llm-budget"),
    ("axoff_budoff", "r4_axoff_budoff", "--no-ax-shortcut --no-llm-budget"),
    ("vd_ON", "r4_vd8", "verify-done ON (default)"),
    ("vd_OFF", "r4_novd8", "--no-verify-done"),
]


def load_group(prefix):
    out = []
    for f in sorted(glob.glob(os.path.join(RES, prefix + "_s*_merged_summary.json"))):
        base = os.path.basename(f)[len(prefix) + 1: -len("_merged_summary.json")]
        try:
            seed = int(base[1:])
        except Exception:
            continue
        d = json.load(open(f))
        d["_seed"] = seed
        out.append(d)
    return sorted(out, key=lambda x: x["_seed"])


def sd(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def main():
    lines = []
    lines.append("# Round 4 — MockOS 51-task agent ablation (final aggregation)")
    lines.append("")
    lines.append("All runs: `run_eval.py --tasks <rebalanced 51> --grounder solfan --guards v2 --workers 8 --no-shots`, 6 Basalt endpoints (18082/18083/18084/18085/18086/18088), one batch = 51 tasks.")
    lines.append("Per-batch wall is the max across 6 shards (rebalanced LPT split from `run_clean_rebalanced51.sh`).")
    lines.append("")
    lines.append("## Summary table")
    lines.append("")
    lines.append("| config | flags | N reps | successes/total | rate | mean/batch | sd | wall mean (s) | steps mean | vetoes (OK) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    groups_data = {}
    for name, prefix, desc in GROUPS:
        ds = load_group(prefix)
        groups_data[name] = ds
        if not ds:
            lines.append(f"| {name} | {desc} | 0 | - | - | - | - | - | - | - |")
            continue
        rates = [d["n_success"] / d["n_tasks"] for d in ds]
        ok = sum(d["n_success"] for d in ds)
        tot = sum(d["n_tasks"] for d in ds)
        walls = [d["wall_s"] for d in ds if d.get("wall_s") is not None and not d.get("single_endpoint")]
        steps = [d["steps_total"] for d in ds]
        nveto = sum(len(d.get("vetoed") or []) for d in ds)
        nveto_ok = sum(1 for d in ds for v in (d.get("vetoed") or []) if v[2] == "OK")
        lines.append(f"| **{name}** | {desc} | {len(ds)} | {ok}/{tot} | {ok/tot:.4f} | {statistics.mean(rates):.4f} | {sd(rates):.4f} | {statistics.mean(walls):.1f} | {statistics.mean(steps):.0f} | {nveto} ({nveto_ok}) |")

    lines.append("")
    lines.append("## Per-replicate success rate")
    lines.append("")
    for name, prefix, desc in GROUPS:
        ds = groups_data[name]
        if not ds:
            continue
        s = "  ".join(f"s{d['_seed']}={d['n_success']}/{d['n_tasks']}" for d in ds)
        lines.append(f"- **{name}** (N={len(ds)}): {s}")

    lines.append("")
    lines.append("## Failure categories (summed over replicates)")
    lines.append("")
    lines.append("| config | failures | by category | by task |")
    lines.append("|---|---:|---|---|")
    for name, prefix, desc in GROUPS:
        ds = groups_data[name]
        if not ds:
            continue
        cat = {}
        task = {}
        nf = 0
        for d in ds:
            for fid, fcat, _ in (d.get("fails") or []):
                nf += 1
                cat[fcat] = cat.get(fcat, 0) + 1
                task[fid] = task.get(fid, 0) + 1
        task_s = ", ".join(f"{k}×{v}" for k, v in sorted(task.items(), key=lambda x: -x[1]))
        cat_s = ", ".join(f"{k}×{v}" for k, v in sorted(cat.items(), key=lambda x: -x[1]))
        lines.append(f"| {name} | {nf}/{sum(d['n_tasks'] for d in ds)} | {cat_s or '-'} | {task_s or '-'} |")

    lines.append("")
    lines.append("## Vetoes (verify-before-done)")
    lines.append("")
    for name, prefix, desc in GROUPS:
        ds = groups_data[name]
        if not ds:
            continue
        rows = []
        for d in ds:
            for v in (d.get("vetoed") or []):
                rows.append(f"s{d['_seed']}:{v[0]}×{v[1]}->{v[2]}")
        if rows:
            lines.append(f"- **{name}**: " + ", ".join(rows))

    # paired comparisons where both configs have the same seed set
    lines.append("")
    lines.append("## Paired per-seed differences (mean rate diff, successes diff)")
    lines.append("")
    pairs = [("clean", "noax"), ("clean", "nobudget"), ("clean", "axoff_budoff"), ("vd_ON", "vd_OFF")]
    for a, b in pairs:
        da = {d["_seed"]: d for d in groups_data.get(a, [])}
        db = {d["_seed"]: d for d in groups_data.get(b, [])}
        common = sorted(set(da) & set(db))
        if not common:
            lines.append(f"- **{a} vs {b}**: no common seeds yet")
            continue
        diffs = [da[s]["n_success"] - db[s]["n_success"] for s in common]
        rdiffs = [da[s]["n_success"] / da[s]["n_tasks"] - db[s]["n_success"] / db[s]["n_tasks"] for s in common]
        lines.append(f"- **{a} − {b}** (seeds {common}): successes diff mean {statistics.mean(diffs):+.2f} /51 (sd {sd(diffs):.2f}), rate diff {statistics.mean(rdiffs)*100:+.2f}pt; per-seed: " + ", ".join(f"+{x}" if x >= 0 else str(x) for x in diffs))

    # notes
    lines.append("")
    lines.append("## Notes")
    lines.append("- Replicate definitions: `r4_clean_s1..s12` (s1–s6 from clean/clean2/clean3, s7–s9 rebalanced repeat, s10–s12 extra), `r4_clean_s13..s15` (single-endpoint winbox/pc12; counted in N, excluded from wall mean), `r4_noax_s1..s9`, `r4_nobudget_s1..s9`, `r4_axoff_budoff_s1..s9`, `r4_vd8_s1..s9` (verify-done ON), `r4_novd8_s1..s9` (verify-done OFF).")
    lines.append("- Earlier non-rebalanced runs (`r4_vdone`, `r4_vdone2`, `r4_vdone3`, `r4_shard6`, `r4_rebal1`) are excluded from this table (different split / shard count).")
    lines.append("- Failures are dominated by `c4`/`c7` calculator `max_steps_exceeded`; `x4`/`x8` `premature_done` is the failure that verify-before-done veto rescues.")
    txt = "\n".join(lines) + "\n"
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ROUND4_ABLATION_FINAL.md")
    open(out, "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()