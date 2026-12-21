# Round 4 — MockOS 51-task agent ablation (final aggregation)

All runs: `run_eval.py --tasks <rebalanced 51> --grounder solfan --guards v2 --workers 8 --no-shots`, 6 Basalt endpoints (18082/18083/18084/18085/18086/18088), one batch = 51 tasks.
Per-batch wall is the max across 6 shards (rebalanced LPT split from `run_clean_rebalanced51.sh`).

## Summary table

| config | flags | N reps | successes/total | rate | mean/batch | sd | wall mean (s) | steps mean | vetoes (OK) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **clean** | default: ax-shortcut + llm-budget + verify-done + stream | 15 | 752/765 | 0.9830 | 0.9830 | 0.0194 | 91.4 | 455 | 18 (18) |
| **noax** | --no-ax-shortcut | 9 | 454/459 | 0.9891 | 0.9891 | 0.0103 | 90.5 | 452 | 8 (8) |
| **nobudget** | --no-llm-budget | 9 | 455/459 | 0.9913 | 0.9913 | 0.0142 | 104.7 | 458 | 7 (7) |
| **axoff_budoff** | --no-ax-shortcut --no-llm-budget | 9 | 454/459 | 0.9891 | 0.9891 | 0.0142 | 101.2 | 456 | 2 (2) |
| **vd_ON** | verify-done ON (default) | 9 | 450/459 | 0.9804 | 0.9804 | 0.0139 | 92.0 | 457 | 7 (7) |
| **vd_OFF** | --no-verify-done | 9 | 437/459 | 0.9521 | 0.9521 | 0.0199 | 90.8 | 450 | 0 (0) |

## Per-replicate success rate

- **clean** (N=15): s1=49/51  s2=51/51  s3=51/51  s4=48/51  s5=50/51  s6=51/51  s7=50/51  s8=51/51  s9=51/51  s10=50/51  s11=49/51  s12=50/51  s13=51/51  s14=51/51  s15=49/51
- **noax** (N=9): s1=50/51  s2=50/51  s3=50/51  s4=51/51  s5=51/51  s6=50/51  s7=50/51  s8=51/51  s9=51/51
- **nobudget** (N=9): s1=50/51  s2=49/51  s3=51/51  s4=51/51  s5=51/51  s6=51/51  s7=51/51  s8=50/51  s9=51/51
- **axoff_budoff** (N=9): s1=50/51  s2=51/51  s3=50/51  s4=51/51  s5=49/51  s6=51/51  s7=50/51  s8=51/51  s9=51/51
- **vd_ON** (N=9): s1=51/51  s2=50/51  s3=51/51  s4=50/51  s5=50/51  s6=49/51  s7=49/51  s8=50/51  s9=50/51
- **vd_OFF** (N=9): s1=50/51  s2=48/51  s3=48/51  s4=47/51  s5=49/51  s6=50/51  s7=48/51  s8=48/51  s9=49/51

## Failure categories (summed over replicates)

| config | failures | by category | by task |
|---|---:|---|---|
| clean | 13/765 | max_steps_exceeded×13 | c7×5, c4×4, c6×2, f6×1, c5×1 |
| noax | 5/459 | max_steps_exceeded×5 | c4×3, c7×2 |
| nobudget | 4/459 | max_steps_exceeded×4 | c4×2, c7×1, c6×1 |
| axoff_budoff | 5/459 | max_steps_exceeded×5 | c7×3, c5×2 |
| vd_ON | 9/459 | max_steps_exceeded×9 | c4×4, c7×4, c5×1 |
| vd_OFF | 22/459 | max_steps_exceeded×13, premature_done×9 | c7×7, x8×5, c4×4, x4×3, c5×1, c6×1, x2×1 |

## Vetoes (verify-before-done)

- **clean**: s2:x8×1->OK, s2:x4×1->OK, s3:x8×1->OK, s4:x4×1->OK, s5:x4×1->OK, s7:x8×1->OK, s8:x8×1->OK, s8:x4×1->OK, s9:x8×1->OK, s10:x8×1->OK, s10:x4×1->OK, s12:x8×1->OK, s12:x4×1->OK, s14:sh4×1->OK, s14:x4×1->OK, s15:sh5×1->OK, s15:x4×1->OK, s15:x8×1->OK
- **noax**: s2:x8×1->OK, s3:x8×1->OK, s3:x4×1->OK, s4:x8×1->OK, s5:x2×1->OK, s5:x4×1->OK, s5:x3×1->OK, s8:x4×1->OK
- **nobudget**: s1:x8×1->OK, s2:x8×1->OK, s4:x8×1->OK, s5:x8×1->OK, s5:x4×1->OK, s7:x8×1->OK, s9:x8×1->OK
- **axoff_budoff**: s4:x4×1->OK, s5:x8×1->OK
- **vd_ON**: s1:x8×1->OK, s2:x8×1->OK, s3:x8×1->OK, s6:x8×1->OK, s6:x4×1->OK, s8:x8×1->OK, s8:x4×1->OK

## Paired per-seed differences (mean rate diff, successes diff)

- **clean − noax** (seeds [1, 2, 3, 4, 5, 6, 7, 8, 9]): successes diff mean -0.22 /51 (sd 1.30), rate diff -0.44pt; per-seed: -1, +1, +1, -3, -1, +1, +0, +0, +0
- **clean − nobudget** (seeds [1, 2, 3, 4, 5, 6, 7, 8, 9]): successes diff mean -0.33 /51 (sd 1.41), rate diff -0.65pt; per-seed: -1, +2, +0, -3, -1, +0, -1, +1, +0
- **clean − axoff_budoff** (seeds [1, 2, 3, 4, 5, 6, 7, 8, 9]): successes diff mean -0.22 /51 (sd 1.20), rate diff -0.44pt; per-seed: -1, +0, +1, -3, +1, +0, +0, +0, +0
- **vd_ON − vd_OFF** (seeds [1, 2, 3, 4, 5, 6, 7, 8, 9]): successes diff mean +1.44 /51 (sd 1.24), rate diff +2.83pt; per-seed: +1, +2, +3, +3, +1, -1, +1, +2, +1

## Notes
- Replicate definitions: `r4_clean_s1..s12` (s1–s6 from clean/clean2/clean3, s7–s9 rebalanced repeat, s10–s12 extra), `r4_clean_s13..s15` (single-endpoint winbox/pc12; counted in N, excluded from wall mean), `r4_noax_s1..s9`, `r4_nobudget_s1..s9`, `r4_axoff_budoff_s1..s9`, `r4_vd8_s1..s9` (verify-done ON), `r4_novd8_s1..s9` (verify-done OFF).
- Earlier non-rebalanced runs (`r4_vdone`, `r4_vdone2`, `r4_vdone3`, `r4_shard6`, `r4_rebal1`) are excluded from this table (different split / shard count).
- Failures are dominated by `c4`/`c7` calculator `max_steps_exceeded`; `x4`/`x8` `premature_done` is the failure that verify-before-done veto rescues.

## Round 4c — clean extended to N=20 (s16–s20 added, 2026-12-20 17:25–17:34)

6-shard runs (endpoints 18082/18083/18084/18085/18086/18088) s16–s18; single-endpoint runs (winbox:18089, pc12:18090) s19–s20 (workers 8, ~485–555 s wall vs ~90 s 6-shard).

| config | N | successes/total | rate | mean/batch | sd | wall mean (6-shard, s16–s18) |
|---|---:|---:|---:|---:|---:|---:|
| **clean** | **20** | **1001/1020** | **0.9814** | 0.9814 | 0.0181 | 94.9 s (N=18 6-shard: 749/765 = 0.9791, sd 0.0182) |

- s16=49/51 (c4, c6), s17=49/51 (c4, c7), s18=50/51 (c7), s19=51/51, s20=50/51 (c7); vetoes s16–s20 = 2+1+1+1+1=6 (all rescued OK, all x4/x8/sh4).
- Clean N=20 failure tally (19): max_steps_exceeded ×19 — c7×8, c4×6, c6×3, f6×1, c5×1; **0 premature_done** (verify-before-done guard working).
- Clean N=20 rate 98.14% vs N=15 98.30% → same within noise; 51-task suite effectively at ceiling (~1 fail/run, calculator max-step).
- s21–s28: one replicate per all-8-endpoint (including winbox/pc12), see Round 4d below.

## Round 4d — s21–s28 one replicate per endpoint (8 endpoints in parallel, 2026-12-20 17:39:56–17:49:02)

| run | endpoint | success | wall (s) | fails | vetoes (all OK) |
|---|---|---:|---:|---|---:|
| s21 | node6:18082 | 50/51 | 510.1 | c7 | 3 (x2,x4,x8) |
| s22 | node5:18083 | 49/51 | 538.2 | c5,c7 | 2 (x4,x8) |
| s23 | lan5070b:18084 | 51/51 | 262.3 | — | 0 |
| s24 | pc5:18085 | 51/51 | 488.3 | — | 3 (sh2,x2,x8) |
| s25 | pc6:18086 | 51/51 | 505.0 | — | 3 (x2,x4,x8) |
| s26 | node8:18088 | 50/51 | 489.8 | c5 | 2 (x4,x8) |
| s27 | winbox:18089 | 50/51 | 545.6 | c5 | 1 (x4) |
| s28 | pc12:18090 | 50/51 | 493.6 | c7 | 1 (x8) |

- s21–s28: **402/408 = 98.53%**; 6 vetoes in 5 runs rescued OK. lan5070b (RTX 5070 12G) was ~2× faster (262 s) than 5060 Ti endpoints (~490–545 s).
- **Clean N=28: 1403/1428 = 98.25%** (mean 0.9825, sd 0.0168). 6-shard N=15 749/765 = 97.91% (mean wall 92.1 s); single-endpoint N=13 654/663 = 98.64% (mean wall 496.5 s).
- All 28 reps: 25 failures total, 100% `max_steps_exceeded` (calculator c4/c5/c7/c6 dominate); **0 premature_done** since verify-before-done ON. Suite at ceiling; next agent gains need harder tasks or calculator step-efficiency.
