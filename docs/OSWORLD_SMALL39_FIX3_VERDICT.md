# OSWorld small39 — fix3（patched harness 快速复测）VERDICT（2026-12-21 13:08 CST，main）

**判定：PARTIAL（预注册口径）——AX 网格吸附修复确实生效：357ef137 恢复 1.00（5 步 / 112s，fix2 为 7 步 / 132s）；但另 3 个 resolver 目标题全部仍 0.00（12 步），resolver 增强无额外收益。**

- 运行：12:41:37–12:55:38 CST（`run_small39_fix3.sh`；日志 `logs/small39_0350_fix3.nohup`；结果 `results/small39_0350_fix3/`；planner = 本地 qwen4（node5 隧道 :18082），0 Vectide 配额；VM 3072MB/2CPU；`FIX3_DONE rc=0`）。
- 预注册：`OSWORLD_SMALL39_FIX3_PREREG.md`（12:43）。4 题：`libreoffice_calc/{357ef137,42e0a640,abed40dc}`、`libreoffice_impress/5d901039`。

| 题目 | fix2（qwen4，旧 harness） | vtglm54（glm-5.4，旧 harness） | **fix3（qwen4，patched harness）** |
|---|---|---|---|
| libreoffice_calc/357ef137 | **1.00** (7 步, 132s) | 0.00 (10 步, 475s) | **1.00** (5 步, 112s) |
| libreoffice_calc/42e0a640 | 0.00 (12 步) | 0.00 (12 步) | 0.00 (12 步, 210s) |
| libreoffice_calc/abed40dc | 0.00 (12 步) | 0.00 (12 步) | 0.00 (12 步, 242s) |
| libreoffice_impress/5d901039 | 0.00 (12 步) | 0.00 (12 步) | 0.00 (12 步, 210s) |
| 合计 | 1/4 | 0/4 | **1/4**（mean 0.250，0 err） |

**判读**：
1. 357ef137 在 patched harness 下第 1 步 `click(475,336)→click(475,361)`（网格吸附把 E3 从 E2 纠正回正确单元格），第 3 步写入 `=D3*24*F3` → **1.00**；比 fix2 少 2 步、快 20s。**AX 坐标 bug 诊断与修复闭环确认**（见 `VTGLM54_PARTIAL_DIAGNOSIS.md`）。
2. 另 3 题 3/3 仍 0.00，轨迹显示失败在 **planner 层面游走**（`press(escape)`/`scroll(-50)`/无关坐标点击/doubleClick，12 步打满），不是表格坐标错位 → resolver 增强（`@(x,y)`、`role "name"`、菜单 bonus）在这 3 题没有产生可测收益。
3. 按预注册 PARTIAL 分支本应对照跑全 26 题 fix3；**本轮到 13:08 决定暂不追加**：① 3/3 已知 resolver 相关题未翻正，预期全 26 仍 ≈1/26；② OSWorld harness 线已连续 fix1 1/26、fix2 1/26、vtglm54 0/22、fix3 1/4（无新增题）→ 按止损规则不继续追加 VM 实验；③ 保留 `adapter/skydive_agent.py` 的 AX 网格吸附修复（对 357ef137 类表格题稳健有效，5 步 vs 7 步）。若后续有新的多步 agent 假设再复用此 harness。
4. 与 vtglm54 VERDICT 一致：瓶颈在**感知/解析 + 多步规划/循环**，不在 planner 参数规模；Vectide 配额继续留给 15:00 后的 GP relational verify 余量（~550 题），不用于 OSWorld。