# OSWorld small39 — vtglm54（Vectide glm-5.4 planner）VERDICT（2026-12-21 12:33 CST，heartbeat 止损）

**判定：STOP-LOSS（0/22 完成题全 0.00；预注册口径下 ≥4/26 已数学不可能）**
- 对照：fix1（qwen4, prompt loop warning）**1/26**；fix2（qwen4, 执行级 loop-guard）**1/26**（mean .038，1 err）；vtglm54（glm-5.4, 同 fix2 harness）**0/22 完成 + 4 未跑** → 与 fix2 无统计差异（0/22 vs 1/26，Fisher p≈1.0），**没有证据 glm-5.4 planner 强于 qwen4**。
- 运行：10:40:00–12:29:42 CST（`results/small39_0350_vtglm54/`、日志 `logs/small39_0350_vtglm54.nohup`、runner `run_small39_vtplanner.sh`；同 26 题 / AX 观察 / 12 步 / loop-guard，仅 planner 换 Vectide `glm-5.4`）。
- **止损原因（12:29 人工停止，非崩溃）**：
  1. 判据已不可达：22/22 完成题全 0.00；fix2 预注册 SUCCESS ≥4/26 已数学不可能，STOP-LOSS ≤1/26 早已命中；
  2. 配额将罄：12:31 实测 Vectide 5h 池 used 4,957.2 / 5,000（**rem 42.8**），预计 task 23 中途见底 → 503→WAIT 垃圾；`quota_watch_vtplanner.sh` 会在 ≤15 时 kill；
  3. 22 题已足够给出方向性结论（0/22 vs fix2 1/26），继续 4 题（~20min VM + 配额）无信息增益，按止损规则停。
- 清理：`run_osworld_subset.py` SIGTERM（rc=143，`VTPLANNER_DONE 12:29:42`）、`quota_watch_vtplanner.sh` kill、UTM/QEMU VM `vmctl.py stop`（已确认无残留进程）。
- 统计（22 题）：VM latency 合计 6,453s，均值 **293s/题**（168–475s）；16/22 撞 12 步上限；5 次 `could not resolve`、2 次 planner error（1× RemoteDisconnected）、10 行含 503（2× 显式 `VectorTide_model_channel_unavailable`，非配额）。

## 关键保留：357ef137 的 0.00 是 harness AX 坐标 bug，不是 planner 差
见 `VTGLM54_PARTIAL_DIAGNOSIS.md`：glm-5.4 在 `357ef137`（fix2/qwen4 唯一成功题）3 步给出与 fix2 成功公式逐字符相同的 `=D3*24*F3`，但 AT-SPI `table-cell "E3"` 的 cx,cy 错位到 (475,336)（真实 (475,360)，落在 E2）→ 写到 E2 → 评测 0.00。**因此 0/22 不能解读为「planner 不是瓶颈」**；11:35 已落地 `_snap_table_cell_coords` + AXResolver 增强（22 unit tests 过），对 fix3 生效。

## 判词
1. OSWorld small39 的「换强 planner」单变量未翻盘（0/22）；结合 fix1/fix2 1/26，瓶颈主要在 **harness 感知/解析 + 多步规划/循环**，不是换更大 planner 就能解决。
2. 下一步唯一值得做的是 **fix3**：用 patched harness（AX 表格坐标吸附、`@(x,y)`、`role "name"`、`X menu`、菜单 role bonus）复测，先跑 3 个 calc + 5d901039（或全 26），验证 357ef137 是否 1.00；**用本地 qwen4 planner（node5 :8082）即可，0 Vectide 配额**。
3. 在 fix3 证明 AX 修复带来可测收益前，不再花 Vectide 配额跑 OSWorld planner 对照。
4. 待 15:00 Vectide 5h 池重置（当前 rem 42.8）后，优先把配额给 GP relational verify 剩余 ~550 题（→ v1 audited 1,905 全量），而不是 OSWorld。