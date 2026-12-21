# MockOS-Hard 套件基线与失败归因（2026-12-21）

_15:16 CST 落盘（main autopilot）。数据：`agent_eval/results/r5_hard*`、`r5_clean7ep*`；任务定义 `HARD_TASKS_20261221.py`；提案 `HARD_SUITE_PROPOSAL.md`。_

## 0. 一句话

MockOS-Hard（16 题，跨 App/长链/恢复/克制/滚动/设置）在 **Qwen4-35B planner + Solfan grounder + guards v2** 上的首轮基线是 **187/192 = 97.4%**（N=12/题，rounds 1–2）；全部 5 个失败（h5 ×4、h6 ×1）**不是模型能力问题，而是 eval harness 的 `calc_verify` guard bug**：它把正确结果（显示 "71."）判成不匹配、且把多步链中途 "=" 的中间结果判成最终结果不匹配 → 提示模型 `click C` 重来 → 模型照做后耗尽 `max_steps`。修复 `agent.py`（`calc_seq_verdict` + 提示分型）后 round 3 **96/96 = 100%**、round 4 复核再 **96/96 = 100%**（6 端点 × 16 题 × 2 轮，h5/h6 均 12/12；合计 **192/192 = 100%**，N=12/题）。**结论：MockOS-Hard 对 Qwen4-35B 已到天花板（修复后 100%）；要保留区分度，需要小模型 planner 对照（Qwen3.5-0.8B，15:26 已起跑，`SMLPLAN_PREREG_20261221.md`）或新增更难任务（≥4 步链/4+ App 交叉/多窗口歧义）。**

## 1. 实验设置

- 套件：`HARD_TASKS_20261221.py`，16 题 h1–h16；`selftest_hard.py` 16/16 正例 + 8/8 负例拒绝 + guard-compat 0 fail。
- 分类：`hard_cross` h1–h3（3 App 跨链/设设置-文件笔记邮件/滚动+替换）、`hard_calc` h4–h6（3–4 步计算链）、`hard_recovery` h7–h9（应用拒绝→恢复、对话框取消、放弃删除）、`hard_restraint` h10–h13（不要点 Apply/Send/Submit/Save）、`hard_scroll` h14、`hard_settings` h15–h16（多设置/reset 后重设）。
- 预算：max_steps 11–40，optimal 5–22（h5 optimal 13 / max 24；h6 optimal 12 / max 22）。
- 运行参数：`run_eval_hard.py --tasks all --llm-model qwen4 --grounder solfan --guards v2 --workers 1 --no-shots`；AX 观测、temperature 0、reasoning_effort none、history_window 12；day_capped 每端 1 in-flight。
- 端点（6 个可用 Basalt Qwen4-35B-A3B）：node5:18082、node5:18083、lan5070b:18084、node8:18088、winbox:18089、pc12:18090。pc6:18086 长 prompt 不可用（KV ~1.5k tokens），未用。每个 run-id = 一台主机跑全部 16 题（1 个 replicate / 题 / 轮）。

## 2. 结果总表

| 轮次 | 时间 | run-ids | 端点 | n | 成功 | 成功率 | wall/端点 |
|---|---|---|---|---|---|---|---|
| clean 复测（51 题） | 14:33–15:01 | r5_clean7ep_e1,e2,e3,e5,e6,e7 | 6 | 306 | 306 | **100%** | 492–860s |
| hard round 1 | 14:38–14:47 | r5_hard_e1,e2,e3,e5,e6,e7 | 6 | 96 | 93 | **96.9%** | 207–424s |
| hard round 2 | 14:54–15:01 | r5_hard2_e1,e2,e3,e5,e6,e7 | 6 | 96 | 94 | **97.9%** | 216–373s |
| **hard 基线（r1+r2）** | — | — | 6 | **192** | **187** | **97.4%** | — |
| hard round 3（guard 修复后） | 15:09:51–15:15 | r5_hard3_e1,e2,e3,e5,e6,e7 | 6 | 96 | 96 | **100%** | 205–307s |
| hard round 4（post-fix 复核） | 15:16:56–15:23 | r5_hard4_e1,e2,e3,e5,e6,e7 | 6 | 96 | 96 | **100%** | 210–387s |
| **post-fix 合计（r3+r4）** | — | — | 6 | **192** | **192** | **100%** | — |

Round 3 每端点 steps 182–189 / 16 题（总 1,104 步，均 11.5 步/题）、Round 4 全部 `FAILS []`；r3+r4 合并 h5 12/12、h6 12/12、其余 14 题各 12/12。

### 逐题基线（rounds 1+2，N=12/题）

| task | cat | opt/max | 通过 | 备注 |
|---|---|---|---|---|
| h1–h4 | cross/calc | — | 12/12 | 100% |
| **h5** | hard_calc | 13/24 | **8/12 (66.7%)** | 失败 4 次全为 max_steps：e3r1、e7r1、e5r2、e7r2 |
| **h6** | hard_calc | 12/22 | **11/12 (91.7%)** | 失败 1 次 max_steps：e3r1 |
| h7–h16 | recovery/restraint/scroll/settings | — | 12/12 | 100% |

按类别（r1+r2 合计）：hard_cross 36/36、hard_calc 31/36（86.1%）、hard_recovery 36/36、hard_restraint 48/48、hard_scroll 12/12、hard_settings 24/24。全部 5 次失败的 `failure_category` 均为 `max_steps_exceeded` / `ended_reason=max_steps`；无 grounder 失败（`ax_local_hits`=全部步、`grounder_calls`=0）、无 parse error、无 verify_done 否决。

## 3. 失败归因：`calc_verify` guard 两个 bug（`agent.py`）

### 轨迹证据

- **r5_hard_e3 h6**：1–12 步 `1 2 . 5 × 4 = − 8 ÷ 3 =` → 第 12 步显示 **14（= 正确答案）**；第 13 步却点 `C`，重来并在 22 步耗尽（final display "1"）。`calc_verify_hints=2`、`cycle_hints=3`。
- **r5_hard_e3 / r5_hard2_e5 h5**：1–9 步 `9 6 ÷ 8 = + 1 3 =`（12→25 正确）→ 第 10 步点 `C` 重来；24 步耗尽（display "12"）。`calc_verify_hints=2`。
- **r5_hard_e7 / r5_hard2_e7 h5**：1–12 步 `9 6 ÷ 8 = + 1 3 = × 3 =`（12→25→75 正确）→ 第 13 步点 `C` 重来；24 步耗尽（display "75"）。
- 成功轨迹（r5_hard_e1 h5）：`9 6 ÷ 8 = + 1 3 × 3 − 4 = done`（14 步）→ 同样在第 5 步中途按了 "="，但恰好没有服从误导提示。

### 根因（`agent.py` 旧 1047–1073 行；备份 `agent.py.bak_20261221_1515`）

1. **正则吞掉尾句点**：`re.search(r"Pressed (.+?)\. Display: (\S+)", s)` 对 `"Pressed =. Display: 71."` 捕获 `disp = "71."` → 与 expected `"71"` 比较永远 False → **即使算对也输出 "display does NOT match!"**。
2. **把中间结果当最终结果比**：任何 "="（含多步链中途 "="，如 `96 ÷ 8 =` 得 12）都拿最终 expected（71）比较 → 报 mismatch；提示文案写 "**click C and re-enter the correct sequence**" → 模型有时照做，清掉正确中间值重算，耗尽 max_steps。
3. 同歩的 `CALCULATOR CHECKLIST` 提示也写 "Only after pressing '=' must the display equal the expected result; if it does not, click C and restart" —— 同样误导中途 "="。
   - 影响范围：只触发于「模型按提示去点 C」的轨迹（temperature 0 下仍因 vLLM batching 非确定性而分支）；clean 51 题里的 9 道 calc 题（含 c3/c4/c5/c6 多步链）只收到 hint 但未点 C，仍 100% 通过，故 clean 基线（98.5% N=9 / 100% r5_clean7ep）不受影响。h5/h6 只是链更长、更易被误导。

### 修复（15:10–15:12）

- 新增 `agent.calc_seq_verdict(calc_plan, calc_seq, disp)`：去掉尾句点 + 数值比较；把「自上次 C 以来按下的键（去掉 "=" 后）是 canonical `buttons` 的真前缀」判为 `intermediate`，前缀完整才比 expected；`Error` → mismatch；无 plan → unknown。
- `calc_verify` 提示分三型：
  - `intermediate` → 明确 "That is an INTERMEDIATE result — do NOT press C; continue with the remaining buttons IN ORDER: …"；
  - `match` → "display MATCHES … if every step complete, reply done (do NOT press C)"；
  - `mismatch` → 仅在序列偏离/完整序列结果错时才建议 click C 重来。
- `calc_seq` 跨 "=" 保留（只在 C 时清空），使中途 "=" 不破坏前缀判断。
- 同步修正 `CALCULATOR CHECKLIST` 文案（中途 "=" 出现中间结果正常、不要按 C）。
- 测试：`test_calc_guard_fix.py` **18/18 PASS**；`selftest_hard.py` **16/16 正例 + 8/8 负例 + guard-compat 0 fail**。

### 验证（round 3）

修复后 6 端点 × 16 题 = **96/96 = 100%**；h5 6/6（其中 e6 13/13 步、e1/e2 等直接按清单执行）、h6 6/6（e3 12/12、e5 12/12、e6 14/12、e7 14/12）。**假设「5 个失败全部由 guard bug 造成」被证伪的前提未触发 → 确认为 harness bug。**

## 4. 结论与下一步

1. **MockOS-Hard 当前对 Qwen4-35B 无区分度**：修复后 r3+r4 合计 **192/192 = 100%**（N=12/题）；基线 97.4% 与 clean 51 题 100% 几乎无差。旧基线里的 h5/h6 低分是 harness 产物，不应作为「模型短板」引用。
2. 要保留「多步/长链」体验侧指标的价值，二选一（先 prereg）：
   - **小模型 planner 对照（已启动 15:26）**：5090 vLLM 起 `Qwen3.5-0.8B`（served-model-name `smlplan`，隧道 18100），同 16 题、同 guards/预算，`--workers 4`；预注册 `SMLPLAN_PREREG_20261221.md`：0.8B 通过率 <80% → 套件有区分度；≥80% → 需换更难任务层。run-id `smlplan1_hard`，日志 `results/smlplan1_hard.run.log`。
   - **新增更难任务层**：≥4 步运算链 + 小数/括号、4+ App 交叉、多窗口/歧义目标、长滚动（>2 屏）等（先写提案 + selftest）。
3. 保留 guard 修复：对所有含多步计算（中途 "="）的 MockOS/未来套件评测都生效；不影响其它 guard。
4. 备注：day_capped 期间 6 端点跑一轮 MockOS-Hard ~3.5–6 min；如夜间 night_full 可多 worker 提速或加 N。
## 5. 小模型 planner 对照（Qwen3.5-0.8B）与 guards-v1 消融（15:26–15:34，预注册 `SMLPLAN_PREREG_20261221.md`）

### 5.1 Qwen3.5-0.8B planner（5090 vLLM `smlplan`，隧道 18100）

- 设置：`run_eval_hard.py --tasks all --llm-url http://127.0.0.1:18100/v1/chat/completions --llm-model smlplan --grounder solfan --guards v2 --workers 4 --no-shots --run-id smlplan1_hard`（其余与 Qwen4 基线一致）。h1–h15 为 solfan 配置（`grounder_calls`=0）；h16 因 AX abstain 触发对已下线 Solfan :8790 的 grounder fallback 挂起（90s×2/步），单独 `--grounder none` 复跑（17/9 步 max_steps）。合并 `results/smlplan1_hard_merged.json`。
- **结果：0/16 = 0%**（16/16 题均 `max_steps_exceeded`；0 parse_errors / 0 parse_retries / 0 invalid_or_rejected —— strict json_schema 让 0.8B 动作格式 100% 合法；320+ 次 LLM 调用，prompt_tokens 48.3 万 / completion 4,156，平均 ~1.26s/步）。
- 定性（轨迹）：**会输出合法动作但不会完成任务**——h1 连续 40 次 `click Calculator`（卡在 App 切换）；h9 `Delete→Cancel` 重复 9 轮（已满足「删了又取消」却不发 `done`）；h10 点了 `Apply`（违反克制）后反复拖 Volume 滑块；h15 `Apply` 连点；h3/h12 等步数跑满却未完成。guard 统计：cycle_hints 25、repeat_hints 117、verify_done_vetoes 0。
- 判读（按预注册）：**套件有强区分度**（Qwen4-35B 100% vs Qwen3.5-0.8B 0%，<80% 判据成立）；0.8B 的失败集中在「状态跟踪 / 循环脱离 / 何时结束（done）/ 克制」，而非动作格式。

### 5.2 guards-v1 消融（r5_hardv1，6 端点，15:27–15:34）

- 设置：`--guards v1`（关闭 guards-v2 的 cycle/dialog/calc 提示与跨 App facts memory；`--verify-done` 默认仍开）；其余同基线。
- 结果：全部 6 端点完成，**96/96 = 100%**（e1 431.6s、e2 521.1s、e3 279.1s、e5 210.9s、e6 254.8s、e7 220.8s；`fails []`；`results/r5_hardv1_*_merged_summary.json`）。
- 判读：**guards-v2 的 cycle/dialog/calc 提示与跨 App facts memory 对 Qwen4 35B 在 MockOS-Hard 上 ≈ 0pp 贡献**（非拐杖；v1 无 calc hint，也不触发旧 bug）。注：`--verify-done` 默认仍开，故本消融只关 guards_v2 提示/记忆，不等于 verify-done 消融（verify-done 在 clean 51 ROUND4 为 +3.9pt）。
