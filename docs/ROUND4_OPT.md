# Round 4 — process_speed_agentloop「马上能做」落地 + 验证（A: AX 文本优先 · B: LLM 调用预算包）

- 日期：2026-12-20 07:39–08:05 CST｜只用 `~/claude-code/scratch/agent_eval/` 目录（未动 pipeline / 服务 / 机队 / paraphrase 批任务）
- 端点：**Basalt 隧道 `127.0.0.1:18084`（lan5070b，RTX 5070 12G，`--llm-model qwen4`）**。理由：探测时 `:8080` Splash /v1/models 正常但一次 chat 要 5.5–15.4 s（`queue_to_start_ms` 6226）；`:8081` 已关闭；18082–18086 五条隧道全 alive，但当时正在跑 paraphrase 5 分片（2 workers/台），小请求实测 18084 最快（1.9–2.3 s）vs 其余 3.0–5.0 s。全程与 paraphrase 共享 18084（wall 时间被拉长约 4.7×，见 §3）。
- 回归基线：Round 3 `r3_ax_v2_solfan_51_combined.json`（51 题 50/51，473 步，task-sum 3583.6 s，grounder 311 次 / 232.5 s）。

---

## 1. A) AX 文本优先 + Solfan 兜底（P1）

### 1.1 改了什么

| 文件 | 改动 |
|---|---|
| `llm.py` | 新增 `TextResolver`（+ `target_matches_widget` / `_clean_tokens` / `_STOP_TOKENS` 从 agent.py 移入，agent 仍 import 同名） |
| `agent.py` | `RunConfig.ax_shortcut=True`；`run_task` 里 `resolve_local()`；`exec_one` 的 `click/double_click(target)` 与 `drag(from_target/to_target)` 先走本地 resolver，**abstain 才** `env.screenshot_png()` + `ground_with_guard`（原路径、原 grounder-retry 守卫不变）；`rec["grounder"]` 增加 `"route": "local"|"solfan"|"oracle"`；stats 增加 `ax_local_hits / ax_local_exact / _substring / _score / ax_local_abstain / ax_local_ms / ax_fallback_calls` |
| `run_eval.py` | `--ax-shortcut / --no-ax-shortcut`（默认开）；summary 增加 `ax_local_*`、`ax_fallback_calls`、`ax_local_ms_mean` |

**TextResolver 三级瀑布（歧义/低分绝不猜，返回 None → 回退 Solfan）：**
1. `exact`：canonical(ax) 去掉尾部 `value="…"` / `value=N (range …)` / `[focused|selected|on|off|checked|unchecked|open in editor|current value|current app]` / `(dialog: …)`、去引号、小写折叠后与 target 逐字相等（且唯一）；
2. `substring`：canonical(target) 是 canonical(widget.ax) 的前缀/子串（或反向）且**唯一**；
3. `score`：OracleGrounder 式 role+token 打分，仅当 `top1 ≥ 4.0` 且 `top1−top2 ≥ 2.5` 且 `target_matches_widget()` 且 **target 的每个带引号串/内容 token 都被该控件文本覆盖** 才接受。
最后还要求 `env.hit_test(widget.center()) == widget` 才返回命中；命中坐标=控件中心。

### 1.2 离线验证（零 LLM）

- **R3 51 题 trace 逐步重放**（`r3_ax_v2_solfan_51_combined.json`，311 个实际执行的 target 步；7 个 `m7` 被 blocklist 拦截的步不计）：`TextResolver` **311/311 命中，全部 tier=`exact`，0 abstain**；与记录的 `clicked_widget` 306/311 一致，5 个不一致全是 R3 里 Solfan 误把 `text field "Subject"` 点到 `To` 的 m2 步——resolver 全部选对 `mail.field.subject`（与 OracleGrounder 一致）。
- **OracleGrounder 离线消融**（`--grounder oracle` 同款打分，无视觉）：306/311 与 R3 记录一致（另 5 个同上，Oracle 也是对的）→ 在 MockOS 上文本匹配精度上界≈100%；`--grounder oracle` 已实现、可在运行时用 `--no-ax-shortcut` 隔离跑（见 §3.3）。
- **安全边界单测**：Files 页 `button "Delete"`（6 个同名）→ None；`Rename` → None；未滚到可见的 `button "Delete" [file: draft_v2.txt]` → None（不会错配 notes.txt）；`Delete button for notes.txt` / `the Body field` / `Spanish option` / `the Volume slider` → 唯一 score 命中。

---

## 2. B) LLM 调用预算包

| 文件 | 改动 |
|---|---|
| `llm.py` | `ACTION_JSON_SCHEMA`（strict：`action` enum = click/double_click/type/key/scroll/drag/wait/done + target/x/y/text/keys/direction/amount/from/to/from_target/to_target/summary，`additionalProperties:false`）+ `ACTION_RESPONSE_FORMAT`；`Qwen4Client.chat(..., response_format=None, session_id=None, stream=False, stream_early_stop=True)`：SSE 流式（`stream_options.include_usage`）、首个完整 JSON action 之后再出现任何内容 token 即 `close()`（early-stop，记 `early_stopped`）、`x-session-id` 头；返回 `timings`（Basalt/Splash 的 `prompt_ms`/`predicted_ms`/`prompt_n`/`predicted_n`/`cache_n`） |
| `agent.py` | `RunConfig.llm_budget=True` / `stream=True` / `run_id`；`llm_chat()` 统一封装：budget 开→ `response_format=ACTION_RESPONSE_FORMAT` + `session_id="{run_id}-{task_id}"`；stream 开→ `stream=True`；stats 增 `llm_prompt_ms / llm_predicted_ms / llm_gen_ms / llm_gen_calls / stream_early_stops / llm_stream_missing_usage`；trace 每步记 `prompt_ms / predicted_ms / gen_ms / cache_n / prompt_n / predicted_n / early_stopped` |
| `run_eval.py` | `--llm-budget / --no-llm-budget`、`--stream / --no-stream`（默认开）；`--max-tokens` 默认：budget 开→**160**、关→1200；`--llm-model` 默认：18082–18086→`qwen4`，否则 `qwen4-35b-a3b`；summary 增 `llm_gen_ms_mean / llm_prompt_ms_mean / llm_predicted_ms_mean`、`stream_early_stops` 等 |

**回退路径**：`--no-ax-shortcut` 恢复「每步 screenshot→grounder」原逻辑；`--no-llm-budget` 恢复无 response_format / 无 session 头 / max_tokens 1200；`--stream/--no-stream` 可关流式。三者独立。

### 2.1 端点能力探测（curl，结果留档）

| 能力 | Basalt 18082–18086 (`qwen4`) | Splash `:8080` (`qwen4-35b-a3b`) |
|---|---|---|
| `/v1/models` | 5/5 alive，loaded，n_ctx 131072，reasoning none 支持 | 200（1 ms），vision=true |
| `response_format: json_schema`（strict） | **200 可用**，输出合法 JSON（引擎内 grammar 约束） | **200 可用** |
| `logprobs` + `top_logprobs` | **支持**（200 且返回 `choices[0].logprobs`） | **400** `"n, logprobs and top_logprobs are not currently supported"` |
| raw `grammar` / `grammar_schema` | 400 `"start the server with --gbnf-grammar on"`（5 台都未开该 flag，未动服务） | 未测（无此参数） |
| SSE `stream:true` + `include_usage` | 可用（末 chunk 带 usage；`timings` 在末 chunk） | 可用（picker 已在用） |
| `x-session-id` | 接受（200）；本次 454 次调用 `timings.cache_n` 全为 0（单槽被 paraphrase 请求穿插冲掉，见 §4） | 接受（无影响） |
| picker 式 `{"id": enum 0..44}` + `max_tokens=2` | 200 但输出被截成 `'{"id'`（finish=length）→ JSON 壳+空格要 ~6–8 tok；要 1–2 tok 需 raw GBNF（要服务端 `--gbnf-grammar on`，未开） | 未测 |

**途中发现并修掉的真 bug**：流式读 SSE 时 `requests` 因响应头无 charset 按 ISO-8859-1 解码 `iter_lines(decode_unicode=True)`，把 `button "×" (multiply)` / `"÷"` 变成 mojibake（`Ã—`/`Ã·`），导致小规模运行里 5 次 resolver abstain→Solfan 兜底（9.5 s）。修复：流式响应设 `r.encoding = "utf-8"`；之后 `× ÷ − + =` 全部 `exact` 本地命中（全量 51 题 0 次 fallback 验证）。

---

## 3. 回归 / 消融数字

### 3.1 小规模 12 题（`results/r4_small12_basalt18084.*`，workers 2，18084；含上述 UTF-8 bug 的版本）

任务 `n1,s1,s5,sh3,f4,m2,m7,c6,c7,x1,x3,x8`（R3 实际 ~143 步）：**11/12，119 步 / opt 109，墙钟 133.9 s（2.13 s/步）**。
- c7 失败（max_steps 13，display 7.5≠30）：planner 输入小数点后显示 `7..` 被误导点 C 的抖动，与 R3 同样 13 步的 c7（:8081）同型（全量里 10 步通过）；c6（R3 唯一失败）14 步通过。
- local 77 / fallback 5（全是 mojibake bug）；grounder 5 次 9.5 s；mean completion 17.0 tok（max 53）；gen 568 ms/步（prompt 460 + decode 109），wall 2027 ms/步（排队占 ~1.46 s）。

### 3.2 全量 51 题（`results/r4_full51_basalt18084.*`，workers 3，18084；bug 已修；默认开关全开）

| 指标 | R3 基线（51 题，:8080+8081） | **R4（51 题，18084，ax-shortcut+budget+stream）** |
|---|---|---|
| 成功 | 50/51（失败 c6） | **50/51 = 98.0%**（失败 x4 `premature_done`，步骤 9/10：填完字段直接 done，忘了点 Submit order；planner 侧漏步，非解析/定位错） |
| 步数 / opt | 473 / 444 | **454 / 444**（−19 步） |
| **grounder 调用** | 311（161 cached） | **0**（abstain 0；304 次 target 全走本地 local） |
| grounder 耗时 | **232.5 s**（492 ms/步） | **0 ms**（本地解析合计 **67 ms**，0.22 ms/次） |
| 其他 click | — | 全部 304 点击命中控件，0 miss，偏移 0.0 px（中心点） |
| LLM 墙钟/次 | 3337.6 s task-sum（含 queue 1451 s + :8081 慢段） | 1205.1 s（含共享 18084 排队 ~948 s） |
| **LLM 服务端计算/步** | ~1080 ms service（:8080 共享） | **564.7 ms**（prompt_ms 453.5 + predicted_ms 111.2，仍与 paraphrase 共享 GPU） |
| 墙钟/步 | 7.58 s（R3 任务均值）/ R1 3.22 s | **2.68 s/步墙钟**（worker 3、与批任务共享 18084，wall/call 2654 ms vs gen 565 ms → 排队占 ~2.1 s/次）；**纯计算 ≈ 0.57 s/步** |
| task-sum / 墙钟 | 3583.6 s / ~30 min（2 workers） | **1215.7 s / 410.4 s（6.8 min，3 workers）** |
| prompt tok/步 | 1205.3（cached 60.6%，:8080） | 1187.7（Basalt usage 不报 cached；timings.cache_n=0，见 §4） |
| completion tok/步 | 17.3（max 131） | **17.5（p95 41，max 60）**；160 帽从未触顶 |
| parse errors / retries / LLM errors | 0 / 0 / 0 | 0 / 0 / 0；early_stops 0（grammar 输出到 `}` 即停，无尾部文本可省） |
| 失败类别 | c6 计算器滑步 | x4 premature_done（新失败；c6、c7 本轮均通过） |

**逐题变化（R3→R4）**：`m2` 17→**9**（本地解析根治了 Solfan 把 Subject 点到 To 的误解析）、`m7` 20→**11**（含 R3 后补的 blocklist cancel-skip 修复）、`sh3` 14→**11**、`c6` 13→14 ✅、`c7` 13→10 ✅、`sh5` 15→14、`sh6` 12→11、`f4` 10→12、`f6` 11→13、`f2` 6→7、`f7` 8→9；`x4` 10→9 ❌。其余 39 题步数不变。

**提速口径**（对照 report：旧 3.22 s/步 R1、7.58 s/步 R3、干净 Basalt 估算 0.77 s/步）：
- grounder 段：232.5 s → **0 s**（−64% 的干净循环耗时，> report 的 −185~210 s 估算）；
- 本机实测干净计算/步 = gen 0.565 s + local 0.0002 s + 其他 ~10 ms ≈ **0.58 s/步**（< 0.77 s/步 估算，对应 51 题串行 ~260 s，比 R3 的 3583.6 s task-sum **~13.8×**）；墙钟在共享 18084 下 410.4 s（6.8 min，**~4.4× 墙钟**）；批任务结束后独占 18084 预期墙钟 ≈ 串行 260 s / 3 workers ≈ 90 s 量级（未实测）。

### 3.3 `--grounder oracle` 消融

- 离线重放（§1.2）：OracleGrounder 306/311 与 R3 记录一致，其余 5 个是 R3 Solfan 误点（Oracle 正确）→ 文本匹配的定位上界=100%。
- 在线小规模：`results/r4_oracle12_basalt18084.*`（同 12 题，`--grounder oracle --no-ax-shortcut`，budget+stream 开，workers 3）：**12/12，111 步 / opt 109，task-sum 289.1 s，墙钟 101.5 s（2.60 s/步墙钟；gen 564.2 ms/步）**；75 次 OracleGrounder 调用共 **6 ms**（0.08 ms/次），0 失败/0 miss/0 parse 错。其中 c7 本轮 7/7 通过（对照小规模 run 的 c7 13 步失败 → c7 是抽样抖动，非功能回归）。
- 说明：全量 R4 跑已经 0 次调用 Solfan，等价于「文本定位消融」的全量上界（50/51）。

---

## 4. 还剩什么 / 未做

1. **x4 的 `premature_done`**（本轮唯一失败）+ R3 的 c6 同族：仍是 planner 侧「done 前没核对 TASK 全部要求」，需要 verify-before-done 守卫（report §9 第 1/3 条）；与本轮优化无关。
2. **picker 枚举 grammar**（`pipeline/.../selector.py`）：不在本次允许改的目录。探测结论：Basalt 上 `response_format json_schema` + `{"id": enum 0..N}` 可用，但 `max_tokens=2` 会把 `{"id": N}` 截断（需 ~6–8 tok）；要 1–2 tok 需 raw GBNF + 服务端 `--gbnf-grammar on`（当前 5 台 Basalt 都没开，未动服务）。logprobs 在 Basalt 可用（Splash 不可用）。
3. **前缀缓存**：`x-session-id` 已接好，但本次 454 次调用 `timings.cache_n` 全 0——18084 单槽被 paraphrase 批任务的请求穿插（批任务结束后、独占端点时再测才有意义）；`--prompt-layout append` 保留可用但未设为默认（会改 prompt 分布、混淆回归）。
4. **grounder cache key 改 `(state_hash, target)` / PNG `compress_level=1`**：未做——Solfan 调用已为 0，收益 ~0。
5. **干净端点复测**：本次 wall 数字含 paraphrase 共享（18084 上 wall/call 2.65 s vs gen 0.56 s）；批任务 ~08:05–08:27 结束后可用同一命令复测安静墙钟/步：`.venv/bin/python run_eval.py --tasks all --llm-url http://127.0.0.1:1808X/v1/chat/completions --llm-model qwen4 --workers 3 --run-id r4_clean`。
6. 全量 `--grounder oracle --no-ax-shortcut` 51 题在线消融未跑（只有 12 题 + 离线重放 + 全量 0-fallback run）。

---

## 5. 复现命令 / 产物

```bash
cd ~/claude-code/scratch/agent_eval
.venv/bin/python selftest.py                                    # 51/51 PASS (未受改动影响)
# 全量 51（本轮主结果）
.venv/bin/python run_eval.py --tasks all --llm-url http://127.0.0.1:18084/v1/chat/completions \
    --llm-model qwen4 --grounder solfan --guards v2 --workers 3 --run-id r4_full51_basalt18084
# 关掉新逻辑（回到 R3 行为）
... --no-ax-shortcut --no-llm-budget --stream
# 小规模 / oracle 消融
.venv/bin/python run_eval.py --tasks n1,s1,s5,sh3,f4,m2,m7,c6,c7,x1,x3,x8 \
    --llm-url http://127.0.0.1:18084/v1/chat/completions --llm-model qwen4 --workers 3 --run-id r4_small12
.venv/bin/python run_eval.py --tasks ... --grounder oracle --no-ax-shortcut --llm-url ... --run-id r4_oracle12
```

产物：`results/r4_full51_basalt18084.{json,jsonl}`, `results/r4_full51_basalt18084_summary.json`, `results/r4_small12_basalt18084.*`, `results/r4_oracle12_basalt18084.*`（及 `_shots/`）。
改动文件：`llm.py`, `agent.py`, `run_eval.py`（`analyze.py` / `selftest.py` / `mockos.py` / `tasks.py` 未改）。
---

## 6. Round 4b — verify-before-done 守卫（2026-12-20 12:36 CST 实现并验证）

**动机**：R4 51 题的剩余失败集中在 planner 侧 `premature_done`（c6/x4/x8）：planner 在 TASK 未完成时直接回 `{"action":"done"}`（x4 summary 写 `"Clicking Submit order to complete the task."` 但没点 Submit；c6 display=46 却 done；x8 summary 写 `"Now I need to open Mail and send…"` 却 done）。

**实现**（`agent.py` + `run_eval.py`，默认开启，`--no-verify-done` 可关；selftest 51/51 PASS）：
- `RunConfig.verify_done=True`、`verify_done_max_vetoes=2`；stats 新增 `verify_done_vetoes`。
- 在 `exec_one` 前拦截 `done`（含 batch 内 done）；veto 时记 trace（`verify_done_blocked=True`）、回 feedback + hint、不调 `env.finish`；单 episode 最多 veto 2 次后放行（防死循环）。
- 4 类高精度检查：
  1. **Calculator**：`env.app=="calculator"` 且 `extract_calc_plan` 有 expected 时，`env.calc["display"] != expected` → veto（c6）。
  2. **commit 状态**：TASK 要求 submit/place order 而 `env.shop_orders` 为空；send/compose email 而 `env.outbox` 为空；click Apply 而 `settings_pending != settings_saved`（s3 "do NOT click Apply" 已排除）。
  3. **modal 未关**：`env.dialog` 或 `env.dropdown` 仍打开 → veto。
  4. **summary 仍描述未完成动作**：`_DONE_INTENT_RE`（"now i need to" / "i will …" / "to complete the task" / "is incorrect" / "need to redo" 等）。
- **历史回放校验**（62 份 `results/*.json`）：summary 正则 0 误杀；状态检查 0 真实误杀（3 条旧 json 缺 `final_state.calc` 的假阳性已排除）；捕获历史 c6×5 / x4×2 / x8×1 / c2×2 / c7×4。

**结果**（6 Basalt 端点分片，`run_verifydone_sharded51.sh` / `run_verifydone_repeat.sh`，workers 2/端，`--grounder solfan --guards v2`）：
- **sample 1**（12:36:29–12:38:16）：**50/51 = 98.04%**，458 步，wall 106.4s；唯一失败 c6（max_steps_exceeded，display=250 expected=136；该局未触发 veto，自己按错后重做超步数）。**sh4 被守卫救回**：step 12 未点 "Submit order" 就 done → veto（"the order has not been submitted yet"）→ step 13 click Submit order → step 14 done → OK（`verify_done_vetoes=1`）。
- **sample 2**（`r4_vdone2`，12:45:52–12:47:39）：**49/51 = 96.08%**，463 步，wall 105.7s；fail c4、c7（均 calculator max_steps：按错序列；无 veto）。
- 对照旧分片样本 47–49/51；守卫仅在真 premature done 时触发，总步数无膨胀（458/463 vs 461）。
- 产物：`results/r4_vdone_merged_summary.json`、`results/r4_vdone2_merged_summary.json`；备份 `agent.py.bak_pre_verifydone_1238`、`run_eval.py.bak_pre_verifydone_1238`。
