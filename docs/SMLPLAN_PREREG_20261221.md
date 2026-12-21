# 小模型 planner 对照预注册：Qwen3.5-0.8B on MockOS-Hard（2026-12-21 15:27 CST）

**目的**：MockOS-Hard 修复 calc_verify guard 后 Qwen4-35B-A3B 已达 192/192 = 100%（N=12/题，r3+r4，`HARD_SUITE_RESULTS.md`）→ 套件对 35B 无区分度。检验它是否能区分**小模型 planner**（项目终点是 ≤1B 模型）。

**模型/服务**：`/root/models/Qwen3.5-0.8B`（Qwen3_5ForConditionalGeneration，非思考模式默认）在 cpod5090 用 vLLM 0.35.0 起 OpenAI 端点 `127.0.0.1:8000`（served-model-name `smlplan`；`max-model-len 16384`；Mac 隧道 18100）。选它是因为 5090 已有权重、0.8B 与项目小模型目标一致。

**协议**（除 planner 外与 Qwen4 基线逐项一致）：`run_eval_hard.py --tasks all --llm-url http://127.0.0.1:18100/v1/chat/completions --llm-model smlplan --grounder solfan --guards v2 --workers 4 --no-shots --run-id smlplan1_hard`；AX 观测、temperature 0、reasoning_effort none、llm_budget on（strict json_schema + max_tokens 160 + stream）、history_window 12、summary_chars 700。
- 唯一差异：`--workers 4`（单服务器 vLLM 连续批处理；Qwen4 基线是 6 端点各 1 in-flight）。如 0.8B 在 workers 4 下出现大量解析错误，再补 workers 1 复核（费用低）。

**指标**：16 题通过率（总体/分类/逐题）、failure_category、steps、parse_errors/parse_retries、invalid_or_rejected、latency_s。

**判读（预注册）**：
- **套件有区分度**：0.8B planner 通过率 **< 80%**（<13/16）；记录失败类别作为「小模型多步」基线。
- **套件仍太易**：0.8B planner 通过率 **≥ 80%** → MockOS-Hard 需换成更难任务层（更长链 / 4+ App / 多窗口 / 长滚动），不再以本套件做模型对比。
- 无训练、无止损线；单次 16 题（~10–20 min GPU）即止，不追加多 seed（除非需要方差估计）。
