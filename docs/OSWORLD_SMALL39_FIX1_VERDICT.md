# OSWorld small39 — fix1 VERDICT（2026-12-21 07:56 CST）

**判定：STOP-LOSS（1/26 翻正，预注册 ≤1 = STOP-LOSS；prompt-level loop warning 无效）**

## 结果（`results/small39_0350_fix1/summary/results.json`，06:03–07:16，0 err）
- 26 个原 0 分题（同 12 步、同 AX 观察、同 node6 planner qwen4、0 GPU）→ **success = 1/26**（mean .0385）。
  - 唯一翻正：`libreoffice_calc` `357ef137`（5 步：click E3 → click 另一格 → type `=D3*24*F3` → enter → DONE；原版 12 步打满，第 4 步起 9 步在 (475,361)/(475,339) 间 A/B 循环）。
- 运行后合计：small39 9/39 → **10/39 (25.6%)**；可运行题 10/35 = 28.6%（4 err 未变）。
- 预注册：≥5/26 翻正（total 14/35=40%）SUCCESS；2–4 partial；**≤1 STOP-LOSS → 命中**。

## 机制诊断（为什么 05:34 patch 没救回）
- Patch 生效面：wait 动作 41→22；**任意连续重复 ≥2 的题 24→19、≥3 的题 21→14**；末 4 步 ≤2 种动作的题 18→12；末 6 步 ≤2 种动作 15→7；每题平均 unique 动作 5.04→5.92。→ 直接连点确有减少，但只在 1/26 翻正。
- **关键盲区：`_loop_warning()` 只在「连续完全相同 exec」k≥2 时触发；而失败主要是 A/B 交替 2-循环。**
  - 例：`chrome 7b6c7e24`（原 0 分）12 步里 `Delete data` (1185,818) 与 `Delete browsing data…` (1307,670) 交替 6 轮，每一步都与前一步不同 → warning 从未触发；300 步 planner 输出里 0 次提到 repeat/already。
  - fix1 仍有 19/26 题出现连续重复 ≥2、12/26 以 ≤2 种动作的 4-步循环收尾（7/26 末 6 步 ≤2 种）。
  - 同类残留：thunderbird/gimp 类同坐标连点被警告后改点附近另一个控件，形成新的 2-循环；planner 知道「不要重复」但不知道「下一步该换什么」。
- `result`/`done` 反馈（note_result）与 newline-aware type 未被证明有效；#5 的翻正路径无法归因到单一 patch（原版第 4 步 WAIT 后循环，fix1 第 1–2 步换了格子顺序后直接 type+enter+DONE）。

## 结论与下一步（harness 级，不再加 prompt 措辞）
1. **执行级循环检测 + 强制换类**（对齐 INBOX L274 CANDID：规则 loop 检测 w=5/r=3/τ=80px；在 loop/DONE 点采样 k=4 个恢复候选并过滤重复/DONE；DONE 需 k 个新样本全票）：
   - 检测器：同一坐标 τ=80px 内 ≥3 次 / 最近 4 步唯一动作 ≤2 / 同 accessibility state 哈希重复；命中后**改动作类**（click→key/scroll/esc）+ 采样 k=4 候选重排，而非重复同一坐标附近。
   - 先离线回放 fix1 300 步记录验证检测器能覆盖 12/26 末段 2-循环（0 GPU），再在 5090/5070a 上做小规模（≤10 题、prereg）在线验证；不再用 Mac VM 盲跑 70 分钟。
2. **等待→像素静止/状态变化**（INBOX L275 NightWatch；零模型先做帧差 static settle）：替换固定 WAIT 1.5s / wait seconds=N；先离线检查 fix1 中 22 个 wait 动作前后帧差是否已静止。
3. 本轮起 OSWorld small39 的 prompt patch 线关闭；若做 CANDID 式 harness，须预注册 SUCCESS（如 ≥4/26 翻正）与止损（≤1）。
4. 报告引用注意：OSWorld 结果对外前需做答案键/可行性审查（`"func":"infeasible"`、Gold 文件；见 INBOX L253）。

## 证据文件
- `results/small39_0350_fix1/summary/results.json`（26 records，300 steps）
- `results/small39_0350/summary/results.json`（baseline 39）
- `adapter/skydive_agent.py`（patch 于 05:34；`_loop_warning` 在 L677）
- `OSWORLD_SMALL39_FIX1_PREREG.md`