# OSWorld 公开端到端（agentic）评测 —— 可行性报告与已落地的最小路径

*2026-12-20 · 子智能体 osworld-eval · 目录 `~/claude-code/scratch/osworld_eval/` · 大文件在外置盘 `<T7>/osworld_eval/`*

## TL;DR

- **能跑，而且已经在 Mac 上跑通了**：不需要 VMware Fusion / Homebrew / sudo。用 **UTM.app 自带的 QEMU 10.0.12（HVF 硬件加速）** + 官方 **`Ubuntu-arm.zip`（12.29 GB→ qcow2 25.0 GB）**，启动官方 OSWorld Ubuntu 22.04 ARM guest 约 **30 s**，guest server（`:5000` `/screenshot` `/execute` `/accessibility` `/setup/*`）全部可用；OSWorld `DesktopEnv`（官方 task setup → step → evaluator 打分）经自定义 provider `utmqemu` **全链路跑通**（2 题 smoke：0 error；无 agent 时得分为 0，符合预期）；**cold revert（弃 overlay 重开）+ 启动 = 31.5 s**。
- **5090 不可行**：容器里没有 `/dev/kvm`、没有 `CAP_SYS_ADMIN`（`CapEff=0xa80425fb`，位 21=0）、没装 qemu/docker；而且它正被训练/评测占用。不要在上面跑 VM。
- **OSWorld 2.1（xlang-ai/OSWorld-V2）现阶段不在本机跑**：108 题，只有 x86 镜像（`osworld-v2-ubuntu-x86.qcow2.zip` 14.89 GB）+ Docker/KVM 或 AWS AMI；还要 gated HF 数据集（需登录接受条款）+ 自托管 `Task-Web/OSWorld-web@osworld-v2.1`（23 个 mock 网站，Docker Compose/Caddy）+ 可选 GitLab。Mac ARM 跑 x86 只能 TCG 软件模拟（不可用），5090 无 KVM → 需要另找 KVM x86 Linux 机器（例如用户的 Windows PC 开 WSL2 嵌套虚拟化 + Docker Desktop，或 AWS AMI `ami-01017272139e01feb` us-east-1）。
- **推荐第一步**：直接用已搭好的 `adapter/run_osworld_subset.py` 跑 **OSWorld v1 的 10 题子集 / `test_small` 39 题** 得到第一个公开标准 agentic 分数（planner `:8080` 当前被别的会话占满、排队严重，pilot 已被此阻塞——见 §6）。

---

## 1. 硬件/环境检查（2026-12-20 实测）

| 项 | Mac Studio (M1 Max 32GB, macOS 27.3) | cpod5090 (RTX 5090 32GB, Ubuntu 22.04 容器) |
|---|---|---|
| 虚拟化 | `sysctl kern.hv_support` = **1**（Hypervisor.framework 可用） | **无 `/dev/kvm`**；`/proc/cpuinfo` 有 28 个 vmx 标志（Xeon 8563C，14 vCPU，64GB RAM），但容器 `CapEff=0x00000000a80425fb` → **无 CAP_SYS_ADMIN**，无法 load kvm/创建设备 |
| 预装 VM 工具 | qemu ✗、brew ✗、UTM ✗、Docker ✗、sudo 需密码 | qemu ✗、docker ✗、VirtualBox ✗ |
| 磁盘 | 系统盘 / 117 GiB 可用；T7 1.0 TiB 可用；T9 1.3 TiB；缓存盘 0.4 TiB | overlay 300G 已用 168G / 剩 133G |
| 当前负载 | 空闲（planner :8080 被其它会话占满；AirPlay 占 5000 端口；:8080 被本地 planner 占） | 正在训练（train_lora_mix_refusal.py 等），**未触碰** |

结论：**Mac 是唯一可行宿主**（HVF 硬件加速的 ARM 虚拟机），5090 不行。

## 2. Benchmark 调研

### 2.1 OSWorld v1（`xlang-ai/OSWorld`，NeurIPS 2024；main 分支 = OSWorld-Verified，2025-07-28 起）
- **任务数**：`evaluation_examples/test_all.json` **368 题**（+2 infeasible）：chrome 45 / gimp 26 / libreoffice_calc 47 / libreoffice_impress 47 / libreoffice_writer 23 / multi_apps 101 / os 24 / thunderbird 15 / vlc 17 / vs_code 23。`test_small.json` = **39 题**（chrome 4, gimp 2, calc 3, impress 2, writer 2, multi_apps 17, os 2, thunderbird 2, vlc 2, vs_code 3）。
- **评分**：每题一个 JSON（`config` setup 步骤 + `evaluator` getter/metric，如 `vm_command_line`、`exact_match`、`is_vlc_playing`、文件/表格比对…），在宿主侧通过 guest HTTP API 读回状态打分 0/1；`show_result.py` 汇总。
- **VM 镜像**（HF `xlangai/ubuntu_osworld`，expanded tree API）：`Ubuntu-arm.zip` **12.29 GB**（12,287,865,453 B，sha256 `c9cb23c1…9cc9`）、`Ubuntu-x86.zip` 12.13 GB、`Ubuntu.qcow2.zip` 12.27 GB、`Ubuntu_claude.qcow2` 23.73 GB。Windows：`xlangai/windows_osworld` 49 GB；macOS：23.45 GB。
- **Provider**：vmware / virtualbox / docker（`happysixd/osworld-docker` + KVM）/ aws / azure / aliyun / volcengine / fastvm / daytona / modal / pyromind。
- **ARM 官方支持**：`vmware/manager.py` 在 macOS 上自动选 `UBUNTU_ARM_URL`；guest `server/main.py` 对 arm64 用 chromium。`Ubuntu-arm.zip` 是 VMware Fusion bundle：**40.3 GB 虚拟盘（12 个 2GB sparse vmdk extent）**，Ubuntu 22.04.4 arm64（kernel 6.5.0-44），EFI，vmx 为 2 vCPU/4GB、nvme、e1000e、svga。
- **宿主依赖**：main 分支 pyproject 要求 **Python ≥3.12**；requirements 很重（torch/easyocr/librosa…）。我们在 scratch 里装了精简子集（venv 1.6 GB，`DesktopEnv` 可 import）。
- **已知坑（官方 docs/guest-image-status.md）**：`Ubuntu.qcow2.zip` 的 guest server 有 X11 连接泄漏（#596，~220 次截图后失败），修复 #500 已合入 main 但未重发镜像；main 里带 `recording_update` 自动更新器（`ensure_recording_server`，`OSWORLD_RECORDING_UPDATE=auto/check/off`）。我们在 pilot 里设 `off`；反正每题 cold reset 会重启 VM。

### 2.2 OSWorld 2.1（`xlang-ai/OSWorld-V2`，release tag `osworld-v2.1`，2026-09-16；paper arXiv 2606.29537）
- **任务数**：`evaluation_examples/test_v2.json` **108 题**；`test_v2_offline_no_internet.json` 82 题。题型：cross_source_reasoning、dynamic_environment、implicit_state_inference、multi_item_state_tracking、visual_spatial_precision、tutorial_following 等。
- **门槛**：代码切 tag；Python ≥3.12 + `uv sync --frozen`；任务类在 **gated HF** `xlangai/osworld_v2_tasks@osworld-v2.1`（需登录接受条款再 `hf auth login`）；完整资产在 gated `xlangai/osworld_v2_assets_gated`（公开 `osworld_v2_assets` 只是匿名 runtime 镜像，不完整）；**自托管 23 个 mock 网站** `Task-Web/OSWorld-web@osworld-v2.1`（Caddy 反代 + docker compose + SSH submodule）；GitLab 任务需自托管 + private token。
- **镜像**：Docker 用 `xlangai/v2-image` 的 `osworld-v2-ubuntu-x86.qcow2.zip` **14.89 GB（仅 x86）** + pinned SHA + KVM；或 AWS AMI `ami-01017272139e01feb`（us-east-1，1920x1080）。**无 ARM 镜像**。
- **结论**：当前硬件（Mac ARM / 无 KVM 的 5090）无法直接跑；需要一台 KVM x86 Linux（或 AWS/云），工作量远大于 v1。等 v1 闭环出分后再考虑。

### 2.3 相关变体/轻量替代

| Benchmark | 规模 | 环境要求 | 本机可行性 |
|---|---|---|---|
| **OSWorld v1** | 368 题（+2 infeasible） | Ubuntu VM（ARM 镜像 × HVF 即可） | ✅ **已跑通** |
| **OSWorld 2.1** | 108 题（offline 82） | x86 KVM Docker 或 AWS + 23 个 mock 网站 + gated HF | ❌ 目前不行（需 KVM 机） |
| **OSWorld-MCP** (ICLR'26) | 158 MCP tools，250 tool-beneficial 题，7 apps | 扩展 OSWorld，同 Ubuntu docker 环境 | 以后可加（在 v1 环境上叠） |
| **OSWorld-G** (NeurIPS'25 Spotlight) | **564 条 grounding 任务**（纯 grounder 评测，repo `benchmark/OSWorld-G.json`） | 无需 VM | ✅ 便宜，可作 ScreenSpot-Pro/v2 之外的第三个 grounder 分 |
| **WindowsAgentArena** (microsoft) | Windows 11 VM；~30GB golden image + Win11 Eval ISO ~6GB | Windows/Linux 宿主 VMware/VirtualBox；Azure ML 并行 | ❌ Mac ARM 不行；需 Windows PC 装 VMware |
| **WebArena** | 812 题 | 6 个 docker 网站（shopping/shopping_admin/reddit/gitlab/map/wikipedia），需 Docker；纯 Web 浏览 | 需先装 Docker（Mac 现有 VMware Fusion 路径不需要）；非桌面 GUI |
| **Mind2Web** | 离线静态 HTML 数据集 | 无交互环境 | 非 agentic 环境，不算端到端 |

## 3. 最小可行路径（已执行，全部脚本在 `adapter/`、`tools/`）

全部放在外置盘 `<T7>/osworld_eval/`（T7 用 63 GB，仍剩 1.0 TB）；scratch 只占系统盘 3.5 GB（venv + uv cache + 源码拷贝）。

| 步 | 做了什么 | 耗时 / 结果 |
|---|---|---|
| 1 | 并行 range 下载 `Ubuntu-arm.zip` → T7（`tools/dl_parallel.py`，14 连接 × 64MB 分块，断点续传） | 12.29 GB / **295 s**（~42 MB/s）；sha256 = HF LFS oid ✅ |
| 2 | `unzip` 到 `vm_arm/Ubuntu-arm/`（12 个 split sparse vmdk + vmx） | 25 GB，~3.5 min |
| 3 | 下 `UTM.dmg` v5.0.9-2（305 MB，GitHub）；拷 `UTM.app/Contents/{Frameworks,qemu}` → `tools/utm5/`（1.8 GB）；用 UTM 源码（Apache-2.0）`QEMULauncher/Bootstrap.c` 编译 **`tools/qemulauncher`**（34 KB，已去掉“父进程退出就杀 QEMU”的 kqueue 线程）；`codesign --sign - --entitlements`（**必须加 `com.apple.security.hypervisor`**，否则 `HV_DENIED 0xfae94007`） | ~1 min |
| 4 | `qemu-img convert -O qcow2 "Virtual Disk.vmdk" vm_arm/ubuntu-arm.qcow2` | **25.04 GB / 68 s** |
| 5 | `python3 adapter/vmctl.py start`：`qemu-system-aarch64 -M virt,highmem=on -cpu host -accel hvf -smp 4 -m 6144 -L utm5/qemu -bios edk2-aarch64-code.fd -drive if=virtio,format=qcow2,file=run/overlay.qcow2 -device virtio-gpu-pci -device qemu-xhci -device usb-tablet -device usb-kbd -nic user,model=virtio-net-pci,hostfwd=… -display none -qmp unix:run/qmp.sock` | guest server ready **~30 s** |
| 6 | hostfwd：**host 15000→guest 5000**（OSWorld server）、19222→9222、18080→8080（宿主 5000 被 AirPlay 占、8080 被本地 planner 占）；`get_ip_address()` 返回 `127.0.0.1:15000:19222:8006:18080` | — |
| 7 | 分辨率：ARM 镜像默认 **1280x800**；`vmctl.set_resolution()` 在每次启动后向 guest 发 `xrandr --output Virtual-1 --mode 1920x1080`（1920x1080 模式本就存在；与 OSWorld 默认 `SCREEN_WIDTH/HEIGHT` 占位符一致） | 1-2 s |
| 8 | OSWorld 集成：克隆 `repos/OSWorld`（main），新增 `desktop_env/providers/utmqemu/provider.py`（`UTMQemuProvider`: start/stop/revert(弃 overlay 重建)/savevm 尽力而为；`UTMQemuVMManager`: 单 VM 注册表），`providers/__init__.py` 加 3 行分支，`desktop_env.py` 2 处把 `"utmqemu"` 加进 provider_name 集合 | 3 行 patch |
| 9 | 实跑 `DesktopEnv(provider_name="utmqemu")`：os 题 `5ea617a3`（回收 Trash 里的海报）→ setup（下载文件→`gio trash`→点击）/step/evaluate | 0.9 s init、3.3 s reset、2.9 s step、evaluate 正常返回 0（未操作）✅ |
| 10 | 写 `adapter/run_osworld_subset.py`（写 `<out>/pyautogui/screenshot/skydive/<domain>/<id>/result.txt`，**官方 `show_result.py` 已实测可读**：`Runned: 1 Current Success Rate: 0.0 % … Total tasks: 368`）+ `adapter/skydive_agent.py`（Skydive planner Qwen4Client + Solfan grounder + `to_pyautogui` 翻译，自测 9 种动作通过） | 2 题 no-agent smoke：6 s + 37 s（含 cold revert 31.5 s），0 error；冷启动 DesktopEnv 30.8 s ✅ |

**关键实测时延**（M1 Max 32GB，4 vCPU/6GB 虚拟机）：
- 截图 `/screenshot` 1920x1080 PNG ≈ 1.3 MB：**0.34 s**；无障碍树 `/accessibility` 173 KB XML：**1.27 s**；`pyautogui` 命令 `/execute`：**0.11 s**
- reset+setup（含 HF file_cache 下载）：3.3 s（已缓存）；**revert+cold boot：31.5 s**；boot→guest server ready：~30 s
- host 端 `DesktopEnv` 一次 `env.step` 往返：~2.9 s（含 OSWorld 默认 pause 2 s；我们 runner 用 `--pause 1.5`）

## 4. 坑（都踩过并已解决）
1. **HV_DENIED**：`-accel hvf` 需要进程有 `com.apple.security.hypervisor` entitlement（自己编的 `qemulauncher` 需 ad-hoc codesign；UTM 自带 `QEMULauncher.app` 直接跑会 SIGTRAP 133）。
2. **UTM 5 的 QEMU 是 dylib 不是可执行文件**：必须通过 `qemulauncher <dylib> <args>` 调（`qemu-system-aarch64 --version` 报 exec format error 是正常的）。
3. UTM `Bootstrap.c` 里的 `WatchForParentTermination` 会在父进程退出时杀 QEMU → 已从我们的 launcher 里去掉（否则后台常驻会掉）。
4. QEMU 需要 `-L <UTM>/qemu` 找 `efi-virtio.rom` 等固件，否则 `failed to find romfile`。
5. 宿主 5000 端口 = macOS AirPlay Receiver；8080 = 本地 planner → hostfwd 必须换端口（15000/19222/18080）。
6. ARM 镜像重启回 1280x800 → 每次 start 后跑 xrandr（已自动化）。
7. guest `/execute` 的 `shell:true` 时 `command` 必须是**字符串**（传 list 只会跑第一个词）——OSWorld 自身已处理。
8. Ubuntu-arm.zip 的 guest server 早于 #500 截图泄漏修复：单次启动跑很久（>~220 截图）可能异常；对策：默认每题 cold reset（31.5 s），或开 `OSWORLD_RECORDING_UPDATE=auto` 让 OSWorld 更新 guest server（未验证）。
9. 跑完 `env.close()` 会停 VM；下次 `DesktopEnv()` 初始化时 provider 强制重建空 overlay，保证从干净镜像开始；同一 `DesktopEnv` 多题之间 `reset()` 自动 revert。

## 5. 磁盘/文件清单
- 外置盘 `T7/osworld_eval/`：`Ubuntu-arm.zip` 12.3 GB（确认后可删）、`vm_arm/Ubuntu-arm/` vmdk 25 GB（确认后可删）、`vm_arm/ubuntu-arm.qcow2` 25.0 GB（**基镜像，只读 backing**）、`vm_arm/run/{overlay.qcow2,qmp.sock,qemu.log}`、`tools/utm5/` 1.8 GB、`tools/UTM.dmg`+`UTM-4.6.2.dmg`+`lima…`（可删）、`cache/`（OSWorld task 文件缓存）。
- scratch `~/claude-code/scratch/osworld_eval/`（3.5 GB）：`repos/OSWorld`（含 utmqemu provider 补丁）、`repos/OSWorld-V2`、`research/`（README 等）、`tools/{qemulauncher,uv,dl_parallel.py}`、`.venv`（Python 3.12 + OSWorld 精简 host 依赖）、`adapter/`、`results/`、`logs/`。

## 6. 当前状态 & 下一步
- **已验证**：VM 启动/guest API/DesktopEnv reset·step·evaluate/多题 revert/结果落盘，全链路 0 error。
- **被阻塞、已中止**：22:35 用 `adapter/skydive_agent.py` 对 `os/5ea617a3` 做真实 pilot 时，本地 planner `127.0.0.1:8080` 被其它会话占满（7 条 ESTABLISHED，我们 40 s 的文本探针都超时），pilot 卡在第一次 LLM 调用 4 分钟无进展，已 kill 并 `vmctl stop` 清场（不是 adapter 问题；Solfan grounder `:8790/health` 200 正常；`skydive_agent.py` 的 `to_pyautogui` 自测通过）。planner 空闲时重跑即可。
- **下一步（按顺序）**：
  1. `cd ~/claude-code/scratch/osworld_eval && .venv/bin/python adapter/run_osworld_subset.py --tasks os/5ea617a3-0e86-4ba6-aab2-dac9aa2e8d57 --max-steps 8 --out results/pilot_1`（planner 空闲时先跑 1 题验证 agent 闭环；`--agent none` 可做纯环境 smoke）。
  2. 出 39 题 `test_small` 分数 → 第一个 OSWorld 公开标准 agentic 基线；再扩到 368 题全量（按 10 题 ~10-15 min 估算，全量单线程 ~1-2 天，可考虑 2 个 VM 并行或降 pause）。
  3. 可选：`OSWORLD_RECORDING_UPDATE=auto` 验证 guest server 更新；`--require-a11y-tree` 打开 AX 树；`skydive_agent.py` 补 `ax` observation 解析。
  4. 可选加测：OSWorld-G 564 题 grounding（无需 VM）；OSWorld-MCP（在 v1 上叠）。
  5. OSWorld 2.1：等有 KVM x86 Linux 宿主（Windows PC WSL2 嵌套虚拟化 Docker Desktop，或 AWS AMI）再做；本机与 5090 不做。