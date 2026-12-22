#!/usr/bin/env python3
"""Real macOS multi-step E2E benchmark: Calculator (AX-first) + Safari local counter fixture (OCR).

20 tasks total (12 Calculator arithmetic, 8 Safari button-sequence tasks). Every step is a real
capture -> selector (Qwen/Rule) -> real System Events click -> post-task OCR verification of the
actual app state. No simulated input. Writes pipeline/results/real_mac_e2e_bench.json.

Run: cd pipeline && PYTHONPATH=src .venv/bin/python real_mac_e2e_bench.py
Env: BENCH_LIMIT=N (smoke subset), BENCH_UPDATE_KPI=1 (also write local_scout/real_mac_e2e_results.json)
"""
import json
import os
import re
import subprocess
import sys
import time

from skydive_pipeline.config import load_config
from skydive_pipeline.session import StreamingSession
from skydive_pipeline import native
from skydive_pipeline.frames import capture_window_by_id
from skydive_pipeline.bench import _activate_and_capture

from pathlib import Path
PIPELINE_DIR = Path(__file__).resolve().parent
SCR = Path(os.environ.get("SKYDIVE_SCRATCH", PIPELINE_DIR.parent))

CALC_TASKS = [
    ("calc_7x8", ["点击全部清除", "点击 7", "点击 乘", "点击 8", "点击 等于"], "56"),
    ("calc_9plus6", ["点击全部清除", "点击 9", "点击 加", "点击 6", "点击 等于"], "15"),
    ("calc_5x4", ["点击全部清除", "点击 5", "点击 乘", "点击 4", "点击 等于"], "20"),
    ("calc_8plus7", ["点击全部清除", "点击 8", "点击 加", "点击 7", "点击 等于"], "15"),
    ("calc_6x6", ["点击全部清除", "点击 6", "点击 乘", "点击 6", "点击 等于"], "36"),
    ("calc_9x9", ["点击全部清除", "点击 9", "点击 乘", "点击 9", "点击 等于"], "81"),
    ("calc_4x8", ["点击全部清除", "点击 4", "点击 乘", "点击 8", "点击 等于"], "32"),
    ("calc_7plus9", ["点击全部清除", "点击 7", "点击 加", "点击 9", "点击 等于"], "16"),
    ("calc_8x5", ["点击全部清除", "点击 8", "点击 乘", "点击 5", "点击 等于"], "40"),
    ("calc_6plus6", ["点击全部清除", "点击 6", "点击 加", "点击 6", "点击 等于"], "12"),
    ("calc_9x7", ["点击全部清除", "点击 9", "点击 乘", "点击 7", "点击 等于"], "63"),
    ("calc_8x8", ["点击全部清除", "点击 8", "点击 乘", "点击 8", "点击 等于"], "64"),
]

SAFARI_TASKS = [
    ("saf_1_2_3", ["Click Clear Total", "Click Add One", "Click Add Two", "Click Add Three"], "6"),
    ("saf_5_5", ["Click Clear Total", "Click Add Five", "Click Add Five"], "10"),
    ("saf_3_3_3", ["Click Clear Total", "Click Add Three", "Click Add Three", "Click Add Three"], "9"),
    ("saf_2x5", ["Click Clear Total", "Click Add Two", "Click Add Two", "Click Add Two", "Click Add Two", "Click Add Two"], "10"),
    ("saf_5_1_2", ["Click Clear Total", "Click Add Five", "Click Add One", "Click Add Two"], "8"),
    ("saf_3_5_5", ["Click Clear Total", "Click Add Three", "Click Add Five", "Click Add Five"], "13"),
    ("saf_2_2_2_1", ["Click Clear Total", "Click Add Two", "Click Add Two", "Click Add Two", "Click Add One"], "7"),
    ("saf_1x6", ["Click Clear Total", "Click Add One", "Click Add One", "Click Add One", "Click Add One", "Click Add One", "Click Add One"], "6"),
]


def ocr_texts(path, cfg):
    o = native.ocr_file(path, maxdim=cfg.ocr_maxdim, lang=cfg.ocr_lang)
    return [str(it.get("text", "")).strip() for it in o.get("items", [])]


def find_window(wid):
    return next((w for w in native.list_windows() if w.get("id") == wid), None)


def verify_calc(wid, cfg, expect):
    w = find_window(wid)
    if not w:
        return False, [], None
    fr = capture_window_by_id(w, cfg.out_dir / "frames")
    texts = ocr_texts(fr.path, cfg)
    norm = [t.replace(",", "").rstrip(".") for t in texts]
    return any(t == expect for t in norm), texts, fr.path


def verify_safari(wid, cfg, expect):
    w = find_window(wid)
    if not w:
        return False, [], None
    fr = capture_window_by_id(w, cfg.out_dir / "frames")
    texts = ocr_texts(fr.path, cfg)
    vals = [m.group(1) for t in texts for m in [re.fullmatch(r"Total:\s*(\d+)", t)] if m]
    return (vals == [expect]), texts, fr.path


def run_app(name, tasks, cfg, ax_first, verify_fn, limit=None, telemetry=""):
    if limit is not None:
        tasks = tasks[:limit]
    out = []
    # open app fresh
    prev = None
    try:
        prev = native.native_info().get("frontmost")
    except Exception:
        pass
    if name == "Calculator":
        native.osascript('tell application "Calculator" to quit')
        time.sleep(1.0)
        subprocess.run(["open", "-a", "Calculator"], capture_output=True, timeout=10)
        time.sleep(2.2)
        app_label = "Calculator"
    else:
        native.osascript('tell application "Safari" to quit')
        time.sleep(1.2)
        fixture = cfg.out_dir / "fixtures" / "e2e_counter.html"
        subprocess.run(["open", "-a", "Safari", str(fixture)], capture_output=True, timeout=10)
        time.sleep(2.8)
        app_label = "Safari"
    fr = _activate_and_capture(app_label, cfg, cfg.out_dir / "frames", wait_s=1.2)
    if fr is None:
        print(f"[{name}] ERR cannot capture window", flush=True)
        return out, prev, None
    wid = fr.meta.get("window_id")
    print(f"[{name}] window owner={fr.meta.get('owner')} name={fr.meta.get('name')} {fr.meta.get('ww')}x{fr.meta.get('wh')} wx={fr.meta.get('wx')} wy={fr.meta.get('wy')} id={wid}", flush=True)
    for tid, steps, expect in tasks:
        # Fresh session per independent task: keeps Qwen context small/bounded and avoids
        # cross-task history leakage (each task starts from a clean streaming session).
        sess = StreamingSession(cfg, mode="cascade", confirm_policy="auto_approve", source="window",
                                ax_first=ax_first, telemetry_path=telemetry)
        sess.window_id = wid
        steps_out = []
        err = None
        for ins in steps:
            try:
                rec = sess.step(ins, source="window", force=True)
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                steps_out.append({"instruction": ins, "error": err, "executed": False})
                break
            st = {k: rec.get(k) for k in ("instruction", "route", "executed", "simulated", "see_to_click_ms",
                                          "exec_ms", "click_point", "click_point_local", "target_text",
                                          "target_source", "ok", "error")}
            steps_out.append(st)
            time.sleep(0.2)
        time.sleep(0.5)
        ok = False
        texts = []
        fpath = None
        if err is None:
            ok, texts, fpath = verify_fn(wid, cfg, expect)
        executed_all = bool(steps_out) and all(s.get("executed") and not s.get("simulated") for s in steps_out)
        success = bool(ok and executed_all and err is None)
        out.append({"id": tid, "app": name, "expect": expect, "success": success,
                    "executed_all": executed_all, "error": err,
                    "display_texts": texts[:40], "verify_frame": fpath, "steps": steps_out})
        lat = [s.get("see_to_click_ms") for s in steps_out if isinstance(s.get("see_to_click_ms"), (int, float))]
        print(f"[{name}] {tid}: {'OK' if success else 'FAIL'} expect={expect} steps={len(steps_out)}/{len(steps)} "
              f"last_lat={lat[-1] if lat else None}ms texts={texts[:10]}", flush=True)
    return out, prev, wid


def main():
    cfg = load_config()
    out_dir = cfg.out_dir / "e2e_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    lim = os.environ.get("BENCH_LIMIT")
    limit = int(lim) if lim and lim.isdigit() else None
    t0 = time.time()
    calc, prev, calc_wid = run_app("Calculator", CALC_TASKS, cfg, True, verify_calc,
                                   limit=limit, telemetry=str(out_dir / "telemetry_calc.jsonl"))
    if calc_wid is not None:
        native.osascript('tell application "Calculator" to quit')
    saf, _, saf_wid = run_app("Safari", SAFARI_TASKS, cfg, False, verify_safari,
                              limit=limit, telemetry=str(out_dir / "telemetry_safari.jsonl"))
    if saf_wid is not None:
        native.osascript('tell application "Safari" to quit')
    if prev and prev not in ("Calculator", "Safari", "计算器", "Safari浏览器"):
        try:
            native.activate_app(prev)
        except Exception:
            pass
    results = calc + saf
    ok = sum(1 for r in results if r["success"])
    lat = sorted(float(s["see_to_click_ms"]) for r in results for s in r["steps"]
                 if isinstance(s.get("see_to_click_ms"), (int, float)))

    def pctl(p):
        if not lat:
            return None
        return round(lat[min(len(lat) - 1, int(p * len(lat)))], 1)

    by_app = {}
    by_route = {}
    for r in results:
        a = by_app.setdefault(r["app"], {"n": 0, "ok": 0})
        a["n"] += 1; a["ok"] += int(r["success"])
        for s in r["steps"]:
            rt = s.get("route") or "?"
            by_route[rt] = by_route.get(rt, 0) + 1
    summary = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "app": "real macOS apps (Calculator + Safari) via AX-first/OCR, real System Events clicks",
        "n_tasks": len(results), "n_success": ok,
        "success_pct": round(100.0 * ok / max(1, len(results)), 2),
        "n_steps": len(lat),
        "step_see_to_click_p50_ms": pctl(0.5),
        "step_see_to_click_p95_ms": pctl(0.95),
        "wall_s": round(time.time() - t0, 1),
        "by_app": by_app,
        "by_route": by_route,
        "tasks": results,
        "caveats": ("20-task benchmark (12 Calculator arithmetic on AX-first; 8 Safari local counter fixture on OCR SoM). "
                    "Per-step instructions given explicitly (not autonomous planning); short click instructions may use RuleSelector fast path (see by_route). Success = all steps real clicks + "
                    "OCR verification of actual app display state post-task. Local fixture is not a public benchmark; "
                    "single-machine self-reported. Calculator window has Chinese-localized AX labels."),
    }
    rp = cfg.out_dir / "real_mac_e2e_bench.json"
    json.dump(summary, open(rp, "w"), ensure_ascii=False, indent=1)
    print(f"WROTE {rp} success={ok}/{len(results)} success_pct={summary['success_pct']} "
          f"p50={summary['step_see_to_click_p50_ms']} p95={summary['step_see_to_click_p95_ms']} wall={summary['wall_s']}s", flush=True)
    if os.environ.get("BENCH_UPDATE_KPI") == "1":
        ls_dir = Path(SCR) / "local_scout"
        if ls_dir.is_dir():
            json.dump(summary, open(ls_dir / "real_mac_e2e_results.json", "w"), ensure_ascii=False, indent=1)
            print("updated local_scout/real_mac_e2e_results.json", flush=True)
    return 0 if ok == len(results) else (2 if results else 1)


if __name__ == "__main__":
    sys.exit(main())
