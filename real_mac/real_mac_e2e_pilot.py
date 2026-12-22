#!/usr/bin/env python3
"""Real macOS multi-step E2E pilot: Calculator via real window capture/AX-first, Qwen/Rule picker, real System Events clicks.

Tasks are short arithmetic sequences executed step-by-step on the real Calculator app; success =
final displayed value verified by OCR of the real window. Records per-step latencies and writes
pipeline/results/real_mac_e2e_pilot.json + local_scout/real_mac_e2e_results.json (KPI input).

Run: cd pipeline && PYTHONPATH=src .venv/bin/python real_mac_e2e_pilot.py
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from skydive_pipeline.config import load_config
from skydive_pipeline.session import StreamingSession
from skydive_pipeline import native
from skydive_pipeline.bench import _activate_and_capture

PIPELINE_DIR = Path(__file__).resolve().parent
SCR = Path(os.environ.get("SKYDIVE_SCRATCH", PIPELINE_DIR.parent))
TASKS = [
    {"name": "calc_7x8", "steps": ["点击全部清除", "点击 7", "点击 乘", "点击 8", "点击 等于"], "expect": "56"},
    {"name": "calc_9plus6", "steps": ["点击全部清除", "点击 9", "点击 加", "点击 6", "点击 等于"], "expect": "15"},
]


def main():
    cfg = load_config()
    out_dir = cfg.out_dir / "e2e_pilot"
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_dir = cfg.out_dir / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "telemetry.jsonl").unlink(missing_ok=True)
    try:
        prev = native.native_info().get("frontmost")
    except Exception:
        prev = None
    native.osascript('tell application "Calculator" to quit')
    time.sleep(1.0)
    subprocess.run(["open", "-a", "Calculator"], capture_output=True, timeout=10)
    time.sleep(2.2)
    fr = _activate_and_capture("Calculator", cfg, frame_dir, wait_s=1.5)
    if fr is None:
        print("ERR: cannot capture Calculator window"); return 1
    wid = fr.meta.get("window_id")
    print("window:", fr.meta.get("owner"), fr.meta.get("name"), fr.meta.get("ww"), fr.meta.get("wh"), "id", wid, flush=True)
    sess = StreamingSession(cfg, mode="cascade", confirm_policy="auto_approve", source="window",
                            ax_first=True, telemetry_path=out_dir / "telemetry.jsonl")
    sess.window_id = wid
    results = []
    all_lat = []
    for task in TASKS:
        steps_out = []
        for ins in task["steps"]:
            native.activate_app("Calculator")
            time.sleep(0.2)
            try:
                rec = sess.step(ins, source="window", force=True)
            except Exception as e:
                steps_out.append({"instruction": ins, "error": f"{type(e).__name__}: {e}", "executed": False})
                print(f"[{task['name']}] {ins!r}: ERROR {type(e).__name__}: {e}", flush=True)
                break
            st = {k: rec.get(k) for k in ("instruction", "route", "executed", "simulated", "see_to_click_ms",
                                          "exec_ms", "click_point", "click_point_local", "target_text",
                                          "target_source", "ok", "error")}
            st["selected"] = (rec.get("selected") or {}).get("text") if isinstance(rec.get("selected"), dict) else rec.get("target_text")
            steps_out.append(st)
            if isinstance(rec.get("see_to_click_ms"), (int, float)):
                all_lat.append(float(rec["see_to_click_ms"]))
            print(f"[{task['name']}] {ins!r}: executed={rec.get('executed')} simulated={rec.get('simulated')} "
                  f"target={st.get('target_text')} ms={rec.get('see_to_click_ms')} route={rec.get('route')}", flush=True)
            time.sleep(0.25)
        time.sleep(0.5)
        fr2 = _activate_and_capture("Calculator", cfg, frame_dir, wait_s=0.8)
        texts = []
        if fr2 is not None:
            ocr = native.ocr_file(fr2.path, maxdim=cfg.ocr_maxdim, lang=cfg.ocr_lang)
            texts = [str(it.get("text", "")).strip() for it in ocr.get("items", [])]
        norm = [t.strip().replace(",", "").rstrip(".") for t in texts]
        success = any(t == task["expect"] for t in norm)
        results.append({"name": task["name"], "steps": steps_out, "expect": task["expect"], "success": success,
                        "display_texts": texts[:30]})
        print(f"[{task['name']}] expect={task['expect']} success={success} texts={texts[:15]}", flush=True)
    # cleanup
    native.osascript('tell application "Calculator" to quit')
    if prev and prev != "Calculator":
        try:
            native.osascript(f'tell application "{prev}" to activate')
        except Exception:
            pass
    ok = sum(1 for r in results if r["success"])
    all_lat.sort()

    def pctl(p):
        if not all_lat:
            return None
        return round(all_lat[min(len(all_lat) - 1, int(p * len(all_lat)))], 1)

    summary = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "app": "Calculator (real macOS app; System Events real clicks on AX-first elements)",
        "n_tasks": len(results), "n_success": ok,
        "success_pct": round(100.0 * ok / max(1, len(results)), 2),
        "n_steps": len(all_lat),
        "step_see_to_click_p50_ms": pctl(0.5), "step_see_to_click_p95_ms": pctl(0.95),
        "tasks": results,
        "caveats": "pilot n=2 scripted arithmetic tasks (10 real clicks); per-step instruction given explicitly, not autonomous multi-step planning; element source is AX-first (accessibility tree) with Qwen/Rule picker; real clicks via System Events; not yet an OCR-only/retry-recovery benchmark; small n -> KPI applies n/20 sample-size discount",
    }
    rp = cfg.out_dir / "real_mac_e2e_pilot.json"
    json.dump(summary, open(rp, "w"), ensure_ascii=False, indent=1)
    ls_dir = Path(SCR) / "local_scout"
    if ls_dir.is_dir():
        json.dump(summary, open(ls_dir / "real_mac_e2e_results.json", "w"), ensure_ascii=False, indent=1)
    print("WROTE", rp, "success", ok, "/", len(results), flush=True)
    return 0 if ok == len(results) else 2


if __name__ == "__main__":
    sys.exit(main())