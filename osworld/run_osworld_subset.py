#!/usr/bin/env python3
"""Run an OSWorld v1 task subset on the Mac (UTM-QEMU ARM VM) end-to-end.

Pipeline per task:
    DesktopEnv(provider_name="utmqemu").reset(task_config)
      -> OSWorld setup (guest server HTTP API, files from HF ubuntu_osworld_file_cache)
      -> loop: agent.predict(instruction, obs) -> env.step(pyautogui action)   [max_steps]
      -> env.evaluate() (official OSWorld evaluator/metrics)
    results are written in OSWorld's layout so `show_result.py` can read them:
      <out>/<domain>/<task_id>/{traj.jsonl, step_*.png, result.txt}
      <out>/summary/results.json

Examples:
    .venv/bin/python adapter/run_osworld_subset.py --test-small --limit 2 --max-steps 8
    .venv/bin/python adapter/run_osworld_subset.py --tasks os/5ea617a3-0e86-4ba6-aab2-dac9aa2e8d57 --max-steps 10
    .venv/bin/python adapter/run_osworld_subset.py --test-small --agent none      # setup+evaluate only (smoke)
"""
from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.path.dirname(HERE)
REPO = os.environ.get("OSWORLD_REPO", os.path.join(SCRATCH, "repos", "OSWorld"))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("OSWORLD_RECORDING_UPDATE", "off")  # avoid guest server swap during pilot
os.environ.setdefault("OSWORLD_EVAL_ROOT", "<T7>/osworld_eval")

logger = logging.getLogger("osworld.subset")


def load_task(domain: str, task_id: str) -> dict:
    p = os.path.join(REPO, "evaluation_examples", "examples", domain, f"{task_id}.json")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def resolve_tasks(args) -> list[tuple[str, str]]:
    if args.tasks:
        out = []
        for t in args.tasks.split(","):
            d, i = t.strip().split("/", 1)
            out.append((d, i))
        return out
    if args.test_small:
        meta = json.load(open(os.path.join(REPO, "evaluation_examples", "test_small.json")))
    elif args.domain:
        meta = {args.domain: json.load(open(os.path.join(REPO, "evaluation_examples", "test_all.json")))[args.domain]}
    else:
        meta = json.load(open(os.path.join(REPO, "evaluation_examples", "test_all.json")))
    out = []
    for dom, ids in meta.items():
        if args.domain and dom != args.domain:
            continue
        for i in ids:
            out.append((dom, i))
    if args.limit:
        out = out[:args.limit]
    return out


def build_agent(args):
    if args.agent == "none":
        return None
    from skydive_agent import SkydiveOSWorldAgent
    # In AX mode the local AX resolver handles click(target); only keep a vision grounder if an
    # explicit grounder URL was given (do not silently fall back to the LAN 5070a Solfan server).
    use_grounder = (not args.no_grounder) and (bool(args.grounder_url) or args.observation != "ax")
    return SkydiveOSWorldAgent(
        planner_url=args.planner_url or None,
        planner_model=args.planner_model or None,
        grounder_url=args.grounder_url or None,
        grounder_mode=args.grounder_mode,
        observation=args.observation,
        max_tokens=args.planner_max_tokens,
        use_grounder=use_grounder,
        loop_guard=getattr(args, "loop_guard", False),
    )


def run_task(env, agent, domain: str, task_id: str, args, out_root: str) -> dict:
    task = load_task(domain, task_id)
    rd = os.path.join(out_root, domain, task_id)
    os.makedirs(rd, exist_ok=True)
    t_start = time.time()
    rec = {"domain": domain, "task_id": task_id, "instruction": task.get("instruction", ""),
           "steps": [], "result": 0.0, "error": None, "latency_s": None}
    try:
        t0 = time.time()
        obs = env.reset(task_config=task)
        rec["reset_s"] = round(time.time() - t0, 1)
        if args.settle > 0:
            time.sleep(args.settle)
            obs = env._get_obs()
        if args.agent == "none":
            # smoke mode: no actions, evaluate initial state (expected 0 unless task is already done)
            pass
        else:
            agent.reset(runtime_logger=logger, vm_ip=getattr(env, "vm_ip", None))
            done = False
            for step_idx in range(args.max_steps):
                response, actions = agent.predict(task["instruction"], obs)
                rec["steps"].append({"step": step_idx + 1, "response": (response or "")[:2000], "actions": actions})
                for action in actions:
                    ts = datetime.datetime.now().strftime("%Y%m%d@%H%M%S%f")
                    t_act = time.time()
                    obs, reward, done, info = env.step(action, args.pause)
                    if hasattr(agent, "note_result"):
                        try:
                            agent.note_result(reward=reward, done=done, info=info)
                        except Exception:
                            pass
                    if hasattr(agent, "last_note"):
                        rec["steps"][-1]["note"] = agent.last_note
                    rec["steps"][-1].setdefault("step_s", round(time.time() - t_act, 1))
                    shot = obs.get("screenshot") if isinstance(obs, dict) else None
                    if shot:
                        with open(os.path.join(rd, f"step_{step_idx + 1}_{ts}.png"), "wb") as f:
                            f.write(shot)
                    with open(os.path.join(rd, "traj.jsonl"), "a", encoding="utf-8") as f:
                        f.write(json.dumps({"step": step_idx + 1, "action": action, "response": response,
                                            "reward": reward, "done": done, "info": info}) + "\n")
                    if done:
                        break
                if done:
                    break
        if args.settle > 0:
            time.sleep(min(args.settle, 3))
        t0 = time.time()
        result = env.evaluate()
        rec["evaluate_s"] = round(time.time() - t0, 1)
        try:
            result = float(result)
        except Exception:
            result = 0.0
        rec["result"] = result
    except Exception as e:  # keep going with the next task; record the error
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc()[-3000:]
    rec["latency_s"] = round(time.time() - t_start, 1)
    if agent is not None and hasattr(agent, "guard_events"):
        try:
            rec["guard_events"] = list(agent.guard_events)
        except Exception:
            pass
    with open(os.path.join(rd, "result.txt"), "w", encoding="utf-8") as f:
        f.write(f"{rec['result']}\n")
    with open(os.path.join(rd, "task_record.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, ensure_ascii=False)
    with open(os.path.join(rd, "runtime.log"), "w", encoding="utf-8") as f:
        json.dump(rec, f)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", help="comma list domain/task_id")
    ap.add_argument("--test-small", action="store_true", help="use evaluation_examples/test_small.json (39 tasks)")
    ap.add_argument("--domain")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--agent", default="skydive", choices=["skydive", "none"])
    ap.add_argument("--max-steps", type=int, default=15)
    ap.add_argument("--pause", type=float, default=1.5, help="sleep after each action (DesktopEnv.step pause)")
    ap.add_argument("--settle", type=float, default=1.0, help="sleep after reset before first obs")
    ap.add_argument("--out", default=os.path.join(SCRATCH, "results", "pilot"))
    ap.add_argument("--model", default="skydive", help="model label for the show_result.py layout")
    ap.add_argument("--observation", default="ax", choices=["vision", "ax"],
                    help="ax = text-only AT-SPI control list (works with Basalt Qwen4); vision = screenshot to a VLM")
    ap.add_argument("--planner-url"), ap.add_argument("--planner-model")
    ap.add_argument("--planner-max-tokens", type=int, default=1500)
    ap.add_argument("--grounder-url"), ap.add_argument("--grounder-mode", default="gated")
    ap.add_argument("--no-grounder", action="store_true")
    ap.add_argument("--require-a11y-tree", action="store_true")
    ap.add_argument("--vm-mem-mb", type=int, default=4096, help="QEMU guest RAM in MB (Mac is memory-tight with Splash)")
    ap.add_argument("--vm-cpus", type=int, default=4)
    ap.add_argument("--no-revert", action="store_true", help="do not cold-reset the VM between tasks")
    ap.add_argument("--loop-guard", action="store_true",
                    help="fix2: execution-level loop detection + forced class switch + DONE gating")
    args = ap.parse_args()
    if args.observation == "ax":
        args.require_a11y_tree = True
    os.environ["OSWORLD_VM_MEM_MB"] = str(args.vm_mem_mb)
    os.environ["OSWORLD_VM_CPUS"] = str(args.vm_cpus)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    tasks = resolve_tasks(args)
    out_root = args.out
    obs_label = "screenshot" if args.observation == "vision" else args.observation
    # OSWorld show_result.py expects <result_dir>/<action_space>/<observation_type>/<model>/<domain>/<id>/result.txt
    task_root = os.path.join(out_root, "pyautogui", obs_label, args.model)
    os.makedirs(os.path.join(out_root, "summary"), exist_ok=True)
    os.makedirs(task_root, exist_ok=True)
    logger.info("Tasks: %d -> %s", len(tasks), task_root)
    logger.info("score with: (cd %s && python show_result.py --result_dir %s --action_space pyautogui "
                "--observation_type %s --model %s --detailed)", REPO, out_root, obs_label, args.model)

    from desktop_env.desktop_env import DesktopEnv
    cache_dir = os.path.join(os.environ["OSWORLD_EVAL_ROOT"], "cache")
    t0 = time.time()
    env = DesktopEnv(provider_name="utmqemu", path_to_vm=os.environ.get("OSWORLD_ARM_VM_PATH", "ubuntu-arm"),
                     action_space="pyautogui", headless=True, require_a11y_tree=args.require_a11y_tree,
                     client_password=os.environ.get("OSWORLD_CLIENT_PASSWORD", "password"), cache_dir=cache_dir)
    logger.info("DesktopEnv ready in %.1fs (vm_ip=%s server_port=%s)", time.time() - t0, env.vm_ip, env.server_port)
    agent = build_agent(args)

    records = []
    try:
        for k, (domain, task_id) in enumerate(tasks, 1):
            if k > 1 and args.no_revert:
                env.is_environment_used = False
            logger.info("[%d/%d] %s/%s", k, len(tasks), domain, task_id)
            rec = run_task(env, agent, domain, task_id, args, task_root)
            records.append(rec)
            logger.info("[%d/%d] %s/%s result=%.2f steps=%d latency=%.0fs err=%s", k, len(tasks), domain, task_id,
                        rec["result"], len(rec["steps"]), rec["latency_s"], rec["error"])
    finally:
        try:
            env.close()
        except Exception as e:
            logger.warning("close failed: %s", e)
        summary = {"records": records, "n": len(records),
                   "success": sum(1 for r in records if r["result"] >= 1.0),
                   "score_mean": (sum(r["result"] for r in records) / len(records)) if records else 0.0,
                   "errors": sum(1 for r in records if r["error"])}
        with open(os.path.join(out_root, "summary", "results.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        logger.info("SUMMARY success=%d/%d mean=%.3f errors=%d", summary["success"], summary["n"],
                    summary["score_mean"], summary["errors"])
    return 0


if __name__ == "__main__":
    sys.exit(main())