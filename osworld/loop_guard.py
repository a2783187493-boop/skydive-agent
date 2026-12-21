#!/usr/bin/env python3
"""Execution-level loop detector for OSWorld fix2 (CANDID-style, 0 extra GPU).

Pure logic: consumes per-step observations (screenshots) + executed commands and reports
high-confidence loops at every step BEFORE the planner chooses the next action.

Detectors (firing uses only completed actions 1..n and their observed screen effects):
  ALT2  screen state alternates A,B,A,B in the last 4 observations (mad < 0.5 on 96x54 gray)
  R3    strict 2-cycle: last 4 raw execs are ABAB (A != B, neither WAIT/DONE)
  R4    WAIT stuck: >= 3 consecutive WAIT
  R2s   CANDID click cluster: in last w=5 steps >=3 click-family points in one tau=80px cluster,
        and every clustered click produced a static screen (frac < 0.01)
  R1c3  repeated action run (click within tau=80 / identical non-click) with run>=3 for clicks
        (>=2 for non-click) AND all effects in the run static

Primary intervention combo (pre-registered in OSWORLD_SMALL39_FIX2_PREREG.md):
  ALT2 | R3 | R4 | R2s | R1c3
All fired detectors are reported each step (for the audit log).

Effect timing (live): effect(step t) = diff(obs_before_action_t, obs_before_action_{t+1}).
"""
from __future__ import annotations

import io
import math
import re
from collections import Counter

import numpy as np
from PIL import Image

CLICK_KINDS = ("click", "double_click", "right_click")
TAU = 80.0
STATIC_FRAC = 0.01
ALT2_MAD = 0.5
GUARD_SIZE = (96, 54)


def frame_vec(png: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(png)).convert("L").resize(GUARD_SIZE, Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.float32)


def diff_vec(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    d = np.abs(a - b)
    return float(d.mean()), float((d > 12).mean())


def state_eq(a: np.ndarray, b: np.ndarray) -> bool:
    return float(np.abs(a - b).mean()) < ALT2_MAD


def parse_exec(execs) -> tuple:
    """Canonical parsed form of a step's pyautogui command list."""
    sigs = []
    for e in execs or []:
        if not isinstance(e, str):
            continue
        if e == "DONE":
            return ("done",)
        if e == "WAIT":
            sigs.append(("wait",))
            continue
        if e.startswith("time.sleep"):
            continue
        m = re.match(r"pyautogui\.(\w+)\((.*)\)\s*$", e)
        if m:
            fn, inside = m.group(1), m.group(2)
            if fn in ("click", "doubleClick", "rightClick", "tripleClick"):
                nums = re.findall(r"-?\d+(?:\.\d+)?", inside)
                if len(nums) >= 2:
                    sigs.append(("click", float(nums[0]), float(nums[1])))
                    continue
            if fn == "press":
                sigs.append(("key", inside.strip()))
                continue
            if fn == "hotkey":
                sigs.append(("hotkey", inside.strip()))
                continue
            if fn == "write":
                sigs.append(("type", inside[:60]))
                continue
            if fn == "scroll":
                sigs.append(("scroll", inside.strip()))
                continue
            if fn in ("moveTo", "dragTo"):
                sigs.append(("drag", inside[:60]))
                continue
            sigs.append((fn, inside[:60]))
            continue
        sigs.append(("cmd", e[:60]))
    if not sigs:
        return ("none",)
    return sigs[0] if len(sigs) == 1 else ("batch",) + tuple(sigs)


def raw_sig(execs) -> str:
    """Exact command signature for R3 (WAIT / DONE / joined commands)."""
    parts = [e for e in (execs or []) if isinstance(e, str)]
    if not parts:
        return "NONE"
    if "DONE" in parts:
        return "DONE"
    if "WAIT" in parts:
        return "WAIT"
    return ";".join(parts)


def act_class(parsed: tuple) -> str:
    k = parsed[0] if parsed else "none"
    if k in CLICK_KINDS or k == "click":
        return "click"
    if k == "hotkey":
        return "key"
    return k


def close(a: tuple, b: tuple, tau: float = TAU) -> bool:
    if a and b and a[0] == "click" and b[0] == "click":
        return math.dist(a[1:3], b[1:3]) <= tau
    return a == b


class LoopGuard:
    def __init__(self, wait_n: int = 3, cluster_w: int = 5, cluster_k: int = 3, tau: float = TAU):
        self.wait_n = wait_n
        self.cluster_w = cluster_w
        self.cluster_k = cluster_k
        self.tau = tau
        self.frames: list[np.ndarray] = []      # obs before action 1, after action 1, ...
        self.effects: dict[int, tuple[float, float]] = {}  # step (1-indexed) -> (mad, frac)

    # -- ingestion -----------------------------------------------------------
    def observe(self, png: bytes | None, step: int | None = None):
        """Call at the start of each predict() with the current observation.

        The effect computed is that of the action just completed; by default it is labelled
        len(frames)-1, which matches live use (frames[0] = reset obs before action 1).
        Offline replays without a reset frame can pass an explicit step label.
        """
        if not png:
            return
        try:
            v = frame_vec(png)
        except Exception:
            return
        self.frames.append(v)
        if len(self.frames) >= 2:
            t = step if step is not None else len(self.frames) - 1
            self.effects[t] = diff_vec(self.frames[-2], self.frames[-1])

    def set_effect(self, step: int, an: np.ndarray, bn: np.ndarray):
        self.effects[step] = diff_vec(an, bn)

    # -- detectors -----------------------------------------------------------
    def _static(self, step: int) -> bool:
        e = self.effects.get(step)
        return e is not None and e[1] < STATIC_FRAC

    def _known_effect(self, step: int) -> tuple[float, float] | None:
        return self.effects.get(step)

    def alt2(self, states: list[np.ndarray]) -> int | None:
        if len(states) < 4:
            return None
        a, b, c, d = states[-4], states[-3], states[-2], states[-1]
        if state_eq(a, c) and state_eq(b, d) and not state_eq(a, b):
            return len(states)
        return None

    def r3(self, raws: list[str]) -> int | None:
        if len(raws) < 4:
            return None
        w = raws[-4:]
        if w[0] == w[2] and w[1] == w[3] and w[0] != w[1] and w[0] not in ("WAIT", "DONE"):
            return len(raws)
        return None

    def r4(self, parsed: list[tuple]) -> int | None:
        run = 0
        for x in parsed:
            run = run + 1 if x and x[0] == "wait" else 0
            if run >= self.wait_n:
                return len(parsed)
        return None

    def r2s(self, parsed: list[tuple]) -> int | None:
        n = len(parsed)
        for end in range(1, n + 1):
            lo = max(1, end + 1 - self.cluster_w)
            pts = [(s, parsed[s - 1]) for s in range(lo, end + 1) if parsed[s - 1] and parsed[s - 1][0] == "click"]
            if len(pts) < self.cluster_k:
                continue
            par = list(range(len(pts)))

            def f(x):
                while par[x] != x:
                    par[x] = par[par[x]]
                    x = par[x]
                return x

            for p in range(len(pts)):
                for q in range(p + 1, len(pts)):
                    if math.dist(pts[p][1][1:3], pts[q][1][1:3]) <= self.tau:
                        rp, rq = f(p), f(q)
                        if rp != rq:
                            par[rp] = rq
            groups: dict[int, list[int]] = {}
            for x in range(len(pts)):
                groups.setdefault(f(x), []).append(pts[x][0])
            for steps in groups.values():
                if len(steps) >= self.cluster_k and all(self._static(s) for s in steps):
                    return end
        return None

    def r1c3(self, parsed: list[tuple]) -> int | None:
        n = len(parsed)
        if not n:
            return None
        k = 1
        j = n - 1
        while j >= 1 and close(parsed[j - 1], parsed[n - 1], self.tau):
            k += 1
            j -= 1
        last = parsed[n - 1]
        if last and last[0] == "done":
            return None
        need = 3 if (last and last[0] == "click") else 2
        if k >= need:
            steps = list(range(n - k + 1, n + 1))
            if all(self._static(s) for s in steps):
                return n
        return None

    def check(self, history: list[dict]) -> dict:
        """Run all detectors on completed history (history[i] = step i+1). Returns fire summary."""
        parsed = [parse_exec(h.get("exec")) for h in history]
        raws = [raw_sig(h.get("exec")) for h in history]
        # states: use observations only up to the state before the next action (len(frames))
        states = self.frames
        fires = {}
        a = self.alt2(states)
        if a is not None:
            fires["ALT2"] = a
        r3 = self.r3(raws)
        if r3 is not None:
            fires["R3"] = r3
        r4 = self.r4(parsed)
        if r4 is not None:
            fires["R4"] = r4
        r2 = self.r2s(parsed)
        if r2 is not None:
            fires["R2s"] = r2
        r1 = self.r1c3(parsed)
        if r1 is not None:
            fires["R1c3"] = r1
        last = parsed[-1] if parsed else ("none",)
        cls = act_class(last)
        return {
            "fired": sorted(fires),
            "steps": fires,
            "n_hist": len(history),
            "last_class": cls,
            "last_exec": history[-1].get("exec") if history else [],
            "last_raw": raws[-1] if raws else "",
        }


# ---- candidate filtering & fallback (used by SkydiveOSWorldAgent) -------------
def _click_xy(act: dict):
    if act.get("action") in ("click", "double_click", "right_click"):
        x, y = act.get("x"), act.get("y")
        if x is not None and y is not None:
            try:
                return float(x), float(y)
            except Exception:
                return None
    return None


def candidate_ok(cand: dict, recent_acts: list[dict], recent_parsed: list[tuple],
                 last_class: str, tau: float = TAU) -> bool:
    """A recovery candidate must switch class and not repeat recent actions / coordinates."""
    cls = act_class(parse_action_dict(cand))
    if cls == "done":
        return False
    if cls == last_class:
        return False
    cxy = _click_xy(cand)
    if cxy is not None:
        for p in recent_parsed[-2:]:
            if p and p[0] == "click" and math.dist(cxy, p[1:3]) <= tau:
                return False
    for ra in recent_acts[-2:]:
        if act_sig(cand) == act_sig(ra):
            return False
    return True


def parse_action_dict(act: dict) -> tuple:
    a = act.get("action")
    if a in ("click", "double_click", "right_click"):
        x, y = act.get("x"), act.get("y")
        if x is not None and y is not None:
            return ("click", float(x), float(y))
        return ("click", -1.0, -1.0)
    if a == "key":
        return ("key", str(act.get("keys") or act.get("key") or ""))
    if a == "type":
        return ("type", str(act.get("text", ""))[:60])
    if a == "scroll":
        return ("scroll", str(act.get("direction", "down")), act.get("amount", 3))
    if a == "drag":
        return ("drag", str(act.get("from_x")), str(act.get("from_y")), str(act.get("to_x")), str(act.get("to_y")))
    if a == "wait":
        return ("wait", act.get("seconds"))
    if a == "done":
        return ("done",)
    if a == "batch":
        return ("batch",)
    return (str(a),)


def act_sig(act: dict) -> str:
    return repr(parse_action_dict(act))


def fallback_action(last_class: str, screen_w: int, screen_h: int) -> dict:
    """Deterministic class switch when no sampled candidate survives filtering."""
    if last_class == "click":
        return {"action": "key", "keys": "esc"}
    if last_class == "key":
        return {"action": "scroll", "direction": "down", "amount": 1}
    if last_class == "wait":
        return {"action": "key", "keys": "esc"}
    if last_class == "scroll":
        return {"action": "key", "keys": "esc"}
    return {"action": "key", "keys": "esc"}