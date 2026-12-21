"""Model clients (local Qwen4 planner, LAN Solfan grounder, oracle grounder) and action parsing."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, "cache", "grounder")

QWEN4_URL = "http://127.0.0.1:8080/v1/chat/completions"
QWEN4_MODEL = "qwen4-35b-a3b"
QWEN4_ENV = os.path.expanduser("~/tools/qwen4.env")

SOLFAN_URL = "http://<lan-ip>:8790/ground"
UIVENUS_URL = "http://<lan-ip>:8791/ground"


def load_qwen4_key() -> str:
    key = os.environ.get("QWEN4_API_KEY", "")
    if key:
        return key
    try:
        for line in open(QWEN4_ENV):
            if line.startswith("QWEN4_API_KEY="):
                return line.split("=", 1)[1].strip()
    except Exception:
        pass
    return ""


# ------------------------------------------------------------------ LLM client
# Strict json_schema for the planner's single action object (Round 4 budget pack).
# Basalt enforces response_format json_schema inside the engine (`grammar` default on); Splash
# also accepts response_format (llama.cpp-style).  Every legal action the executor understands is
# representable: click / double_click (target or x,y), type(text), key(keys), scroll(direction,
# amount), drag(from/to coords or targets), wait, done(summary).
ACTION_JSON_SCHEMA = {
    "name": "gui_action",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "action": {"type": "string",
                       "enum": ["click", "double_click", "type", "key", "scroll", "drag", "wait", "done"]},
            "target": {"type": "string",
                       "description": 'the control to click, copied from the screen list, e.g. button "Save"'},
            "x": {"type": "integer"},
            "y": {"type": "integer"},
            "text": {"type": "string"},
            "keys": {"type": "string"},
            "direction": {"type": "string", "enum": ["up", "down"]},
            "amount": {"type": "integer"},
            "from": {"type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                     "required": ["x", "y"], "additionalProperties": False},
            "to": {"type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                   "required": ["x", "y"], "additionalProperties": False},
            "from_target": {"type": "string"},
            "to_target": {"type": "string"},
            "summary": {"type": "string"},
        },
        "required": ["action"],
        "additionalProperties": False,
    },
}
ACTION_RESPONSE_FORMAT = {"type": "json_schema", "json_schema": ACTION_JSON_SCHEMA}


def _complete_json_dict(text: str) -> Optional[dict]:
    """If `text` starts with a complete, balanced JSON object containing an 'action'-like key, return it."""
    t = (text or "").lstrip()
    if not t.startswith("{"):
        return None
    depth = 0
    in_str = False
    esc = False
    for j, c in enumerate(t):
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        o = json.loads(t[:j + 1])
                    except Exception:
                        return None
                    if isinstance(o, dict) and any(k in o for k in ("action", "act", "type", "name")):
                        return o
                    return None
    return None


class Qwen4Client:
    """OpenAI-compatible client for the local Qwen4-35B-A3B server (127.0.0.1:8080) or a Basalt tunnel."""

    def __init__(self, url: str = QWEN4_URL, model: str = QWEN4_MODEL, timeout: float = 600.0,
                 api_key: Optional[str] = None):
        self.url = url
        self.model = model
        self.timeout = timeout
        self.api_key = api_key if api_key is not None else load_qwen4_key()
        self.session = requests.Session()

    def chat(self, messages: list, reasoning_effort: str = "none", max_tokens: int = 160,
             temperature: float = 0.0, response_format: Optional[dict] = None,
             session_id: Optional[str] = None, stream: bool = False,
             stream_early_stop: bool = True, extra_payload: Optional[dict] = None) -> dict:
        """Return {content, reasoning, latency_ms, usage, finish_reason, metrics, timings, error, attempts}.

        Round-4 budget options (all optional; None/False reproduces the pre-Round-4 behaviour):
          response_format    strict json_schema (ACTION_RESPONSE_FORMAT)
          session_id         sent as `x-session-id` (Basalt slot affinity / prefix-cache reuse)
          stream             SSE streaming; with stream_early_stop a complete JSON action closes the
                             stream as soon as any token beyond the object arrives (grammar output
                             usually stops at `}` so this is a no-op there; it reaps rambling replies)
          extra_payload      extra top-level request fields, e.g. {"enable_thinking": False}
                             (OSWorld-V2 Qwen agent extra_body pattern; swallowed if unsupported)
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if reasoning_effort and reasoning_effort != "default":
            payload["reasoning_effort"] = reasoning_effort
        if response_format:
            payload["response_format"] = response_format
        if extra_payload:
            payload.update(extra_payload)
        if stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if session_id:
            headers["x-session-id"] = str(session_id)
        last_err = None
        for attempt in range(1, 4):
            t0 = time.time()
            try:
                r = self.session.post(self.url, headers=headers, json=payload, timeout=self.timeout,
                                      stream=bool(stream))
                if stream:
                    if r.status_code != 200:
                        last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                        r.close()
                        time.sleep(0.6 * attempt)
                        continue
                    ctype = (r.headers.get("content-type") or "").lower()
                    if "event-stream" not in ctype:
                        # (fall through below to the plain-JSON branch if the server ignored stream=True)
                        # server ignored stream=True and returned a plain JSON body
                        d = r.json()
                        r.close()
                        msg = d["choices"][0]["message"]
                        return {
                            "content": msg.get("content"),
                            "reasoning": msg.get("reasoning_content") or msg.get("reasoning"),
                            "latency_ms": int(round((time.time() - t0) * 1000)),
                            "usage": d.get("usage", {}),
                            "finish_reason": d["choices"][0].get("finish_reason"),
                            "metrics": d.get("metrics") or {},
                            "timings": d.get("timings") or {},
                            "error": None, "attempts": attempt, "streamed": False, "early_stopped": False,
                        }
                    # SSE is UTF-8; requests would otherwise fall back to ISO-8859-1 (no charset in the
                    # Content-Type header), which mangles non-ASCII targets like button "×" into "Ã—".
                    r.encoding = "utf-8"
                    parts: list = []
                    reasoning_parts: list = []
                    usage = {}
                    metrics = {}
                    timings = {}
                    finish_reason = None
                    early_stopped = False
                    complete_seen = False
                    ttft_ms = None
                    content = ""
                    for raw_line in r.iter_lines(decode_unicode=True):
                        if not raw_line:
                            continue
                        if not raw_line.startswith("data:"):
                            continue
                        data = raw_line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            j = json.loads(data)
                        except Exception:
                            continue
                        if j.get("usage"):
                            usage = j["usage"]
                        if j.get("metrics"):
                            metrics = j["metrics"]
                        if j.get("timings"):
                            timings = j["timings"]
                        ch = (j.get("choices") or [{}])[0] or {}
                        delta = ch.get("delta") or {}
                        if delta.get("content"):
                            if ttft_ms is None:
                                ttft_ms = int(round((time.time() - t0) * 1000))
                            parts.append(delta["content"])
                            content = "".join(parts)
                            if complete_seen:
                                # tokens beyond a complete action object -> no need to wait for the tail
                                if stream_early_stop:
                                    early_stopped = True
                                    break
                            elif _complete_json_dict(content) is not None:
                                complete_seen = True
                        if delta.get("reasoning_content") or delta.get("reasoning"):
                            reasoning_parts.append(delta.get("reasoning_content") or delta.get("reasoning"))
                        if ch.get("finish_reason"):
                            finish_reason = ch.get("finish_reason")
                    try:
                        r.close()
                    except Exception:
                        pass
                    dt = int(round((time.time() - t0) * 1000))
                    if ttft_ms is not None and not metrics:
                        metrics = {"request_latency": {"ttft_ms": ttft_ms}}
                        if "request_latency" not in metrics:  # pragma: no cover
                            pass
                    if ttft_ms is not None and "request_latency" in metrics:
                        metrics["request_latency"].setdefault("ttft_ms", ttft_ms)
                    return {
                        "content": content,
                        "reasoning": "".join(reasoning_parts) or None,
                        "latency_ms": dt,
                        "usage": usage or {},
                        "finish_reason": finish_reason or ("early_stop" if early_stopped else None),
                        "metrics": metrics,
                        "timings": timings,
                        "error": None, "attempts": attempt, "streamed": True, "early_stopped": early_stopped,
                    }
                r = self.session.post(self.url, headers=headers, json=payload, timeout=self.timeout)
                dt = int(round((time.time() - t0) * 1000))
                if r.status_code != 200:
                    last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                    time.sleep(0.6 * attempt)
                    continue
                d = r.json()
                msg = d["choices"][0]["message"]
                content = msg.get("content")
                reasoning = msg.get("reasoning_content") or msg.get("reasoning")
                return {
                    "content": content,
                    "reasoning": reasoning,
                    "latency_ms": dt,
                    "usage": d.get("usage", {}),
                    "finish_reason": d["choices"][0].get("finish_reason"),
                    "metrics": d.get("metrics") or {},
                    "timings": d.get("timings") or {},
                    "error": None,
                    "attempts": attempt,
                }
            except Exception as e:  # network / timeout / json
                dt = int(round((time.time() - t0) * 1000))
                last_err = f"{type(e).__name__}: {e}"
                time.sleep(0.6 * attempt)
        return {"content": None, "reasoning": None, "latency_ms": 0, "usage": {}, "finish_reason": None,
                "metrics": {}, "timings": {}, "error": last_err, "attempts": 3}


# ------------------------------------------------------------------ grounder clients
@dataclass
class GroundResult:
    x: Optional[int]
    y: Optional[int]
    ok: bool
    ms: int
    cached: bool = False
    raw: Optional[dict] = None
    error: Optional[str] = None


class SolfanGrounder:
    """Client for the LAN Solfan grounder HTTP server (POST /ground), with disk cache."""

    def __init__(self, url: str = SOLFAN_URL, mode: str = "gated", cache: bool = True, timeout: float = 90.0):
        self.url = url
        self.mode = mode
        self.timeout = timeout
        self.api_key = load_qwen4_key()
        self._tls = threading.local()
        self._lock = threading.Lock()
        self.use_cache = cache
        if cache:
            os.makedirs(CACHE_DIR, exist_ok=True)

    @property
    def session(self):
        s = getattr(self._tls, "session", None)
        if s is None:
            s = requests.Session()
            self._tls.session = s
        return s

    def _cache_path(self, png: bytes, target: str) -> str:
        h = hashlib.sha256()
        h.update(self.url.encode())
        h.update(b"|")
        h.update(self.mode.encode())
        h.update(b"|")
        h.update(target.encode("utf-8"))
        h.update(b"|")
        h.update(png)
        return os.path.join(CACHE_DIR, h.hexdigest()[:32] + ".json")

    def ground(self, png: bytes, target: str) -> GroundResult:
        path = self._cache_path(png, target) if self.use_cache else None
        if path and os.path.exists(path):
            try:
                d = json.load(open(path))
                return GroundResult(x=d["x"], y=d["y"], ok=True, ms=0, cached=True, raw=d)
            except Exception:
                pass
        payload = {"image_b64": base64.b64encode(png).decode(), "instruction": target, "mode": self.mode}
        t0 = time.time()
        last_err = None
        for attempt in range(1, 3):
            try:
                r = self.session.post(self.url, json=payload, timeout=self.timeout)
                dt = int(round((time.time() - t0) * 1000))
                if r.status_code != 200:
                    last_err = f"HTTP {r.status_code}: {r.text[:160]}"
                    continue
                d = r.json()
                x, y = d.get("x"), d.get("y")
                if x is None or y is None:
                    return GroundResult(x=None, y=None, ok=False, ms=dt, raw=d, error="no x/y in response")
                res = {"x": int(x), "y": int(y), "ms": d.get("ms"), "lp1": d.get("lp1"), "zoomed": d.get("zoomed")}
                if path:
                    with self._lock:
                        try:
                            tmp = f"{path}.{threading.get_ident()}.tmp"
                            with open(tmp, "w") as f:
                                json.dump(res, f)
                            os.replace(tmp, path)
                        except Exception:
                            pass
                return GroundResult(x=int(x), y=int(y), ok=True, ms=dt, raw=d)
            except Exception as e:
                dt = int(round((time.time() - t0) * 1000))
                last_err = f"{type(e).__name__}: {e}"
        return GroundResult(x=None, y=None, ok=False, ms=int(round((time.time() - t0) * 1000)), error=last_err)


class OracleGrounder:
    """Ablation: resolves the planner's target string to a widget by text matching (no vision),
    then clicks its centre.  Isolates planner errors from perception errors."""

    ROLE_HINTS = {
        "button": {"button"}, "tab": {"button"}, "click": {"button"},
        "field": {"textfield"}, "textbox": {"textfield"}, "input": {"textfield"}, "text": {"textfield"},
        "toggle": {"toggle"}, "switch": {"toggle"},
        "radio": {"radio"}, "checkbox": {"checkbox"}, "check": {"checkbox"}, "box": {"checkbox"},
        "dropdown": {"dropdown"}, "menu": {"dropdown", "option"}, "select": {"dropdown"},
        "option": {"option", "radio"},
        "row": {"button"}, "note": {"button"},
    }
    STOP = {"the", "a", "an", "on", "in", "of", "for", "to", "at", "with", "and", "or", "button", "field",
            "text", "row", "option", "box", "menu", "dialog", "current", "app", "tab", "click", "it", "is",
            "labeled", "named", "titled", "called", "this", "that", "value", "which", "should", "be", "me"}

    @staticmethod
    def _tokens(s: str):
        return re.findall(r"[a-z0-9]+|[=+\-−×÷]", s.lower())

    def ground(self, png: bytes, target: str, env) -> GroundResult:
        t0 = time.time()
        widgets = [w for w in env.layout() if w.act and w.role not in ("text", "row", "display")]
        if not widgets:
            return GroundResult(None, None, False, 0, error="no clickable widgets")
        ttoks = self._tokens(target)
        tset = set(ttoks)
        quoted = [q.lower() for q in re.findall(r"['\"]([^'\"]+)['\"]", target)]
        role_want = set()
        for tok in ttoks:
            role_want |= self.ROLE_HINTS.get(tok, set())
        if not role_want and ("click" in tset or not any(k in tset for k in ("type", "toggle"))):
            role_want = {"button"}
        scored = []
        for idx, w in enumerate(widgets):
            wtext = " ".join([w.label, w.ax, w.wid]).lower()
            wtoks = set(self._tokens(wtext))
            score = 0.0
            # role match
            if w.role in role_want:
                score += 2.0
            elif role_want:
                score -= 1.0
            # token overlap with content words
            content = [t for t in ttoks if t not in self.STOP] or ttoks
            for t in content:
                if t in wtoks:
                    score += 2.5
                elif t in wtext:
                    score += 1.0
            # quoted strings must match (strong signal)
            for q in quoted:
                qt = [t for t in self._tokens(q) if t not in self.STOP]
                if not qt:
                    continue
                hit = sum(1 for t in qt if t in wtoks or t in wtext)
                score += 3.0 * hit / len(qt)
                if hit < len(qt):
                    score -= 2.0
            # exact label mention (e.g. 'Save', 'Express')
            lab = w.label.lower()
            if lab and lab in target.lower() and (len(lab) > 1 or not lab.isalnum()):
                score += 2.0
            # prefer the dialog's own widgets when a dialog is open (layout already modal)
            scored.append((score, idx, w))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        best = scored[0]
        if best[0] <= 0.5:
            return GroundResult(None, None, False, int((time.time() - t0) * 1000), error=f"no good match (best={best[2].ax!r} score={best[0]:.1f})")
        x, y = best[2].center()
        raw = {"widget": best[2].wid, "score": round(best[0], 2), "ax": best[2].ax}
        return GroundResult(x=x, y=y, ok=True, ms=int((time.time() - t0) * 1000), raw=raw)


# ------------------------------------------------------------------ target <-> widget heuristic
_STOP_TOKENS = {"the", "a", "an", "on", "in", "of", "for", "to", "at", "with", "and", "or", "button", "field",
                "text", "row", "option", "box", "menu", "dialog", "current", "app", "tab", "click", "it", "is",
                "labeled", "named", "titled", "called", "this", "that", "value", "which", "should", "be", "me",
                "list", "note", "file", "input", "control"}


def _clean_tokens(s: str):
    return [t for t in re.findall(r"[a-z0-9]+|[=+×÷−]", s.lower())]


def target_matches_widget(target: str, w) -> bool:
    """Heuristic: does the widget the grounder actually hit correspond to the planner's target description?"""
    tl = target.lower()
    role_ok = True
    if "button" in tl or "tab" in tl:
        role_ok = w.role == "button"
    elif "text field" in tl or "field" in tl or "input" in tl:
        role_ok = w.role == "textfield"
    elif "option" in tl:
        role_ok = w.role in ("option", "radio")
    elif "toggle" in tl or "switch" in tl:
        role_ok = w.role == "toggle"
    elif "checkbox" in tl:
        role_ok = w.role == "checkbox"
    elif "dropdown" in tl:
        role_ok = w.role == "dropdown"
    elif "slider" in tl:
        role_ok = w.role == "slider"
    if not role_ok:
        return False
    toks = [t for t in _clean_tokens(target) if t not in _STOP_TOKENS]
    if not toks:
        return True
    hay = (w.label + " " + w.ax + " " + w.wid).lower()
    hits = sum(1 for t in toks if t in hay)
    return hits >= max(1, (len(toks) + 1) // 2)


class TextResolver:
    """Round-4 P1: AX-text-first resolver for `click(target)` / `drag(from_target,to_target)`.

    Resolves the planner's target description against the *current* AX control list (the same
    widget list that `env.view()` prints) so the vision grounder (Solfan) is only a fallback.
    Never guesses: any ambiguity, low score or hit-test disagreement returns None -> caller falls
    back to the vision grounder.

    Tiers:
      exact      canonical(target) == canonical(widget.ax)           (value=... / [state] / (dialog: ...) stripped)
      substring  canonical(target) is a prefix/substring of canonical(widget.ax) (or vice-versa), unique
      score      OracleGrounder-style role+token score with top1 >= MIN_SCORE and top1-top2 >= MARGIN
    """

    STATE_FLAGS = ("focused", "all text selected", "selected", "not selected", "on", "off",
                   "checked", "unchecked", "open in editor", "current value", "current app")
    _STATE_RE = re.compile(r"\s*\[(?:" + "|".join(re.escape(f) for f in STATE_FLAGS) + r")\]\s*$", re.I)
    _VALUE_STR_RE = re.compile(r'\s+value="[^"]*"\s*$')
    _VALUE_TOK_RE = re.compile(r"\s+value=\S+(?:\s+\(range [^)]*\))?\s*$")
    _RANGE_RE = re.compile(r"\s+\(range [^)]*\)\s*$")
    _DIALOG_RE = re.compile(r"\s+\(dialog:\s*[^)]*\)\s*$")
    MIN_SCORE = 4.0
    MARGIN = 2.5

    ROLE_HINTS = OracleGrounder.ROLE_HINTS
    STOP = OracleGrounder.STOP

    @classmethod
    def canonical(cls, s: str) -> str:
        t = (s or "").strip()
        while True:
            m = cls._STATE_RE.search(t)
            if not m:
                break
            t = t[:m.start()]
        t = cls._VALUE_STR_RE.sub("", t)
        t = cls._VALUE_TOK_RE.sub("", t)
        t = cls._RANGE_RE.sub("", t)
        t = cls._DIALOG_RE.sub("", t)
        t = t.replace('"', "").replace("'", "")
        return re.sub(r"\s+", " ", t).strip().lower()

    @staticmethod
    def clickable_widgets(env):
        return [w for w in env.layout() if w.act and w.role not in ("text", "row", "display")]

    @classmethod
    def _score(cls, target: str, widgets):
        """OracleGrounder-style role + content-token scoring; returns sorted [(score, idx, widget)]."""
        ttoks = OracleGrounder._tokens(target)
        tset = set(ttoks)
        quoted = [q.lower() for q in re.findall(r"['\"]([^'\"]+)['\"]", target)]
        role_want = set()
        for tok in ttoks:
            role_want |= cls.ROLE_HINTS.get(tok, set())
        if not role_want and ("click" in tset or not any(k in tset for k in ("type", "toggle"))):
            role_want = {"button"}
        scored = []
        content = [t for t in ttoks if t not in cls.STOP] or ttoks
        for idx, w in enumerate(widgets):
            wtext = " ".join([w.label, w.ax, w.wid]).lower()
            wtoks = set(cls._tokens(wtext))
            score = 0.0
            if w.role in role_want:
                score += 2.0
            elif role_want:
                score -= 1.0
            for t in content:
                if t in wtoks:
                    score += 2.5
                elif t in wtext:
                    score += 1.0
            for q in quoted:
                qt = [t for t in cls._tokens(q) if t not in cls.STOP]
                if not qt:
                    continue
                hit = sum(1 for t in qt if t in wtoks or t in wtext)
                score += 3.0 * hit / len(qt)
                if hit < len(qt):
                    score -= 2.0
            lab = w.label.lower()
            if lab and lab in target.lower() and (len(lab) > 1 or not lab.isalnum()):
                score += 2.0
            scored.append((score, idx, w))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        return scored

    @staticmethod
    def _tokens(s):
        return OracleGrounder._tokens(s)

    @classmethod
    def _covered(cls, target: str, w) -> bool:
        """Every quoted string and every content token of the target must occur in the widget text
        (score tier only; prevents matching a partially-overlapping wrong widget)."""
        hay = (w.label + " " + w.ax + " " + w.wid).lower()
        for q in re.findall(r"['\"]([^'\"]+)['\"]", target):
            if q.lower() not in hay:
                return False
        toks = [t for t in cls._tokens(target) if t not in cls.STOP]
        return all(t in hay for t in toks)

    def _hit(self, w, tier: str, t0: float, env, score=None) -> Optional[GroundResult]:
        x, y = w.center()
        ht = env.hit_test(int(x), int(y))
        if ht is None or ht.wid != w.wid:
            return None
        raw = {"route": "local", "tier": tier, "widget": w.wid, "ax": w.ax}
        if score is not None:
            raw["score"] = round(score, 2)
        return GroundResult(x=int(x), y=int(y), ok=True, ms=int(round((time.time() - t0) * 1000)), raw=raw)

    def resolve(self, target: str, env) -> Optional[GroundResult]:
        """Return a GroundResult when `target` maps unambiguously to a visible AX control, else None."""
        t0 = time.time()
        if not target or not str(target).strip():
            return None
        widgets = self.clickable_widgets(env)
        if not widgets:
            return None
        tc = self.canonical(target)
        if not tc:
            return None
        # ---- tier 1: exact canonical match
        exact = [w for w in widgets if self.canonical(w.ax) == tc]
        if len(exact) == 1:
            if not target_matches_widget(target, exact[0]):
                return None
            return self._hit(exact[0], "exact", t0, env)
        # ---- tier 2: unique prefix/substring match
        if len(tc) >= 3:
            subs = []
            for w in widgets:
                wc = self.canonical(w.ax)
                if not wc:
                    continue
                if wc.startswith(tc) or tc in wc:
                    subs.append(w)
                elif len(wc) >= 3 and (tc.startswith(wc) or wc in tc):
                    subs.append(w)
            if len(subs) == 1 and target_matches_widget(target, subs[0]):
                return self._hit(subs[0], "substring", t0, env)
        # ---- tier 3: role + token score with a clear margin over the runner-up
        scored = self._score(target, widgets)
        if not scored:
            return None
        best = scored[0]
        second = scored[1] if len(scored) > 1 else None
        margin_ok = second is None or (best[0] - second[0]) >= self.MARGIN
        if (best[0] >= self.MIN_SCORE and margin_ok and target_matches_widget(target, best[2])
                and self._covered(target, best[2])):
            return self._hit(best[2], "score", t0, env, score=best[0])
        return None


# ------------------------------------------------------------------ action parsing / validation
ALLOWED_ACTIONS = {"click", "double_click", "type", "key", "scroll", "wait", "done", "batch", "drag"}
ACTION_ALIASES = {
    "dclick": "double_click", "doubleclick": "double_click", "double": "double_click", "dblclick": "double_click",
    "left_click": "click", "tap": "click", "press_button": "click",
    "press_key": "key", "press": "key", "hotkey": "key", "keystroke": "key", "shortcut": "key",
    "write": "type", "input": "type", "enter_text": "type", "typing": "type",
    "finish": "done", "final_answer": "done", "stop": "done", "complete": "done", "end": "done",
    "scroll_down": "scroll_down", "scroll_up": "scroll_up", "noop": "wait", "sleep": "wait",
    "sequence": "batch", "seq": "batch", "multi": "batch", "multi_action": "batch", "multi_actions": "batch",
    "macro": "batch", "chain": "batch", "combo": "batch", "actions": "batch",
    "drag_and_drop": "drag", "dragdrop": "drag", "drag_drop": "drag", "slide": "drag",
}


def _try_json(s: str):
    try:
        return json.loads(s)
    except Exception:
        pass
    # trailing-comma repair
    try:
        s2 = re.sub(r",\s*([}\]])", r"\1", s)
        return json.loads(s2)
    except Exception:
        return None


def extract_json_objects(text: str):
    """Robustly extract JSON dicts from an LLM reply (handles code fences and trailing prose)."""
    if not text:
        return []
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    out = []
    obj = _try_json(t)
    if isinstance(obj, dict):
        out.append(obj)
    elif isinstance(obj, list):
        out.extend([o for o in obj if isinstance(o, dict)])
    # balanced-brace scan
    i = 0
    n = len(t)
    while i < n:
        if t[i] == "{":
            depth = 0
            in_str = False
            esc = False
            for j in range(i, n):
                c = t[j]
                if in_str:
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        in_str = False
                else:
                    if c == '"':
                        in_str = True
                    elif c == "{":
                        depth += 1
                    elif c == "}":
                        depth -= 1
                        if depth == 0:
                            cand = t[i:j + 1]
                            o = _try_json(cand)
                            if isinstance(o, dict):
                                out.append(o)
                            i = j
                            break
            else:
                pass
        i += 1
    # dedupe preserving order
    seen = set()
    uniq = []
    for o in out:
        k = json.dumps(o, sort_keys=True, ensure_ascii=False)
        if k not in seen:
            seen.add(k)
            uniq.append(o)
    return uniq


def _to_num(v):
    """Coerce an int/float/single-element list/numeric string (e.g. [102], '102', '102px') to float."""
    if isinstance(v, (list, tuple)):
        return _to_num(v[0]) if len(v) == 1 else None
    if isinstance(v, dict) or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        m = re.search(r"-?\d+(?:\.\d+)?", v)
        if m:
            return float(m.group(0))
    return None


def validate_action(o: dict) -> tuple[Optional[dict], Optional[str]]:
    """Normalise a parsed JSON object into a canonical action dict, or return an error."""
    if not isinstance(o, dict):
        return None, "not a JSON object"
    # find action key (tolerate {'click': ...} or {'type': 'click', 'target': ...})
    raw_act = o.get("action") or o.get("act") or o.get("type") or o.get("name")
    if raw_act is None and isinstance(o.get("actions"), list):
        raw_act = "batch"
    if isinstance(o.get("action"), dict):
        return None, "action must be a string"
    if not raw_act and len(o) == 1:
        k = next(iter(o))
        if k.lower() in ACTION_ALIASES or k.lower() in ALLOWED_ACTIONS:
            raw_act = k
            v = o[k]
            if isinstance(v, dict):
                o = {**v, "action": raw_act}
            else:
                o = {"action": raw_act, "target": v}
    if not isinstance(raw_act, str):
        return None, "missing 'action' string"
    a = raw_act.strip().lower().replace("-", "_").replace(" ", "_")
    a = ACTION_ALIASES.get(a, a)
    if a in ("scroll_down", "scroll_up"):
        o = {**o, "direction": "down" if a.endswith("down") else "up"}
        a = "scroll"
    if a not in ALLOWED_ACTIONS:
        return None, f"unknown action {raw_act!r} (allowed: click, double_click, type, key, scroll, drag, wait, done)"
    if a == "batch":
        items = o.get("actions")
        if items is None:
            for k in ("sequence", "steps", "batch_items", "items", "sub_actions"):
                if isinstance(o.get(k), list):
                    items = o[k]
                    break
        if not isinstance(items, list) or not items:
            return None, "batch needs a non-empty 'actions' list"
        if len(items) > 8:
            items = items[:8]
        subs = []
        for i, it in enumerate(items):
            if not isinstance(it, dict):
                return None, f"batch item {i} is not a JSON object"
            ra = str(it.get("action") or it.get("act") or it.get("type") or "").strip().lower()
            if ACTION_ALIASES.get(ra, ra) == "batch":
                return None, "nested batch is not allowed"
            sa, err = validate_action(it)
            if sa is None:
                return None, f"batch item {i}: {err}"
            subs.append(sa)
        done_idx = [i for i, sb in enumerate(subs) if sb["action"] == "done"]
        if done_idx:
            if len(done_idx) > 1 or done_idx[0] != len(subs) - 1:
                return None, "in a batch, 'done' must appear once and be the last action"
        return {"action": "batch", "actions": subs}, None
    out = {"action": a}
    if a in ("click", "double_click"):
        tgt = None
        for k in ("target", "element", "selector", "description", "instruction", "label", "element_description",
                  "target_description", "text", "name", "widget"):
            v = o.get(k)
            if isinstance(v, str) and v.strip():
                tgt = v.strip()
                break
        if a == "double_click" and tgt is None:
            # double_click is only supported by target in this harness
            pass
        xv, yv = o.get("x"), o.get("y")
        if xv is None and yv is None:
            pt = o.get("point") or o.get("coordinates") or o.get("coordinate") or o.get("position")
            if isinstance(pt, (list, tuple)) and len(pt) == 2:
                xv, yv = pt[0], pt[1]
            elif isinstance(pt, dict):
                xv, yv = pt.get("x"), pt.get("y")
        xf, yf = _to_num(xv), _to_num(yv)
        coords_ok = xf is not None and yf is not None
        if tgt:
            out["target"] = tgt
            if coords_ok:
                out["x"], out["y"] = xf, yf
        elif coords_ok:
            out["x"], out["y"] = xf, yf
        else:
            return None, f"{a} needs a 'target' description (or x and y)"
    elif a == "drag":
        def _pt(v):
            if isinstance(v, dict):
                return _to_num(v.get("x")), _to_num(v.get("y"))
            if isinstance(v, (list, tuple)) and len(v) == 2:
                return _to_num(v[0]), _to_num(v[1])
            return None, None
        src = o.get("from") or o.get("start") or o.get("source") or o.get("from_point")
        dst = o.get("to") or o.get("end") or o.get("dest") or o.get("destination") or o.get("to_point") or o.get("target")
        ft = o.get("from_target") or o.get("source_target") or o.get("start_target")
        tt = o.get("to_target") or o.get("dest_target") or o.get("destination_target")
        if isinstance(src, str) and not ft:
            ft = src; src = None
        if isinstance(dst, str) and not tt:
            tt = dst; dst = None
        fx, fy = _pt(src)
        tx, ty = _pt(dst)
        if fx is None or fy is None:
            fx = _to_num(o.get("from_x") if o.get("from_x") is not None else o.get("x1") if o.get("x1") is not None else o.get("start_x"))
            fy = _to_num(o.get("from_y") if o.get("from_y") is not None else o.get("y1") if o.get("y1") is not None else o.get("start_y"))
        if tx is None or ty is None:
            tx = _to_num(o.get("to_x") if o.get("to_x") is not None else o.get("x2") if o.get("x2") is not None else o.get("end_x"))
            ty = _to_num(o.get("to_y") if o.get("to_y") is not None else o.get("y2") if o.get("y2") is not None else o.get("end_y"))
        if ft:
            out["from_target"] = str(ft).strip()
        if tt:
            out["to_target"] = str(tt).strip()
        if fx is not None and fy is not None:
            out["from_x"], out["from_y"] = fx, fy
        if tx is not None and ty is not None:
            out["to_x"], out["to_y"] = tx, ty
        if not (("from_x" in out) or out.get("from_target")):
            return None, "drag needs 'from': {'x','y'} (or 'from_target')"
        if not (("to_x" in out) or out.get("to_target")):
            return None, "drag needs 'to': {'x','y'} (or 'to_target')"
    elif a == "type":
        v = None
        for k in ("text", "value", "content", "input", "string", "chars"):
            if k in o and o[k] is not None:
                v = o[k]
                break
        if v is None:
            return None, "type needs a 'text' field"
        out["text"] = str(v)
    elif a == "key":
        v = None
        for k in ("keys", "key", "combo", "shortcut", "value", "text"):
            if k in o and o[k] is not None:
                v = o[k]
                break
        if v is None:
            return None, "key needs a 'keys' field"
        out["keys"] = str(v).strip()
    elif a == "scroll":
        d = str(o.get("direction") or o.get("dir") or "down").strip().lower()
        if d not in ("down", "up"):
            return None, f"scroll direction must be 'down' or 'up', got {d!r}"
        amt = o.get("amount", o.get("rows", o.get("steps", 3)))
        try:
            amt = int(float(amt))
        except Exception:
            amt = 3
        out["direction"] = d
        out["amount"] = max(1, min(12, amt))
    elif a == "done":
        s = o.get("summary") or o.get("message") or o.get("text") or ""
        out["summary"] = str(s)[:300]
    elif a == "wait":
        # optional sleep duration for slow commands / page loads (clamped 0.5..30s)
        sec = None
        for k in ("seconds", "sec", "duration", "timeout"):
            if o.get(k) is not None:
                sec = o.get(k)
                break
        if sec is not None:
            try:
                out["seconds"] = max(0.5, min(30.0, float(sec)))
            except Exception:
                pass
    return out, None


def parse_action(text: str) -> tuple[Optional[dict], Optional[str]]:
    """Parse raw LLM text into a validated action dict."""
    objs = extract_json_objects(text or "")
    if not objs:
        return None, "no JSON object found in reply"
    # prefer objects that contain an 'action'-like key
    cands = [o for o in objs if any(k in o for k in ("action", "act", "type", "name"))] or objs
    last_err = None
    for o in cands:
        act, err = validate_action(o)
        if act is not None:
            return act, None
        last_err = err
    return None, f"invalid action: {last_err}"


def action_signature(a: dict) -> str:
    if a["action"] == "batch":
        return "batch[" + ";".join(action_signature(s) for s in a.get("actions", [])) + "]"
    if a["action"] == "drag":
        return (f"drag:from={a.get('from_target')},{a.get('from_x')},{a.get('from_y')}:"
                f"to={a.get('to_target')},{a.get('to_x')},{a.get('to_y')}")
    if a["action"] in ("click", "double_click"):
        return f"{a['action']}:target={a.get('target')}:xy={a.get('x')},{a.get('y')}"
    if a["action"] == "type":
        return f"type:{a.get('text')}"
    if a["action"] == "key":
        return f"key:{a.get('keys')}"
    if a["action"] == "scroll":
        return f"scroll:{a.get('direction')}:{a.get('amount')}"
    return a["action"]


def action_compact(a: Optional[dict], raw: Optional[str] = None) -> str:
    if a is None:
        return f"INVALID({(raw or '')[:60]!r})"
    k = a["action"]
    if k in ("click", "double_click"):
        if a.get("target"):
            return f'{k}(target={a["target"]!r})'
        return f'{k}(x={a.get("x")}, y={a.get("y")})'
    if k == "type":
        return f'type(text={a.get("text")!r})'
    if k == "key":
        return f'key(keys={a.get("keys")!r})'
    if k == "scroll":
        return f'scroll({a.get("direction")}, {a.get("amount")})'
    if k == "done":
        return f'done(summary={a.get("summary")!r})'
    if k == "batch":
        return "batch[" + "; ".join(action_compact(s) for s in a.get("actions", [])) + "]"
    if k == "drag":
        src = a.get("from_target") or f"({a.get('from_x')},{a.get('from_y')})"
        dst = a.get("to_target") or f"({a.get('to_x')},{a.get('to_y')})"
        return f"drag(from={src!r}, to={dst!r})"
    return k