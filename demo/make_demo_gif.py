#!/usr/bin/env python3
"""Build the skydive-agent demo animation and cover image.

Outputs (written next to this script):
  demo.gif   960x540, ~21.5 s, looping, 80 ms frames, shared adaptive palette
  cover.png  1280x720 static cover (scene 1 at rest)

Usage:
  /usr/bin/python3 demo/make_demo_gif.py
  /usr/bin/python3 demo/make_demo_gif.py --preview-dir /tmp/skydive_agent_preview
  /usr/bin/python3 demo/make_demo_gif.py --skip-gif          # cover only

Only dependency: Pillow (tested with Pillow 11.3 on the system Python).
Fonts: macOS system fonts SF Pro (variable SFNS.ttf), Menlo and Arial Bold,
with graceful fallbacks where a font is missing.

All numbers and strings come from the repository's own files:
  docs/HARD_SUITE_RESULTS.md   (baseline 187/192 -> post-fix 192/192, clean 306/306,
                                guards-v1 ablation 96/96, Qwen3.5-0.8B 0/16)
  docs/SMLPLAN_PREREG_20261221.md
  results/r5_hardv1_e*_merged_summary.json, results/smlplan1_hard_merged.json
  demo/hard_trace_e1.jsonl     (scene 3 replays the real h1 trajectory from this file)

The animation is deterministic: re-running reproduces the same frames.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# --------------------------------------------------------------------------
# Global timing / layout
# --------------------------------------------------------------------------
W, H = 960, 540
DT = 0.08  # seconds per GIF frame (80 ms, 12.5 fps)

# Start times aligned to the 80 ms grid: 4.00, 12.00, 21.52.
SCENE_DURS = [4.00, 8.00, 9.52]
SCENE_STARTS = [0.00, 4.00, 12.00]
TOTAL = SCENE_STARTS[-1] + SCENE_DURS[-1]  # 21.52 s
BOUNDARIES = SCENE_STARTS[1:]
TRANS_HALF = 0.16
SCENE_LABELS = ["TITLE", "HARD SUITE", "TRACE REPLAY"]
N_FRAMES = int(round(TOTAL / DT))  # 269 frames

HERE = Path(__file__).resolve().parent
TRACE_PATH = HERE / "hard_trace_e1.jsonl"

# --------------------------------------------------------------------------
# Palette (dark navy, same family as skydive-grounder's cover)
# --------------------------------------------------------------------------
BG = (11, 18, 32)  # #0b1220
PANEL = (15, 27, 48)
PANEL_HI = (18, 33, 58)
PANEL_DEEP = (8, 15, 28)
BORDER = (30, 49, 80)
BORDER_SOFT = (23, 39, 64)
TEXT = (241, 246, 252)
TEXT_SOFT = (207, 220, 238)
MUTED = (146, 165, 192)
MUTED_DIM = (108, 127, 155)
BLUE = (96, 165, 250)  # #60a5fa
BLUE_LIGHT = (147, 197, 253)
GREEN = (52, 211, 153)  # #34d399
GREEN_LIGHT = (110, 231, 183)
GREEN_PALE = (167, 243, 208)
AMBER = (251, 191, 36)  # #fbbf24
AMBER_LIGHT = (253, 224, 71)
RED = (248, 113, 113)  # #f87171
RED_SOFT = (254, 202, 202)
PURPLE = (167, 139, 250)  # #a78bfa
DARK_INK = (6, 22, 34)

# --------------------------------------------------------------------------
# Fonts
# --------------------------------------------------------------------------
SFNS = Path("/System/Library/Fonts/SFNS.ttf")
MENLO = Path("/System/Library/Fonts/Menlo.ttc")
ARIAL = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
ARIAL_BOLD = Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")


@lru_cache(maxsize=None)
def sf_font(px: int, weight: int, opt: int):
    """SF Pro at a pixel size and weight axis (400..900)."""
    px = max(1, int(round(px)))
    if SFNS.exists():
        f = ImageFont.truetype(str(SFNS), px)
        try:
            f.set_variation_by_axes([100, float(opt), 400, float(weight)])
            return f
        except Exception:
            return f
    path = ARIAL_BOLD if weight >= 600 else ARIAL
    if path.exists():
        return ImageFont.truetype(str(path), px)
    return ImageFont.load_default()


@lru_cache(maxsize=None)
def mono_font(px: int, bold: bool = False):
    px = max(1, int(round(px)))
    if MENLO.exists():
        return ImageFont.truetype(str(MENLO), px, index=1 if bold else 0)
    path = ARIAL_BOLD if bold else ARIAL
    if path.exists():
        return ImageFont.truetype(str(path), px)
    return ImageFont.load_default()


# --------------------------------------------------------------------------
# Math / colour helpers
# --------------------------------------------------------------------------
def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def seg(t, t0, t1):
    """Linear progress of t through [t0, t1], clamped to [0, 1]."""
    if t1 <= t0:
        return 1.0 if t >= t1 else 0.0
    return clamp((t - t0) / (t1 - t0))


def ease_out(p):
    p = clamp(p)
    return 1.0 - (1.0 - p) ** 3


def ease_in_out(p):
    p = clamp(p)
    return 4 * p * p * p if p < 0.5 else 1 - (-2 * p + 2) ** 3 / 2


def lerp(a, b, p):
    return a + (b - a) * p


def lerp_col(c1, c2, p):
    p = clamp(p)
    return tuple(int(round(lerp(c1[i], c2[i], p))) for i in range(3))


def rgba(col, alpha=1.0):
    return (col[0], col[1], col[2], int(round(255 * clamp(alpha))))


def _to_rgba(col, alpha=1.0):
    if len(col) == 4:
        return (col[0], col[1], col[2], int(round(col[3] * clamp(alpha))))
    return (col[0], col[1], col[2], int(round(255 * clamp(alpha))))


def smoothstep(p):
    p = clamp(p)
    return p * p * (3 - 2 * p)


# --------------------------------------------------------------------------
# Canvas: logical coordinates -> supersampled pixels
# --------------------------------------------------------------------------
class Canvas:
    """A small drawing layer with logical 960x540 coordinates.

    All geometry and font sizes are in logical pixels; ``scale`` is device
    pixels per logical unit (2x supersampling). Text with alpha < 1 is
    rendered to a temporary RGBA tile and pasted, because PIL's ImageDraw
    does not alpha-blend text fills.
    """

    def __init__(self, logical_w=W, logical_h=H, scale=2.0, bg=BG, base=None,
                 out_size=None):
        self.lw = logical_w
        self.lh = logical_h
        self.k = scale
        self.pw = int(round(logical_w * scale))
        self.ph = int(round(logical_h * scale))
        self.out_size = out_size
        if base is not None:
            self.im = base.copy()
        else:
            self.im = Image.new("RGB", (self.pw, self.ph), bg)
        self.d = ImageDraw.Draw(self.im, "RGBA")

    # -- fonts --------------------------------------------------------------
    def _font(self, size, weight, font):
        px = max(1, int(round(size * self.k)))
        if font == "mono":
            return mono_font(px, bold=weight >= 600)
        opt = int(round(clamp(size, 17, 96)))
        return sf_font(px, int(weight), opt)

    def text_width(self, s, size, weight=400, font="sf", tracking=0.0):
        f = self._font(size, weight, font)
        if tracking:
            tr = tracking * self.k
            return (sum(f.getlength(ch) for ch in s) + tr * max(0, len(s) - 1)) / self.k
        return f.getlength(s) / self.k

    def tracked_width(self, s, size, weight=600, tracking=0.0, font="sf"):
        return self.text_width(s, size, weight, font, tracking)

    def fit(self, s, size, weight, max_w, font="sf"):
        """Clip ``s`` with an ellipsis so its rendered width is <= max_w."""
        if self.text_width(s, size, weight, font) <= max_w:
            return s
        ell = "…"
        lo, hi = 0, len(s)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.text_width(s[:mid] + ell, size, weight, font) <= max_w:
                lo = mid
            else:
                hi = mid - 1
        return s[:lo].rstrip() + ell

    def wrap(self, s, size, weight, max_w, font="sf"):
        """Greedy word wrap; returns a list of lines."""
        words = s.split()
        lines, cur = [], ""
        for w in words:
            cand = (cur + " " + w).strip()
            if not cur or self.text_width(cand, size, weight, font) <= max_w:
                cur = cand
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines

    # -- primitives ---------------------------------------------------------
    def rect(self, x, y, w, h, fill=None, outline=None, width=1):
        if w <= 0 or h <= 0:
            return
        k = self.k
        self.d.rectangle(
            [x * k, y * k, (x + w) * k, (y + h) * k],
            fill=fill, outline=outline,
            width=max(1, int(round(width * k))) if outline else 1,
        )

    def rrect(self, x, y, w, h, r=0, fill=None, outline=None, width=1):
        if w <= 0 or h <= 0:
            return
        k = self.k
        rr = max(0.0, min(r, w / 2.0, h / 2.0))
        self.d.rounded_rectangle(
            [x * k, y * k, (x + w) * k, (y + h) * k],
            radius=rr * k, fill=fill, outline=outline,
            width=max(1, int(round(width * k))) if outline else 1,
        )

    def line(self, x1, y1, x2, y2, fill=(255, 255, 255, 255), width=1.0):
        k = self.k
        self.d.line(
            [(x1 * k, y1 * k), (x2 * k, y2 * k)],
            fill=fill, width=max(1, int(round(width * k))),
        )

    def polyline(self, pts, fill=(255, 255, 255, 255), width=1.0, joint="curve"):
        k = self.k
        self.d.line(
            [(x * k, y * k) for x, y in pts],
            fill=fill, width=max(1, int(round(width * k))), joint=joint,
        )

    def circle(self, cx, cy, r, fill=None, outline=None, width=1.0):
        if r <= 0:
            return
        k = self.k
        self.d.ellipse(
            [(cx - r) * k, (cy - r) * k, (cx + r) * k, (cy + r) * k],
            fill=fill, outline=outline,
            width=max(1, int(round(width * k))) if outline else 1,
        )

    def ellipse(self, x, y, w, h, fill=None, outline=None, width=1.0):
        if w <= 0 or h <= 0:
            return
        k = self.k
        self.d.ellipse(
            [x * k, y * k, (x + w) * k, (y + h) * k],
            fill=fill, outline=outline,
            width=max(1, int(round(width * k))) if outline else 1,
        )

    def polygon(self, pts, fill=None, outline=None):
        k = self.k
        self.d.polygon([(x * k, y * k) for x, y in pts], fill=fill, outline=outline)

    def arc(self, x, y, w, h, start, end, fill=(255, 255, 255, 255), width=1.0):
        k = self.k
        self.d.arc(
            [x * k, y * k, (x + w) * k, (y + h) * k],
            start=start, end=end, fill=fill,
            width=max(1, int(round(width * k))),
        )

    # -- text ---------------------------------------------------------------
    def text(self, x, y, s, size, color=TEXT, weight=400, anchor="ls",
             alpha=1.0, font="sf"):
        """Draw text at a baseline anchor. Returns the x advance end for ``anchor='l*'``."""
        if not s:
            return x
        k = self.k
        f = self._font(size, weight, font)
        full = _to_rgba(color, alpha)
        if full[3] <= 0:
            return x + self.text_width(s, size, weight, font)
        if full[3] >= 250:
            self.d.text((x * k, y * k), s, font=f, fill=full[:3], anchor=anchor)
            return x + self.text_width(s, size, weight, font)
        l, t, r, b = f.getbbox(s, anchor=anchor)
        pad = 3
        tw = max(1, int(math.ceil(r - l)) + 2 * pad)
        th = max(1, int(math.ceil(b - t)) + 2 * pad)
        tile = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        td = ImageDraw.Draw(tile)
        td.text((pad - l, pad - t), s, font=f, fill=full, anchor=anchor)
        self.im.paste(tile, (int(round(x * k + l - pad)), int(round(y * k + t - pad))), tile)
        return x + self.text_width(s, size, weight, font)

    def text_tracked(self, x, y, s, size, color=TEXT, weight=600, tracking=1.0,
                     anchor="ls", alpha=1.0, font="sf"):
        """Letter-spaced text. ``anchor`` must be a baseline anchor (l/m/r + s)."""
        if not s:
            return x
        k = self.k
        f = self._font(size, weight, font)
        full = _to_rgba(color, alpha)
        adv = [f.getlength(ch) for ch in s]
        tr = tracking * k
        total = sum(adv) + tr * max(0, len(s) - 1)
        adv_l = total / self.k
        if full[3] <= 0:
            return x + adv_l
        start = {"l": 0.0, "m": -total / 2.0, "r": -total}[anchor[0]]
        top = f.getbbox("Mg|", anchor="ls")[1]
        bot = f.getbbox("Mg|", anchor="ls")[3]
        pad = 3
        tw = max(1, int(math.ceil(total)) + 2 * pad)
        th = max(1, int(math.ceil(bot - top)) + 2 * pad)
        tile = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        td = ImageDraw.Draw(tile)
        base_y = pad - top
        cx = pad
        for ch, a in zip(s, adv):
            td.text((cx, base_y), ch, font=f, fill=full, anchor="ls")
            cx += a + tr
        px = int(round(x * k + start - pad))
        py = int(round(y * k - base_y))
        self.im.paste(tile, (px, py), tile)
        return x + adv_l

    def rich(self, x, y, spans, alpha=1.0):
        """Draw baseline-aligned rich text spans. Returns the end x."""
        cx = x
        for sp in spans:
            s = sp["t"]
            size = sp.get("size", 13)
            weight = sp.get("weight", 500)
            font = sp.get("font", "sf")
            color = sp.get("color", TEXT)
            tracking = sp.get("tracking", 0.0)
            if tracking:
                self.text_tracked(cx, y, s, size, color, weight, tracking,
                                  anchor="ls", alpha=alpha, font=font)
                cx += self.tracked_width(s, size, weight, tracking, font)
            else:
                self.text(cx, y, s, size, color, weight, anchor="ls",
                          alpha=alpha, font=font)
                cx += self.text_width(s, size, weight, font)
        return cx

    def rich_width(self, spans):
        total = 0.0
        for sp in spans:
            size = sp.get("size", 13)
            weight = sp.get("weight", 500)
            font = sp.get("font", "sf")
            tracking = sp.get("tracking", 0.0)
            total += self.text_width(sp["t"], size, weight, font, tracking)
        return total

    def check(self, cx, cy, size, color=GREEN, alpha=1.0, width=2.4):
        """A crisp vector check mark centred around (cx, cy)."""
        s = size / 2.0
        pts = [
            (cx - 0.55 * s, cy + 0.02 * s),
            (cx - 0.16 * s, cy + 0.43 * s),
            (cx + 0.62 * s, cy - 0.42 * s),
        ]
        col = _to_rgba(color, alpha)
        if col[3] <= 0:
            return
        self.polyline(pts, fill=col, width=width)
        for px, py in pts:
            self.circle(px, py, width * 0.48, fill=col)

    def finalize(self, out_size=None):
        im = self.im
        target = out_size or self.out_size
        if target and im.size != target:
            im = im.resize(target, Image.Resampling.LANCZOS)
        return im


# --------------------------------------------------------------------------
# Background & persistent chrome
# --------------------------------------------------------------------------
@lru_cache(maxsize=None)
def background_base(pw: int, ph: int):
    """Dark #0b1220 canvas with soft blue/green glows and a faint dot grid."""
    gw, gh = 480, 270
    low = Image.new("RGB", (gw, gh))
    pix = low.load()
    for j in range(gh):
        v = j / (gh - 1)
        for i in range(gw):
            u = i / (gw - 1)
            r, g, b = BG
            d1 = math.hypot((u + 0.06) / 0.62, (v + 0.12) / 0.72)
            f1 = smoothstep(max(0.0, 1.0 - d1))
            r += 19 * f1
            g += 39 * f1
            b += 76 * f1
            d2 = math.hypot((u - 1.02) / 0.42, (v - 0.30) / 0.58)
            f2 = max(0.0, 1.0 - d2) ** 2
            r += 10 * f2
            g += 28 * f2
            b += 60 * f2
            d3 = math.hypot((u - 0.56) / 0.56, (v - 1.10) / 0.46)
            f3 = max(0.0, 1.0 - d3) ** 2
            r += 5 * f3
            g += 33 * f3
            b += 29 * f3
            pix[i, j] = (int(clamp(r, 0, 255)), int(clamp(g, 0, 255)),
                         int(clamp(b, 0, 255)))
    base = low.resize((pw, ph), Image.Resampling.BICUBIC)
    c = Canvas(W, H, scale=pw / W, bg=BG, base=base)
    for yy in range(18, H, 28):
        for xx in range(22, W, 28):
            c.circle(xx, yy, 0.8, fill=rgba((130, 165, 222), 0.115))
    return c.im.copy()


def new_main_canvas(out_w=960, out_h=540):
    scale = 2.0 * out_w / W
    pw, ph = int(round(out_w * 2)), int(round(out_h * 2))
    base = background_base(pw, ph)
    return Canvas(W, H, scale=scale, base=base, out_size=(out_w, out_h))


def draw_logo(c, x0=44, y0=21):
    """Rounded tile with an agent-loop glyph (arc + arrowhead + centre dot)."""
    c.rrect(x0, y0, 26, 26, r=7.5, fill=rgba((17, 33, 60), 1.0),
            outline=rgba(BLUE, 0.42), width=1.2)
    cx, cy, r = x0 + 13, y0 + 13, 5.8
    c.arc(cx - r, cy - r, 2 * r, 2 * r, 40, 315, fill=rgba(BLUE, 0.95), width=1.7)
    th = math.radians(315)
    px, py = cx + r * math.cos(th), cy + r * math.sin(th)
    tx, ty = -math.sin(th), math.cos(th)
    nx, ny = -ty, tx
    tip = (px + tx * 4.6, py + ty * 4.6)
    b1 = (px - tx * 1.2 + nx * 3.0, py - ty * 1.2 + ny * 3.0)
    b2 = (px - tx * 1.2 - nx * 3.0, py - ty * 1.2 - ny * 3.0)
    c.polygon([tip, b1, b2], fill=rgba(BLUE_LIGHT, 0.98))
    c.circle(cx, cy, 1.9, fill=rgba(GREEN, 0.98))


def draw_chrome(c, scene_idx, tg, label_alpha=1.0, progress_alpha=1.0):
    """Persistent header brand, scene marker, hairline and bottom progress."""
    draw_logo(c)
    c.text(80, 38.8, "skydive-agent", 15.5, TEXT, 600, anchor="ls")
    c.line(206, 27, 206, 42, fill=rgba((135, 165, 210), 0.22), width=1)
    c.text(216, 37.6, "multi-step GUI agent loop · MockOS harness", 12.5, MUTED, 500,
           anchor="ls")

    if label_alpha > 0.002:
        num = f"{scene_idx + 1:02d}"
        rest = f" / 03 · {SCENE_LABELS[scene_idx]}"
        tr = 1.15
        w1 = c.tracked_width(num, 10, 600, tr)
        w2 = c.tracked_width(rest, 10, 600, tr)
        sx = 916 - (w1 + w2)
        c.text_tracked(sx, 38, num, 10, BLUE_LIGHT, 600, tr, anchor="ls",
                       alpha=0.95 * label_alpha)
        c.text_tracked(sx + w1, 38, rest, 10, (158, 178, 206), 600, tr, anchor="ls",
                       alpha=0.9 * label_alpha)

    c.line(44, 60, 916, 60, fill=rgba((130, 162, 212), 0.10), width=1)

    prog = clamp(tg / TOTAL)
    c.rect(0, 536, W, 4, fill=rgba((17, 31, 53), 0.95))
    if prog > 0 and progress_alpha > 0.002:
        fw = W * prog
        col = lerp_col(BLUE, GREEN, smoothstep((prog - 0.45) / 0.55))
        c.rect(0, 536, fw, 4, fill=rgba(col, progress_alpha))
        c.circle(max(1.5, fw - 1.5), 538, 2.2, fill=rgba((220, 250, 238), 0.8 * progress_alpha))


def pill(c, x, cy, text, accent=BLUE, *, alpha=1.0, size=11.0, weight=600,
         mono=False, dot=True, pad=11.0, h=26.0, fill_a=0.10, border_a=0.50,
         text_color=None, tracking=0.0):
    """Pill chip; returns its width. ``x`` is the left edge, ``cy`` the centre."""
    font = "mono" if mono else "sf"
    tw = c.text_width(text, size, weight, font, tracking)
    dot_w = 9.0 if dot else 0.0
    w = pad * 2 + dot_w + tw
    c.rrect(x, cy - h / 2, w, h, r=h / 2, fill=rgba(accent, fill_a * alpha),
            outline=rgba(accent, border_a * alpha), width=1.1)
    tx = x + pad
    if dot:
        c.circle(tx + 2.6, cy, 2.6, fill=rgba(accent, 0.95 * alpha))
        tx += dot_w
    tc = text_color if text_color is not None else TEXT_SOFT
    if tracking:
        c.text_tracked(tx, cy + 3.7, text, size, tc, weight, tracking, anchor="ls", alpha=alpha)
    else:
        c.text(tx, cy + size * 0.34, text, size, tc, weight, anchor="ls", alpha=alpha, font=font)
    return w


def arrow_head(c, x, y, tx, ty, size, color, alpha=1.0):
    """Filled arrowhead at (x, y) pointing along unit vector (tx, ty)."""
    nx, ny = -ty, tx
    tip = (x + tx * size * 0.9, y + ty * size * 0.9)
    b1 = (x - tx * size * 0.55 + nx * size * 0.62, y - ty * size * 0.55 + ny * size * 0.62)
    b2 = (x - tx * size * 0.55 - nx * size * 0.62, y - ty * size * 0.55 - ny * size * 0.62)
    c.polygon([tip, b1, b2], fill=rgba(color, alpha))


# --------------------------------------------------------------------------
# Scene 1 — title card (0.00 .. 4.00 s)
#   "MockOS-Hard · 16 hard multi-app tasks"
# --------------------------------------------------------------------------
def draw_orbit(c, t):
    """Right-side blueprint: observe -> plan -> act -> verify around 'agent loop'."""
    CX, CY, RX, RY = 800, 286, 84, 84
    a0 = ease_out(seg(t, 0.10, 0.85))

    # outer rings and quadrant ticks
    for rr, al in ((RX + 32, 0.10), (RX + 16, 0.12), (RX, 0.28)):
        c.ellipse(CX - rr, CY - rr, 2 * rr, 2 * rr,
                  outline=rgba((120, 160, 220), al * a0), width=1)
    for deg in (45, 135, 225, 315):
        th = math.radians(deg)
        for rr0, rr1 in ((RX + 24, RX + 30), (RX + 38, RX + 42)):
            c.line(CX + rr0 * math.cos(th), CY + rr0 * math.sin(th),
                   CX + rr1 * math.cos(th), CY + rr1 * math.sin(th),
                   fill=rgba((120, 160, 220), 0.22 * a0), width=1)

    # arcs between the four nodes (clockwise), with arrowheads
    for s0, s1, al in ((282, 348, 0.55), (12, 78, 0.55), (102, 168, 0.55), (192, 258, 0.55)):
        c.arc(CX - RX, CY - RY, 2 * RX, 2 * RY, s0, s1,
              fill=rgba(BLUE, al * a0), width=1.6)
        th = math.radians(s1)
        px, py = CX + RX * math.cos(th), CY + RY * math.sin(th)
        tx, ty = -RX * math.sin(th), RY * math.cos(th)
        n = math.hypot(tx, ty) or 1.0
        arrow_head(c, px, py, tx / n, ty / n, 7.0, BLUE_LIGHT, 0.85 * a0)

    # travelling glow dot along the loop
    if t > 0.6:
        ang = (270 + 360 * ((t * 0.42) % 1.0)) % 360
        for k in range(9):
            a = math.radians(ang - k * 4.5)
            px, py = CX + RX * math.cos(a), CY + RY * math.sin(a)
            rad = 3.6 - k * 0.36
            col = BLUE_LIGHT if k == 0 else BLUE
            al = 0.95 if k == 0 else 0.34 * (1 - k / 9.0)
            c.circle(px, py, max(0.6, rad), fill=rgba(col, al * a0))

    # centre tile
    cp = ease_out(seg(t, 0.25, 0.95))
    c.rrect(CX - 42, CY - 22, 84, 44, r=12, fill=rgba(PANEL_HI, 0.98 * cp),
            outline=rgba(BLUE, 0.75 * cp), width=1.4)
    c.text(CX, CY - 1, "agent", 10.0, MUTED, 600, anchor="ms", alpha=cp)
    c.text(CX, CY + 15, "loop", 15.0, TEXT, 700, anchor="ms", alpha=cp)
    pulse = 0.62 + 0.38 * math.sin(t * 4.2)
    c.circle(CX + 33, CY - 15, 2.8, fill=rgba(GREEN, 0.95 * cp * pulse))

    # the four node pills
    nodes = [("observe", 270), ("plan", 0), ("act", 90), ("verify", 180)]
    for i, (name, deg) in enumerate(nodes):
        np = ease_out(seg(t, 0.52 + i * 0.15, 1.02 + i * 0.15))
        if np <= 0.002:
            continue
        th = math.radians(deg)
        px, py = CX + RX * math.cos(th), CY + RY * math.sin(th)
        w, h = 80, 26
        c.rrect(px - w / 2, py - h / 2, w, h, r=13,
                fill=rgba(PANEL_HI, 0.97 * np), outline=rgba(BLUE, 0.58 * np), width=1.2)
        c.text(px, py + 4.1, name, 11.5, TEXT, 600, anchor="ms", alpha=np)

    # captions
    c.text_tracked(CX, 154, "PER-STEP LOOP", 10, MUTED, 600, 1.2, anchor="ms", alpha=0.9 * a0)
    c.text(CX, 428, "until done() or max_steps", 11.5, TEXT_SOFT, 500, anchor="ms", alpha=0.9 * a0)
    c.text(CX, 445, "action → feedback → next screen view", 10.5, MUTED_DIM, 500,
           anchor="ms", alpha=0.9 * a0)


def draw_scene1(c, t, tg):
    draw_chrome(c, 0, tg)

    # kicker pill
    p = ease_out(seg(t, 0.05, 0.50))
    if p > 0.002:
        pill(c, 44, 114 + (1 - p) * 6, "MULTI-STEP AGENT LOOP · MOCKOS + OSWORLD HARNESS",
             accent=BLUE, alpha=p, size=10.2, weight=600, dot=True, tracking=1.25, h=28, pad=13)

    # headline line 1: MockOS-Hard
    p1 = ease_out(seg(t, 0.14, 0.68))
    if p1 > 0.002:
        y = 236 + (1 - p1) * 14
        xe = c.text(44, y, "MockOS-Hard", 72, TEXT, 700, anchor="ls", alpha=p1)
        c.circle(xe + 14, y - 40, 5.5, fill=rgba(BLUE, 0.95 * p1))

    # headline line 2: 16 hard multi-app tasks
    p2 = ease_out(seg(t, 0.28, 0.84))
    if p2 > 0.002:
        y = 298 + (1 - p2) * 14
        c.text(44, y, "16 hard multi-app tasks", 44, BLUE_LIGHT, 600, anchor="ls", alpha=p2)

    # sub line
    p3 = ease_out(seg(t, 0.46, 1.04))
    if p3 > 0.002:
        c.text(44, 336 + (1 - p3) * 8,
               "3-app chains · 4-op calculator chains · error recovery · restraint · scrolling · multi-constraint settings",
               12.8, TEXT_SOFT, 500, anchor="ls", alpha=p3)

    # chips
    chips = ["06 apps", "16 tasks · 181 optimal steps", "exact-state predicates", "6 Basalt endpoints"]
    x = 44
    for i, txt in enumerate(chips):
        pc = ease_out(seg(t, 0.72 + i * 0.10, 1.12 + i * 0.10))
        if pc > 0.002:
            w = pill(c, x, 378 + (1 - pc) * 8, txt, accent=GREEN if i % 2 else BLUE,
                     alpha=pc, size=11.0, weight=600, h=28, pad=12)
            x += w + 8
        else:
            x += c.text_width(txt, 11.0, 600) + 34

    # recipe line
    p4 = ease_out(seg(t, 1.02, 1.60))
    if p4 > 0.002:
        spans = [
            {"t": "planner ", "size": 13, "color": MUTED},
            {"t": "Qwen4-35B-A3B", "size": 13, "weight": 600, "color": TEXT_SOFT},
            {"t": "  ·  AX-first local resolver  ·  ", "size": 13, "color": MUTED},
            {"t": "verify-before-done", "size": 13, "weight": 600, "color": TEXT_SOFT},
            {"t": "  ·  ", "size": 13, "color": MUTED},
            {"t": "calc-chain guard", "size": 13, "weight": 600, "color": TEXT_SOFT},
        ]
        c.rich(44, 436 + (1 - p4) * 8, spans, alpha=p4)

    # footer
    pf = ease_out(seg(t, 1.2, 1.8))
    if pf > 0.002:
        c.text(44, 512, "github.com/a2783187493-boop/skydive-agent  ·  MIT", 10.5, MUTED_DIM,
               500, anchor="ls", alpha=pf)

    draw_orbit(c, t)


# --------------------------------------------------------------------------
# Scene 2 — MockOS-Hard score: 187/192 (97.4%) -> 192/192 (100%)
# --------------------------------------------------------------------------
def _card(c, x, y, w, h, alpha, accent, fill_a=0.05):
    c.rrect(x, y, w, h, r=14, fill=rgba(PANEL, 0.94 * alpha),
            outline=rgba(accent, 0.34 * alpha), width=1.2)
    # thin accent strip on top
    c.rrect(x + 18, y, 44, 2.4, r=1.2, fill=rgba(accent, 0.85 * alpha))


def draw_scene2(c, t, tg):
    draw_chrome(c, 1, tg)

    # eyebrow
    pe = ease_out(seg(t, 0.0, 0.42))
    if pe > 0.002:
        c.text_tracked(44, 92, "MOCKOS-HARD  ·  16 TASKS  ·  6 ENDPOINTS  ·  N = 12 PER TASK  ·  181 OPTIMAL STEPS",
                       9.6, BLUE_LIGHT, 600, 1.15, anchor="ls", alpha=0.95 * pe)

    # ---- left card: baseline --------------------------------------------
    pl = ease_out(seg(t, 0.12, 0.68))
    if pl > 0.002:
        dy = (1 - pl) * 12
        _card(c, 44, 106 + dy, 368, 176, pl, AMBER)
        c.text_tracked(64, 132 + dy, "BASELINE", 10, AMBER, 600, 1.2, anchor="ls", alpha=pl)
        c.text(392, 132 + dy, "rounds 1–2 · 192 episodes", 10.5, MUTED, 500, anchor="rs", alpha=pl)

        cnt = ease_out(seg(t, 0.24, 1.02))
        val = 187.0 * cnt
        rate = 97.4 * cnt
        xw = c.text(64, 194 + dy, f"{int(round(val))}", 46, TEXT, 700, anchor="ls", alpha=pl)
        xw = c.rich(xw, 194 + dy, [
            {"t": "/192", "size": 28, "weight": 500, "color": MUTED},
        ], alpha=pl)
        c.text(392, 194 + dy, f"{rate:.1f}%", 30, AMBER, 700, anchor="rs", alpha=pl)

        # bar
        c.rrect(64, 208 + dy, 328, 8, r=4, fill=rgba((17, 31, 53), 0.95 * pl))
        fb = 328 * (0.974 * ease_in_out(seg(t, 0.30, 1.06)))
        if fb > 1:
            c.rrect(64, 208 + dy, fb, 8, r=4, fill=rgba(AMBER, 0.95 * pl))

        # failures line + chips
        pf = ease_out(seg(t, 1.02, 1.42))
        if pf > 0.002:
            c.rich(64, 242 + dy, [
                {"t": "5 failures", "size": 12.5, "weight": 700, "color": RED_SOFT},
                {"t": "  ·  all max_steps_exceeded", "size": 11.5,
                 "weight": 500, "color": TEXT_SOFT},
            ], alpha=pf)
            x = 64
            for i, txt in enumerate(["h5 ×4", "h6 ×1"]):
                pchip = ease_out(seg(t, 1.12 + i * 0.10, 1.48 + i * 0.10))
                if pchip > 0.002:
                    x += pill(c, x, 264 + dy, txt, accent=RED, alpha=pchip, size=10.5,
                              weight=700, dot=False, h=22, pad=9, fill_a=0.16, border_a=0.55,
                              text_color=RED_SOFT) + 7
            pt = ease_out(seg(t, 1.34, 1.72))
            if pt > 0.002:
                c.text(x + 2, 268 + dy, "hard_calc 31/36 (86.1%) · others 12/12",
                       10.5, MUTED, 500, anchor="ls", alpha=pt)

    # ---- middle arrow ----------------------------------------------------
    pa = seg(t, 2.82, 3.52)
    if pa > 0.002:
        p = ease_in_out(pa)
        y = 192
        x0, x1 = 420, 538
        xe = lerp(x0, x1, p)
        col = lerp_col(AMBER, GREEN, p)
        c.line(x0, y, xe, y, fill=rgba(col, 0.95), width=3.2)
        c.circle(x0, y, 4.2, fill=rgba(col, 0.95))
        arrow_head(c, xe, y, 1.0, 0.0, 12.0, col, 0.98)
        c.text(480, 172, "guard fix", 11.5, TEXT_SOFT, 600, anchor="ms", alpha=min(1.0, pa * 2))
        c.text(480, 216, "5 → 0 failures", 12.0, GREEN_LIGHT if p > 0.6 else AMBER_LIGHT, 700,
               anchor="ms", alpha=min(1.0, pa * 2))

    # ---- right card: after fix ------------------------------------------
    pr = ease_out(seg(t, 3.12, 3.72))
    if pr > 0.002:
        dy = (1 - pr) * 12
        _card(c, 548, 106 + dy, 368, 176, pr, GREEN)
        c.text_tracked(568, 132 + dy, "AFTER FIX", 10, GREEN, 600, 1.2, anchor="ls", alpha=pr)
        c.text(896, 132 + dy, "rounds 3–4 · 192 episodes", 10.5, MUTED, 500, anchor="rs", alpha=pr)

        c2 = ease_in_out(seg(t, 3.36, 4.36))
        val = lerp(187.0, 192.0, c2)
        rate = lerp(97.4, 100.0, c2)
        xw = c.text(568, 194 + dy, f"{int(round(val))}", 46, TEXT, 700, anchor="ls", alpha=pr)
        xw = c.rich(xw, 194 + dy, [
            {"t": "/192", "size": 28, "weight": 500, "color": MUTED},
        ], alpha=pr)
        rate_txt = "100%" if rate >= 99.95 else f"{rate:.1f}%"
        c.text(896, 194 + dy, rate_txt, 30, GREEN, 700, anchor="rs", alpha=pr)

        c.rrect(568, 208 + dy, 328, 8, r=4, fill=rgba((17, 31, 53), 0.95 * pr))
        fb = 328 * lerp(0.974, 1.0, c2)
        if fb > 1:
            c.rrect(568, 208 + dy, fb, 8, r=4, fill=rgba(GREEN, 0.95 * pr))

        pc = ease_out(seg(t, 4.42, 4.82))
        if pc > 0.002:
            c.check(573, 240 + dy, 13, color=GREEN, alpha=pc, width=2.4)
            c.rich(586, 242 + dy, [
                {"t": "0 failures", "size": 12.5, "weight": 700, "color": GREEN_PALE},
                {"t": "  ·  h5 12/12  ·  h6 12/12  ·  5/5 cleared", "size": 11.5, "weight": 500,
                 "color": TEXT_SOFT},
            ], alpha=pc)
            x = 568
            for i, txt in enumerate(["round 3 · 96/96", "round 4 · 96/96"]):
                pchip = ease_out(seg(t, 4.52 + i * 0.10, 4.88 + i * 0.10))
                if pchip > 0.002:
                    x += pill(c, x, 264 + dy, txt, accent=GREEN, alpha=pchip, size=10.5,
                              weight=700, dot=True, h=22, pad=9, fill_a=0.14, border_a=0.50,
                              text_color=GREEN_PALE) + 7

    # ---- root-cause strip ------------------------------------------------
    ps = ease_out(seg(t, 1.22, 1.82))
    if ps > 0.002:
        dy = (1 - ps) * 10
        y0 = 296 + dy
        c.rrect(44, y0, 872, 102, r=14, fill=rgba(PANEL, 0.94 * ps),
                outline=rgba(AMBER, 0.30 * ps), width=1.2)
        c.text_tracked(64, y0 + 26, "ROOT CAUSE", 10, AMBER, 600, 1.2, anchor="ls", alpha=ps)
        c.text(156, y0 + 26.5, "calc_verify guard — 2 bugs in agent.py", 13.5, TEXT, 600,
               anchor="ls", alpha=ps)
        _draw_root_fix(c, y0, ps)
        pb = ease_out(seg(t, 1.42, 2.02))
        if pb > 0.002:
            _draw_root_bullets(c, y0, pb)

    draw_scene2_tail(c, t)


def _draw_root_bullets(c, y0, alpha):
    b1 = [
        {"t": "①  ", "size": 12.5, "weight": 700, "color": AMBER_LIGHT},
        {"t": "Display: 71.", "size": 11.5, "font": "mono", "weight": 600, "color": TEXT},
        {"t": "  — the feedback regex kept the trailing period → ", "size": 12, "color": TEXT_SOFT},
        {"t": '"71." ≠ "71"', "size": 11.5, "font": "mono", "weight": 600, "color": RED_SOFT},
        {"t": " → correct answers still flagged ", "size": 12, "color": TEXT_SOFT},
        {"t": '"display does NOT match!"', "size": 11.5, "color": TEXT_SOFT},
    ]
    b2 = [
        {"t": "②  ", "size": 12.5, "weight": 700, "color": AMBER_LIGHT},
        {"t": "=", "size": 11.5, "font": "mono", "weight": 600, "color": TEXT},
        {"t": " pressed mid-chain (96÷8=12) was compared with ", "size": 12, "color": TEXT_SOFT},
        {"t": "final", "size": 12, "weight": 700, "color": TEXT},
        {"t": " expected 71 → hint said ", "size": 12, "color": TEXT_SOFT},
        {"t": '"click C and re-enter"', "size": 11.5, "color": AMBER_LIGHT},
        {"t": " → planner reset it, hit max_steps", "size": 12, "color": TEXT_SOFT},
    ]
    c.rich(64, y0 + 54, b1, alpha=alpha)
    c.rich(64, y0 + 80, b2, alpha=alpha)


def _draw_root_fix(c, y0, alpha):
    spans = [
        {"t": "fix: ", "size": 11, "color": MUTED},
        {"t": "calc_seq_verdict()", "size": 11, "font": "mono", "weight": 600, "color": GREEN_LIGHT},
        {"t": " + typed hints · ", "size": 11, "color": MUTED},
        {"t": "test_calc_guard_fix.py 18/18 PASS", "size": 11, "weight": 600, "color": GREEN},
    ]
    w = c.rich_width(spans)
    c.rich(900 - w, y0 + 26.5, spans, alpha=alpha)


# --------------------------------------------------------------------------
# Scene 2 continued — bottom stat cards + sources footer (same timeline)
# --------------------------------------------------------------------------
def draw_scene2_tail(c, t):
    # ---- four stat cards --------------------------------------------------
    cards = [
        ("CLEAN 51 REPLAY", "306/306 · 100%", GREEN, "6 endpoints × 51 tasks", "green"),
        ("GUARDS-v1 ABLATION", "96/96 · 100%", GREEN, "hints/memory ≈ 0pp on Qwen4", "green"),
        ("SMALL PLANNER", "0/16 · 0%", RED, "Qwen3.5-0.8B · all max_steps", "red"),
        ("ROUNDS 3 + 4", "96/96 + 96/96", GREEN, "post-fix re-check · N=12/task", "green"),
    ]
    for i, (lab, val, col, sub, kind) in enumerate(cards):
        pc = ease_out(seg(t, 4.88 + i * 0.12, 5.32 + i * 0.12))
        if pc <= 0.002:
            continue
        x = 44 + i * (206 + 16)
        y = 414 + (1 - pc) * 10
        c.rrect(x, y, 206, 80, r=13, fill=rgba(PANEL, 0.94 * pc),
                outline=rgba(col, 0.30 * pc), width=1.1)
        c.circle(x + 16, y + 17, 2.6, fill=rgba(col, 0.95 * pc))
        c.text_tracked(x + 24, y + 20.5, lab, 8.8, MUTED, 600, 1.1, anchor="ls", alpha=pc)
        c.text(x + 14, y + 47, val, 19.5, col, 700, anchor="ls", alpha=pc)
        c.text(x + 14, y + 66, sub, 9.8, MUTED, 500, anchor="ls", alpha=pc)

    # footer sources
    pf = ease_out(seg(t, 5.45, 5.95))
    if pf > 0.002:
        c.text(44, 512,
               "sources: docs/HARD_SUITE_RESULTS.md · docs/SMLPLAN_PREREG_20261221.md · results/r5_hardv1_e*_merged_summary.json · results/smlplan1_hard_merged.json",
               9.2, MUTED_DIM, 500, anchor="ls", alpha=pf)


# --------------------------------------------------------------------------
# Scene 3 — real trace replay from demo/hard_trace_e1.jsonl (h1, 28 steps)
# --------------------------------------------------------------------------
def _load_trace():
    with open(TRACE_PATH) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    tasks = [r for r in rows if "task_id" in r]
    h1 = next(r for r in tasks if r["task_id"] == "h1")
    summary = next((r["_summary"] for r in rows if "_summary" in r), None)
    return h1, summary


TRACE, TRACE_SUMMARY = _load_trace()


def _fmt_action(act):
    a = act.get("action", "?")
    if a == "type":
        return f'type "{act.get("text", "")}"'
    if a == "done":
        return f'done "{act.get("summary", "")}"'
    if "target" in act:
        return f'{a} {act["target"]}'
    if "x" in act and "y" in act:
        return f'{a} ({act["x"]},{act["y"]})'
    return json.dumps(act, ensure_ascii=False)


def _phase_of(step):
    """Colour-code each step by app phase: calc -> notes -> mail -> done."""
    act = step["action"]
    fb = step.get("feedback", "")
    if act.get("action") == "done":
        return "done"
    blob = (json.dumps(act, ensure_ascii=False) + " " + fb)
    if any(k in blob for k in ("Notes", "Title", "Body", "Save", "note")):
        return "notes"
    if any(k in blob for k in ("Mail", "mail", "Subject", "Message", "Send", "bob@", "To")):
        return "mail"
    return "calc"


PHASE_COL = {"calc": BLUE, "notes": PURPLE, "mail": GREEN, "done": GREEN_LIGHT}


def draw_scene3(c, t, tg):
    draw_chrome(c, 2, tg)
    steps = TRACE["steps"]
    n = len(steps)

    # ---- top block --------------------------------------------------------
    pe = ease_out(seg(t, 0.0, 0.42))
    if pe > 0.002:
        c.text_tracked(44, 90,
                       "REAL TRACE  ·  demo/hard_trace_e1.jsonl  ·  run r5_hardv1_e1  ·  guards v1  ·  Qwen4-35B-A3B planner",
                       9.4, BLUE_LIGHT, 600, 1.1, anchor="ls", alpha=0.95 * pe)

    pt = ease_out(seg(t, 0.08, 0.52))
    if pt > 0.002:
        xe = c.text(44, 120, "h1 · hard_cross", 23, TEXT, 700, anchor="ls", alpha=pt)
        c.rich(xe, 120, [
            {"t": "  Calculator → Notes → Mail", "size": 14.5, "weight": 500, "color": MUTED},
        ], alpha=pt)
        # right-aligned stat pills
        pills = [
            (f"✓ success", GREEN, False),
            (f"{TRACE['latency_s']:.1f} s", BLUE, True),
            (f"optimal {TRACE['optimal_steps']} / max {TRACE['max_steps']}", BLUE, True),
            (f"{TRACE['steps_used']} steps", BLUE, True),
        ]
        widths = []
        for txt, acc, dot in pills:
            tw = c.text_width(txt, 10.5, 600, "sf")
            widths.append(tw + 2 * 10 + (7.0 if dot else 0.0))
        x = 916 - sum(widths) - 6 * (len(pills) - 1)
        for i, (txt, acc, dot) in enumerate(pills):
            pill(c, x, 113, txt, accent=acc, alpha=pt, size=10.5, weight=600, dot=dot,
                 h=24, pad=10, fill_a=0.10, border_a=0.45)
            x += widths[i] + 6

    # instruction (wrapped, 2 lines)
    pi = ease_out(seg(t, 0.20, 0.66))
    if pi > 0.002:
        inst = TRACE["instruction"]
        lines = c.wrap(inst, 11.8, 500, 860)
        yy = 145
        for ln in lines[:2]:
            c.text(44, yy, ln, 11.8, TEXT_SOFT, 500, anchor="ls", alpha=pi)
            yy += 16.5

    # ---- terminal panel ---------------------------------------------------
    pp = ease_out(seg(t, 0.26, 0.72))
    if pp > 0.002:
        dy = (1 - pp) * 10
        px0, py0, pw, ph = 44, 180 + dy, 872, 306
        c.rrect(px0, py0, pw, ph, r=12, fill=rgba(PANEL_DEEP, 0.94 * pp),
                outline=rgba(BORDER, 0.95 * pp), width=1.2)
        # window dots
        for i, col in enumerate(((255, 95, 87), (254, 188, 46), (40, 200, 64))):
            c.circle(64 + i * 12, py0 + 16, 3.6, fill=rgba(col, 0.72 * pp))
        c.text(108, py0 + 20, "hard_trace_e1.jsonl  ·  h1  ·  step-by-step replay", 10.2,
               MUTED, 500, anchor="ls", alpha=pp, font="mono")
        # legend
        lx = 552
        for name, key in (("calculator", "calc"), ("notes", "notes"), ("mail", "mail"), ("done", "done")):
            c.circle(lx, py0 + 16, 3.4, fill=rgba(PHASE_COL[key], 0.95 * pp))
            c.text(lx + 9, py0 + 19.6, name, 10.2, MUTED, 500, anchor="ls", alpha=pp)
            lx += 9 + c.text_width(name, 10.2, 500) + 12
        c.line(px0 + 12, py0 + 30, px0 + pw - 12, py0 + 30, fill=rgba(BORDER_SOFT, 0.9 * pp), width=1)

    # ---- rows -------------------------------------------------------------
    T0 = 0.86            # first step appears
    STEP_DT = 0.205      # seconds per step  (28 steps -> 6.6 s)
    show = clamp((t - T0) / STEP_DT + 1.0, 0.0, float(n)) if t >= T0 else 0.0
    if show > 0 and pp > 0.002:
        rows_top, rows_bot = 218.0, 482.0
        row_h = 29.0
        offset = max(0.0, show - 9.0)
        base0 = rows_top + 20.0
        newest_idx = min(n - 1, int(math.floor(show - 1e-9)))
        for i, st in enumerate(steps):
            appear = clamp(show - i)
            if appear <= 0.0:
                continue
            yb = base0 + (i - offset) * row_h
            if yb < rows_top + 6 or yb > rows_bot + 16:
                continue
            edge = clamp((yb - (rows_top + 9.0)) / 8.0) * clamp(((rows_bot - 2.0) - yb) / 8.0)
            slide = (1.0 - ease_out(clamp(appear * 2.2))) * 8.0
            a = appear * edge * pp
            if a <= 0.004:
                continue
            newest = (i == newest_idx)
            if newest:
                c.rrect(54 + slide, yb - 19.5, 852, 27, r=7,
                        fill=rgba(PHASE_COL[_phase_of(st)], 0.13 * a))
            # step number
            c.text(84 + slide, yb, f"{i + 1:02d}", 10.2, TEXT if newest else MUTED_DIM,
                   600 if newest else 500, anchor="rs", alpha=a, font="mono")
            # phase bar
            col = PHASE_COL[_phase_of(st)]
            c.rrect(93 + slide, yb - 12.5, 3.0, 17, r=1.5, fill=rgba(col, 0.95 * a))
            # action
            act_s = c.fit(_fmt_action(st["action"]), 10.4, 600 if newest else 500, 284, font="mono")
            c.text(104 + slide, yb, act_s, 10.4, TEXT if newest else TEXT_SOFT,
                   600 if newest else 500, anchor="ls", alpha=a, font="mono")
            # feedback
            fb_s = c.fit(st.get("feedback", ""), 10.9, 500, 500)
            c.text(402 + slide, yb, fb_s, 10.9, TEXT_SOFT if newest else MUTED, 500,
                   anchor="ls", alpha=a)

    # step counter (animated)
    if pp > 0.002:
        shown_steps = int(min(n, math.floor(show + 1e-9)))
        c.text(904, 180 + (1 - pp) * 10 + 19.6, f"step {shown_steps:02d} / {n}", 10.2,
               GREEN_LIGHT if shown_steps >= n else MUTED, 600, anchor="rs",
               alpha=pp, font="mono")

    # ---- predicate banner -------------------------------------------------
    T_END = T0 + (n - 1) * STEP_DT  # step 28 appears at ~6.4 s
    pb = ease_out(seg(t, T_END + 0.30, T_END + 0.72))
    if pb > 0.002:
        y = 494 + (1 - pb) * 8
        c.rrect(44, y, 872, 30, r=10, fill=rgba(GREEN, 0.09 * pb),
                outline=rgba(GREEN, 0.32 * pb), width=1.1)
        c.check(64, y + 15, 13, color=GREEN, alpha=pb, width=2.3)
        c.text(78, y + 19.6, "predicate check passed", 12, GREEN_PALE, 700, anchor="ls", alpha=pb)
        detail = TRACE["check_detail"]
        fw = c.text_width("predicate check passed", 12, 700)
        steps_txt = f"{n} / {n} steps"
        steps_w = c.text_width(steps_txt, 10.6, 600)
        x_detail = 78 + fw + 12
        avail = 904 - steps_w - 12 - x_detail
        c.text(x_detail, y + 19.4, c.fit(detail, 10.6, 500, avail), 10.6, TEXT_SOFT,
               500, anchor="ls", alpha=pb)
        c.text(904, y + 19.4, steps_txt, 10.6, GREEN, 600, anchor="rs", alpha=pb)


# --------------------------------------------------------------------------
# Frame rendering with fade-through-backdrop transitions
# --------------------------------------------------------------------------
SCENE_FUNCS = [draw_scene1, draw_scene2, draw_scene3]


def render_scene(idx, local_t, tg, out_w=960, out_h=540):
    t = clamp(local_t, 0.0, SCENE_DURS[idx])
    c = new_main_canvas(out_w, out_h)
    SCENE_FUNCS[idx](c, t, tg)
    return c.finalize()


def scene_index_at(tg):
    idx = 0
    for i, st in enumerate(SCENE_STARTS):
        if tg >= st - 1e-9:
            idx = i
    return idx


def render_backdrop(tg, out_w=960, out_h=540):
    c = new_main_canvas(out_w, out_h)
    draw_chrome(c, 0, tg, label_alpha=0.0, progress_alpha=1.0)
    return c.finalize()


def render_frame(tg, out_w=960, out_h=540):
    for bi, b in enumerate(BOUNDARIES):
        if b - TRANS_HALF <= tg < b:
            u = smoothstep(seg(tg, b - TRANS_HALF, b))
            old = render_scene(bi, SCENE_DURS[bi], tg, out_w, out_h)
            bg = render_backdrop(tg, out_w, out_h)
            return Image.blend(old, bg, u)
        if b <= tg < b + TRANS_HALF:
            u = smoothstep(seg(tg, b, b + TRANS_HALF))
            new = render_scene(bi + 1, clamp(tg - SCENE_STARTS[bi + 1], 0.0, SCENE_DURS[bi + 1]),
                               tg, out_w, out_h)
            bg = render_backdrop(tg, out_w, out_h)
            return Image.blend(bg, new, u)
    idx = scene_index_at(tg)
    return render_scene(idx, tg - SCENE_STARTS[idx], tg, out_w, out_h)


def _frame_job(tg):
    return render_frame(tg, 960, 540)


def render_cover(out_w=1280, out_h=720, t_local=2.90):
    c = new_main_canvas(out_w, out_h)
    draw_scene1(c, t_local, t_local)
    return c.finalize()


# --------------------------------------------------------------------------
# GIF palette + export
# --------------------------------------------------------------------------
FIXED_PALETTE = [
    BG, PANEL_DEEP, PANEL, PANEL_HI, BORDER, BORDER_SOFT,
    TEXT, TEXT_SOFT, (255, 255, 255), MUTED, MUTED_DIM,
    BLUE, BLUE_LIGHT, GREEN, GREEN_LIGHT, GREEN_PALE, AMBER, AMBER_LIGHT,
    RED, RED_SOFT, PURPLE, DARK_INK,
    (17, 31, 53), (17, 33, 60), (120, 160, 220), (130, 165, 222), (158, 178, 206),
    (255, 95, 87), (254, 188, 46), (40, 200, 64),
    *[lerp_col(BLUE, GREEN, k / 8.0) for k in range(1, 8)],
    *[lerp_col(AMBER, GREEN, k / 6.0) for k in range(1, 6)],
]


def build_palette(frames, colors=256):
    """One shared adaptive palette from a contact sheet + pinned brand colours."""
    fixed = list(dict.fromkeys(FIXED_PALETTE))
    n_adapt = max(16, colors - len(fixed))
    n = len(frames)
    picks = set(range(0, n, 6))
    picks.update([0, 12, 24, 40, 48, 60, 72, 96, 110, 120, 135, 150, 165, 180,
                  200, 215, 230, 245, 258, 266, n - 1])
    picks = sorted(i for i in picks if 0 <= i < n)
    tw, th, cols = 240, 135, 8
    rows = math.ceil(len(picks) / cols)
    sheet = Image.new("RGB", (cols * tw, rows * th), BG)
    for k, i in enumerate(picks):
        thumb = frames[i].resize((tw, th), Image.Resampling.BILINEAR)
        sheet.paste(thumb, ((k % cols) * tw, (k // cols) * th))
    pal = sheet.quantize(colors=n_adapt, method=Image.Quantize.MEDIANCUT,
                         dither=Image.Dither.NONE)
    entries = pal.getpalette()[: n_adapt * 3]
    for col in fixed:
        entries.extend(col[:3])
    if len(entries) < 768:
        entries.extend([0] * (768 - len(entries)))
    out = Image.new("P", (1, 1))
    out.putpalette(entries[:768])
    return out


def export_gif(frames, out_path, colors=256):
    pal = build_palette(frames, colors=colors)
    p_frames = [fr.quantize(palette=pal, dither=Image.Dither.NONE) for fr in frames]
    p_frames[0].save(
        out_path, format="GIF", save_all=True, append_images=p_frames[1:],
        duration=int(round(DT * 1000)), loop=0, optimize=True, disposal=1,
    )


def write_preview(directory, out_w=960, out_h=540):
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    stamps = [
        ("s1_early", 0.9), ("s1_mid", 1.7), ("s1_full", 3.2),
        ("s2_left", 5.1), ("s2_bug", 6.1), ("s2_fix", 8.3), ("s2_cards", 10.2), ("s2_end", 11.6),
        ("s3_intro", 12.7), ("s3_step8", 14.3), ("s3_step16", 16.0), ("s3_step24", 17.9),
        ("s3_end", 20.9),
    ]
    for name, tg in stamps:
        render_frame(tg, out_w, out_h).save(d / f"{name}_{tg:05.2f}.png")
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview-dir", default=None, help="optionally dump key frames as PNGs")
    ap.add_argument("--colors", type=int, default=256, help="GIF palette size (default 256)")
    ap.add_argument("--skip-gif", action="store_true", help="only build the cover")
    ap.add_argument("--serial", action="store_true", help="render frames serially (no pool)")
    ap.add_argument("--workers", type=int, default=0, help="render workers (default: cpu count - 1)")
    args = ap.parse_args()

    t0 = time.time()
    if args.preview_dir:
        write_preview(args.preview_dir)
        print(f"preview frames written to {args.preview_dir} ({time.time() - t0:.1f}s)")

    cover = render_cover(1280, 720, 2.90)
    cover_path = HERE / "cover.png"
    cover.save(cover_path, format="PNG", optimize=True)
    print(f"wrote {cover_path} ({cover.size[0]}x{cover.size[1]}, "
          f"{cover_path.stat().st_size / 1024:.1f} KB)")

    if args.skip_gif:
        return

    times = [i * DT for i in range(N_FRAMES)]
    workers = args.workers or max(1, min(8, (os_cpu_count() or 2) - 1))
    if args.serial or workers <= 1:
        frames = []
        for i, tg in enumerate(times):
            frames.append(render_frame(tg, 960, 540))
            if i % 25 == 0 or i == N_FRAMES - 1:
                print(f"  frame {i + 1:3d}/{N_FRAMES}  t={tg:5.2f}s  ({time.time() - t0:.1f}s)", flush=True)
    else:
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        frames = []
        with ctx.Pool(workers) as pool:
            for i, fr in enumerate(pool.imap(_frame_job, times, chunksize=4)):
                frames.append(fr)
                if i % 25 == 0 or i == N_FRAMES - 1:
                    print(f"  frame {i + 1:3d}/{N_FRAMES}  t={times[i]:5.2f}s  ({time.time() - t0:.1f}s)", flush=True)

    gif_path = HERE / "demo.gif"
    export_gif(frames, gif_path, colors=args.colors)
    size_mb = gif_path.stat().st_size / (1024 * 1024)
    print(f"wrote {gif_path} (rendered {len(frames)} frames, {TOTAL:.2f}s, "
          f"{size_mb:.2f} MB, palette={args.colors})")


def os_cpu_count():
    import os
    return os.cpu_count()


if __name__ == "__main__":
    main()