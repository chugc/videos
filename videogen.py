"""
Prompt Video Generator — a perchance.org-style generative video engine.

Type a prompt, pick a style / theme, and it renders a short MP4 procedurally
(no diffusion models): noise fields, particle systems, typography and light,
streamed frame-by-frame into ffmpeg — same pipeline style as render.py.

CLI:
    python videogen.py --prompt "neon city rain" --style particles --out work/t.mp4
    python videogen.py --list
    python videogen.py --prompt "cosmic ocean" --preview

Web UI + JSON API: server.py
"""
import argparse
import colorsys
import hashlib
import math
import os
import subprocess
import sys
import wave
import zlib

import cv2
import imageio_ffmpeg
import numpy as np

cv2.setNumThreads(4)

FPS = 30
TAU = math.pi * 2
FONT = cv2.FONT_HERSHEY_SIMPLEX

STYLES = {
    'particles':  'Flow Particles',
    'nebula':     'Nebula Clouds',
    'waves':      'Sound Waves',
    'starfield':  'Warp Starfield',
    'matrix':     'Digital Rain',
    'glitch':     'Glitch Type',
    'typewriter': 'Typewriter',
    'fireworks':  'Fireworks',
    'synthwave':  'Synthwave',
    'plasma':     'Liquid Plasma',
    'rings':      'Neon Rings',
    'kaleido':    'Kaleidoscope',
}

THEME_PALETTES = {
    'cosmic': ['#8b5cf6', '#ec4899', '#22d3ee', '#f9a8d4'],
    'fire':   ['#ff9a3c', '#ff5722', '#ffd166', '#ff1744'],
    'ocean':  ['#22d3ee', '#3b82f6', '#a5f3fc', '#0ea5e9'],
    'neon':   ['#ff00ff', '#00ffff', '#39ff14', '#ffe600'],
    'sunset': ['#ff7e5f', '#feb47b', '#ff6a88', '#ffd670'],
    'forest': ['#34d399', '#a7f3d0', '#059669', '#d9f99d'],
    'mono':   ['#f5f5f5', '#cfcfcf', '#9e9e9e', '#ffffff'],
    'gold':   ['#f6d365', '#fda085', '#ffe29a', '#ff8c42'],
    'candy':  ['#ff9ff3', '#feca57', '#48dbfb', '#ff6b81'],
}

THEME_KEYWORDS = {
    'fire':   ('fire', 'burn', 'flame', 'lava', 'volcano', 'dragon', 'hot'),
    'ocean':  ('ocean', 'sea', 'water', 'rain', 'ice', 'aqua', 'wave', 'blue'),
    'cosmic': ('cosmic', 'space', 'galaxy', 'nebula', 'star', 'moon', 'astro', 'universe'),
    'neon':   ('neon', 'cyber', 'matrix', 'glitch', 'city', 'tokyo', 'tech', 'digital'),
    'sunset': ('sunset', 'dawn', 'dusk', 'warm', 'romantic', 'orange'),
    'forest': ('forest', 'jungle', 'leaf', 'nature', 'green', 'moss', 'garden'),
    'mono':   ('mono', 'black', 'white', 'grey', 'gray', 'minimal', 'noir'),
    'gold':   ('gold', 'golden', 'desert', 'royal', 'luxury', 'sun'),
    'candy':  ('candy', 'pink', 'sweet', 'pastel', 'kawaii', 'cute'),
}

ASPECTS = {'16:9': 16 / 9, '9:16': 9 / 16, '1:1': 1.0}
RES_LONG_SIDE = {'draft': 480, 'hd': 720, 'full': 1080}


# ----------------------------------------------------------------- helpers
def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ease_out(x):
    x = np.clip(x, 0, 1)
    return 1 - (1 - x) ** 3


def blur(img, sigma):
    if sigma <= 0.1:
        return img
    k = int(max(3, round(sigma * 3)) | 1)
    return cv2.GaussianBlur(img, (k, k), sigma, borderType=cv2.BORDER_REFLECT)


def screen(dst, layer, gain=1.0):
    a = np.clip(dst, 0, 1)
    b = np.clip(layer * gain, 0, 1)
    return 1.0 - (1.0 - a) * (1.0 - b)


def radial_field(h, w, cx, cy, rx, ry, power=2.0):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2)
    return np.clip(1.0 - d, 0, 1) ** power


def fbm_field(h, w, rng, octaves=5):
    """Cheap fractal noise field in [0,1]."""
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        res = 4 * 2 ** o
        base = rng.random((res, res)).astype(np.float32)
        up = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
        out += up * amp
        total += amp
        amp *= 0.55
    out /= total
    out -= out.min()
    return out / (out.max() + 1e-6)


def hex_rgb(s):
    s = s.lstrip('#')
    return np.array([int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], np.float32)


def even(x):
    return max(2, int(x) // 2 * 2)


def frand01(*parts):
    """Deterministic pseudo-random in [0,1) from arbitrary key parts."""
    key = ':'.join(str(p) for p in parts).encode()
    return (zlib.crc32(key) & 0xFFFFFFFF) / 0x100000000


def put_text_mask(h, w, ops):
    """Draw (text, org, scale, value, thickness) ops on a uint8 canvas -> float32 [0,1] mask."""
    m = np.zeros((h, w), np.uint8)
    for text, org, scale, val, thick in ops:
        cv2.putText(m, text, org, FONT, scale, int(np.clip(val, 0, 1) * 255), thick, cv2.LINE_AA)
    return m.astype(np.float32) / 255.0


def wrap_text(text, font, scale, thickness, max_w):
    words = text.split()
    lines, cur = [], ''
    for w in words:
        trial = (cur + ' ' + w).strip()
        if not cur or cv2.getTextSize(trial, font, scale, thickness)[0][0] <= max_w:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def fit_scale(text, font, thickness, max_w, start=1.4):
    s = start
    while s > 0.25 and cv2.getTextSize(text, font, s, thickness)[0][0] > max_w:
        s *= 0.92
    return s


# ----------------------------------------------------------------- config
def theme_from_prompt(prompt, explicit='auto'):
    if explicit and explicit != 'auto':
        return explicit
    low = ' ' + prompt.lower() + ' '
    best, best_hits = 'cosmic', 0
    for theme, kws in THEME_KEYWORDS.items():
        hits = sum(1 for k in kws if k in low)
        if hits > best_hits:
            best, best_hits = theme, hits
    if best_hits == 0:
        best = list(THEME_PALETTES)[zlib.crc32(prompt.encode() or b'x') % len(THEME_PALETTES)]
    return best


def size_for(aspect, res):
    long_side = RES_LONG_SIDE.get(res, 720)
    ar = ASPECTS.get(aspect, 16 / 9)
    if ar >= 1:
        return even(long_side), even(long_side / ar)
    return even(long_side * ar), even(long_side)


# ----------------------------------------------------------------- engine
class VideoGen:
    """Procedural prompt-to-video renderer. Call render_frame(i) in order."""

    def __init__(self, prompt='', style='particles', theme='auto', aspect='16:9',
                 dur=8.0, res='hd', seed=None, title='', soundtrack=True):
        self.prompt = (prompt or 'dream').strip()[:160] or 'dream'
        self.style = style if style in STYLES else 'particles'
        self.aspect = aspect if aspect in ASPECTS else '16:9'
        self.dur = float(np.clip(dur, 2.0, 15.0))
        self.soundtrack = bool(soundtrack)
        self.title = (title or '').strip()[:80]
        self.seed = int(seed) if seed is not None else zlib.crc32(self.prompt.encode()) & 0xFFFF
        self.theme = theme_from_prompt(self.prompt, theme)

        self.W, self.H = size_for(self.aspect, res)
        self.nframes = int(self.dur * FPS)
        self.i = 0

        self.rng = np.random.default_rng(self.seed)
        cols = THEME_PALETTES.get(self.theme, THEME_PALETTES['cosmic'])
        self.palette = [hex_rgb(c) for c in cols]
        self.bg = self.palette[0] * 0.05 + self.palette[1] * 0.02 + np.float32([0.008, 0.008, 0.014])

        y, x = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        self.xx, self.yy = x, y
        self.vig = (0.35 + 0.65 * radial_field(self.H, self.W, self.W / 2, self.H / 2,
                                               self.W * 0.95, self.H * 0.95, 1.1))[..., None]

        # shared slow noise, rolled per-frame for cheap motion
        self.noise = fbm_field(self.H // 2, self.W // 2, self.rng)

        # text overlay prep
        self._style_state = {}
        self._init_style()

    # ---- shared post -------------------------------------------------
    def _post(self, img, t, grain=0.012, bloom_gain=0.55, bloom_sigma=10):
        img = screen(img, blur(img, bloom_sigma), bloom_gain)
        img *= self.vig
        if grain > 0:
            g = np.random.default_rng((self.seed * 7919 + self.i) & 0xFFFFFFFF)
            img = img + g.normal(0, grain, (self.H, self.W, 1)).astype(np.float32)
        return np.clip(img, 0, 1)

    def _title_overlay(self, img, t):
        if not self.title:
            return img
        fade = smoothstep(0, 0.8, t) * (1 - smoothstep(self.dur - 0.9, self.dur - 0.15, t))
        if fade <= 0.01:
            return img
        scale = fit_scale(self.title, FONT, 2, int(self.W * 0.84), start=self.H / 420.0 + 0.6)
        thick = max(1, int(scale * 1.6))
        (tw, th), _ = cv2.getTextSize(self.title, FONT, scale, thick)
        x0, y0 = (self.W - tw) // 2, int(self.H * 0.86)
        layer = put_text_mask(self.H, self.W, [(self.title, (x0, y0), scale, 1.0, thick)])
        shadow = blur(layer, 6)[..., None]
        img = screen(img, shadow * fade, 0.9)
        img = screen(img, layer[..., None] * fade, 0.95)
        return img

    # ---- style init --------------------------------------------------
    def _init_style(self):
        s = self._style_state
        H, W, rng = self.H, self.W, self.rng

        if self.style == 'particles':
            n = int(np.clip(H * W / 1600, 350, 1100))
            s['n'] = n
            s['pos'] = np.stack([rng.uniform(0, W, n), rng.uniform(0, H, n)], 1).astype(np.float32)
            s['col'] = np.stack([self.palette[k % 4] for k in rng.integers(0, 4, n)]).astype(np.float32)
            s['sp'] = rng.uniform(0.4, 1.6, n).astype(np.float32)
            gw, gh = max(8, W // 24), max(8, H // 24)
            s['flow'] = fbm_field(gh, gw, rng) * TAU * 2.4
            s['gw'], s['gh'] = gw, gh
            s['trail'] = np.zeros((H, W, 3), np.float32)

        elif self.style == 'starfield':
            n = 700
            s['th'] = rng.uniform(0, TAU, n).astype(np.float32)
            s['r0'] = rng.uniform(0, 1, n).astype(np.float32)
            s['speed'] = rng.uniform(0.12, 0.5, n).astype(np.float32)
            s['tw'] = rng.uniform(0, TAU, n).astype(np.float32)

        elif self.style == 'fireworks':
            s['period'] = 1.15

        elif self.style == 'matrix':
            cw = max(10, W // 52)
            s['cw'] = cw
            s['ncols'] = W // cw + 1
            s['glyphs'] = np.array(list('0123456789ABCDEF#$%&@<>=+*/') +
                                   list('アイウエオカキクケコサシスセソ'))
            s['ph'] = rng.uniform(-H, 0, s['ncols']).astype(np.float32)
            s['spd'] = rng.uniform(0.55, 1.5, s['ncols']).astype(np.float32)

        elif self.style == 'waves':
            s['k'] = rng.uniform(0, TAU, 6).astype(np.float32)

        elif self.style == 'rings':
            s['ph'] = rng.uniform(0, 1, 7).astype(np.float32)

        elif self.style == 'kaleido':
            s['segs'] = int(rng.choice([8, 10, 12, 14]))

    # ---- styles ------------------------------------------------------
    def _frame_particles(self, t):
        s = self._style_state
        H, W = self.H, self.W
        dt = 1.0 / FPS
        pos, flow = s['pos'], s['flow']
        gh, gw = s['gh'], s['gw']
        gi = np.clip((pos[:, 1] / H * gh).astype(np.int32), 0, gh - 1)
        gj = np.clip((pos[:, 0] / W * gw).astype(np.int32), 0, gw - 1)
        ang = flow[gi, gj]
        vel = np.stack([np.cos(ang), np.sin(ang)], 1) * (s['sp'] * H * 0.22)[:, None]
        pos += vel * dt
        np.clip(pos[:, 0], -20, W + 20, out=pos[:, 0])
        np.clip(pos[:, 1], -20, H + 20, out=pos[:, 1])
        wrap = (pos[:, 0] < 0) | (pos[:, 0] > W) | (pos[:, 1] < 0) | (pos[:, 1] > H)
        pos[wrap, 0] = np.mod(pos[wrap, 0], W)
        pos[wrap, 1] = np.mod(pos[wrap, 1], H)

        s['trail'] *= 0.90
        xs = pos[:, 0].astype(np.int32) % W
        ys = pos[:, 1].astype(np.int32) % H
        np.add.at(s['trail'], (ys, xs), s['col'] * 0.85)

        img = self.bg[None, None, :] * np.ones((H, W, 3), np.float32)
        img = screen(img, blur(s['trail'], 1.1) * 1.7)
        img = screen(img, blur(s['trail'], 9.0) * 1.1)
        return img

    def _frame_nebula(self, t):
        H, W = self.H, self.W
        n1 = np.roll(self.noise, (int(t * 9) % (H // 2), int(t * 5) % (W // 2)), (0, 1))
        n1 = cv2.resize(n1, (W, H), interpolation=cv2.INTER_CUBIC)
        n2 = cv2.resize(np.roll(self.noise[::-1, ::-1], (int(-t * 6) % (H // 2), int(t * 3) % (W // 2)), (0, 1)),
                        (W, H), interpolation=cv2.INTER_CUBIC)
        a = smoothstep(0.35, 0.95, n1) ** 1.6
        b = smoothstep(0.30, 0.9, n2) ** 2.2
        img = self.bg[None, None, :] * np.ones((H, W, 3), np.float32)
        img += self.palette[0] * a[..., None] * 0.85
        img += self.palette[1] * b[..., None] * 0.7
        img += self.palette[2] * (a * b)[..., None] * 1.1

        # stars
        star_n = int(H * W / 5200)
        sx = (np.array([frand01(self.seed, 'sx', k) for k in range(star_n)]) * W).astype(np.int32)
        sy = (np.array([frand01(self.seed, 'sy', k) for k in range(star_n)]) * H).astype(np.int32)
        tw = np.array([0.5 + 0.5 * math.sin(t * 2.2 * frand01(self.seed, 'tw', k) * 3 + k)
                       for k in range(star_n)], np.float32)
        bright = (tw * smoothstep(0.25, 0.8, n1[sy, sx] * 0.6 + 0.4)).astype(np.float32)
        dots = np.zeros((H, W), np.float32)
        np.add.at(dots, (sy, sx), bright)
        img = screen(img, blur(dots, 1.3)[..., None] * self.palette[3], 1.6)
        return img

    def _frame_waves(self, t):
        H, W = self.H, self.W
        img = self.bg[None, None, :] * np.ones((H, W, 3), np.float32)
        for k in range(6):
            frac = 0.22 + 0.11 * k
            amp = H * (0.045 + 0.012 * k)
            freq = 0.0035 + 0.0009 * k
            yline = H * frac + np.sin(self.xx * freq + t * (0.7 + 0.17 * k) + self._style_state['k'][k]) * amp
            band = smoothstep(5.0, -5.0, self.yy - yline)
            col = self.palette[k % 4]
            img = img * (1 - band[..., None] * 0.55) + col * band[..., None] * (0.16 + 0.05 * k)
            crest = np.exp(-((self.yy - yline) / 2.6) ** 2)
            img = screen(img, col * crest[..., None], 1.15)
        return img

    def _frame_starfield(self, t):
        H, W = self.H, self.W
        s = self._style_state
        img = self.bg[None, None, :] * np.ones((H, W, 3), np.float32)
        rmax = math.hypot(W, H) * 0.62
        r = np.mod(s['r0'] + t * s['speed'], 1.0) ** 1.7 * rmax
        cx, cy = W / 2 + math.sin(t * 0.4) * W * 0.04, H / 2 + math.cos(t * 0.33) * H * 0.04
        x = cx + np.cos(s['th']) * r
        y = cy + np.sin(s['th']) * r * 0.92
        prev = np.maximum(r - s['speed'] * rmax * 0.06, 0)
        x2 = cx + np.cos(s['th']) * prev
        y2 = cy + np.sin(s['th']) * prev * 0.92
        glow = np.zeros((H, W, 3), np.float32)
        bright = ((r / rmax) ** 1.4 * (0.65 + 0.35 * np.sin(t * 3 + s['tw']))).astype(np.float32)
        for i in range(0, len(x), 3):  # streaks for the fast ones
            c = (self.palette[i % 4] * np.clip(bright[i] * 1.4, 0, 1)).astype(np.float32)
            cv2.line(glow, (int(x2[i]), int(y2[i])), (int(x[i]), int(y[i])), c.tolist(), 1, cv2.LINE_AA)
        img = screen(img, glow * 1.6)
        img = screen(img, blur(glow, 5.0) * 1.2)
        return img

    def _frame_matrix(self, t):
        H, W = self.H, self.W
        s = self._style_state
        cw, ch = s['cw'], int(s['cw'] * 1.35)
        img = self.bg[None, None, :] * np.ones((H, W, 3), np.float32)
        ops, heads = [], []
        for c in range(s['ncols']):
            y0 = s['ph'][c] + t * s['spd'][c] * H * 0.42
            y_head = y0 % (H + ch * 14) - ch * 7
            for k in range(16):
                gy = int(y_head - k * ch)
                if -ch < gy < H:
                    gi = int(abs(y_head / ch) - k)
                    g = s['glyphs'][int(frand01(self.seed, 'g', c, gi) * len(s['glyphs'])) % len(s['glyphs'])]
                    v = max(0.0, 1.0 - k / 16.0) ** 1.5
                    ops.append((g, (c * cw, gy + ch), cw / 22.0, v, 1))
            if 0 <= y_head < H:
                heads.append(('0', (c * cw, int(y_head) + ch), cw / 22.0, 1.0, 1))
        rain = put_text_mask(H, W, ops)
        head = put_text_mask(H, W, heads)
        img = screen(img, rain[..., None] * self.palette[0], 1.5)
        img = screen(img, rain[..., None] * self.palette[3], 0.35)
        img = screen(img, blur(head, 2)[..., None] * np.float32([0.9, 1.0, 0.9]), 1.2)
        return img

    def _frame_glitch(self, t):
        H, W = self.H, self.W
        text = self.prompt.upper()
        scale = fit_scale(text, FONT, 2, int(W * 0.86), start=H / 260.0 + 1.0)
        thick = max(2, int(scale * 2.2))
        lines = wrap_text(text, FONT, scale, thick, int(W * 0.86))[:4]
        total = sum(cv2.getTextSize(l, FONT, scale, thick)[0][1] + 14 for l in lines)
        y = int((H - total) / 2)
        ops = []
        for l in lines:
            (tw, th), _ = cv2.getTextSize(l, FONT, scale, thick)
            ops.append((l, ((W - tw) // 2, y + th), scale, 1.0, thick))
            y += th + 14
        lay = put_text_mask(H, W, ops)

        img = self.bg[None, None, :] * np.ones((H, W, 3), np.float32)
        f = int(t * FPS)
        # rgb split
        dx = int(2 + 5 * frand01(self.seed, 'sp', f))
        r = np.roll(lay, dx, axis=1)
        b = np.roll(lay, -dx, axis=1)
        img = screen(img, np.stack([r, lay * 0.92, b], -1) * self.palette[0] * 1.25, 1.0)
        img = screen(img, np.stack([r, lay * 0.92, b], -1) * 0.22, 1.0)
        # block displacement
        for k in range(7):
            if frand01(self.seed, 'gl', f, k) < 0.55:
                y0 = int(frand01(self.seed, 'gy', f, k) * H)
                hgt = int(6 + frand01(self.seed, 'gh', f, k) * H * 0.12)
                shift = int((frand01(self.seed, 'gx', f, k) - 0.5) * W * 0.18)
                band = slice(y0, min(H, y0 + hgt))
                img[band] = np.roll(img[band], shift, axis=1)
        # scanlines + flicker
        img *= (0.92 + 0.08 * ((self.yy.astype(np.int32) % 3) == 0))[..., None]
        img *= 0.94 + 0.06 * frand01(self.seed, 'fl', f)
        return img

    def _frame_typewriter(self, t):
        H, W = self.H, self.W
        n = self.noise
        m1 = cv2.resize(np.roll(n, (int(t * 6) % (H // 2), int(t * 10) % (W // 2)), (0, 1)), (W, H),
                        interpolation=cv2.INTER_CUBIC)
        img = self.bg[None, None, :] * np.ones((H, W, 3), np.float32)
        grad = smoothstep(0.25, 0.95, m1)[..., None]
        img += self.palette[0] * grad * 0.5
        img += self.palette[1] * (1 - grad) * 0.22

        text = self.prompt
        scale = fit_scale(text, FONT, 2, int(W * 0.8), start=H / 300.0 + 0.8)
        thick = max(1, int(scale * 1.8))
        lines = wrap_text(text, FONT, scale, thick, int(W * 0.8))[:5]
        total_chars = sum(len(l) for l in lines)
        shown = int(ease_out(t / self.dur * 1.25) * total_chars)
        lh = int(cv2.getTextSize('Ag', FONT, scale, thick)[0][1] * 1.6)
        y = int((H - lh * len(lines)) / 2)
        left = shown
        for l in lines:
            take = max(0, min(len(l), left))
            left -= take
            seg = l[:take]
            if seg:
                (tw, th), _ = cv2.getTextSize(seg, FONT, scale, thick)
                x0 = (W - tw) // 2
                lay = put_text_mask(H, W, [(seg, (x0, y + th), scale, 1.0, thick)])
                img = screen(img, blur(lay, 7)[..., None] * self.palette[2], 0.8)
                img = screen(img, lay[..., None], 0.96)
                if 0 < take < len(l) or left == 0:
                    if (t * 2.4) % 1.0 < 0.55:
                        cx = x0 + tw + 6
                        cv2.rectangle(img, (cx, y), (cx + max(4, thick * 2), y + th),
                                      self.palette[3].tolist(), -1)
            y += lh
        return img

    def _frame_fireworks(self, t):
        H, W = self.H, self.W
        img = self.bg[None, None, :] * np.ones((H, W, 3), np.float32)
        glow = np.zeros((H, W, 3), np.float32)
        period = self._style_state['period']
        k0 = int(t / period)
        for kb in range(k0 - 1, k0 + 2):
            tb = kb * period + frand01(self.seed, 'bt', kb) * 0.35
            age = t - tb
            if not (0.02 < age < 2.2):
                continue
            cx = (0.12 + 0.76 * frand01(self.seed, 'bx', kb)) * W
            cy = (0.18 + 0.5 * frand01(self.seed, 'by', kb)) * H
            col = self.palette[int(frand01(self.seed, 'bc', kb) * 4) % 4]
            m = 90
            th = np.array([frand01(self.seed, 'ft', kb, j) * TAU for j in range(m)], np.float32)
            sp = np.array([0.25 + 0.75 * frand01(self.seed, 'fs', kb, j) for j in range(m)], np.float32)
            rr = sp * H * 0.34 * (1 - math.exp(-age * 3.2))
            px = cx + np.cos(th) * rr
            py = cy + np.sin(th) * rr + 0.22 * H * age * age * 0.5
            fade = max(0.0, 1 - age / 2.2) ** 1.4
            for j in range(m):
                x, y = int(px[j]), int(py[j])
                if 0 <= x < W and 0 <= y < H:
                    v = float(fade * (0.5 + 0.5 * frand01(self.seed, 'fv', kb, j)))
                    cv2.circle(glow, (x, y), 1, (col * v).tolist(), -1, cv2.LINE_AA)
            # launch streak
            if age < 0.5:
                cv2.line(glow, (int(cx), int(H)), (int(cx), int(cy + age * H * 0.2)),
                         (col * 0.5).tolist(), 1, cv2.LINE_AA)
        img = screen(img, glow * 1.7)
        img = screen(img, blur(glow, 7.0) * 1.5)
        return img

    def _frame_synthwave(self, t):
        H, W = self.H, self.W
        img = np.zeros((H, W, 3), np.float32)
        g = (self.yy / H)[..., None]
        img += self.bg * (1 - g) + self.palette[0] * g * 0.35

        # sun
        cx, cy = W / 2, int(H * 0.52)
        R = int(H * 0.26)
        sun = np.clip(1 - np.sqrt((self.xx - cx) ** 2 + (self.yy - cy) ** 2) / R, 0, 1) ** 0.6
        stripes = smoothstep(0.35, 0.65, np.abs(np.sin(self.yy * 0.045 + t * 0.8)))
        sun_mask = (sun > 0.02).astype(np.float32)[..., None]
        img = screen(img, self.palette[1] * sun[..., None] * (0.4 + 0.6 * stripes[..., None]) * sun_mask)

        # mountains
        for lay, (fr, amp, base, dim) in enumerate([(0.004, 0.10, 0.52, 0.35), (0.008, 0.07, 0.60, 0.7)]):
            ridge = base * H + np.sin(self.xx[0] * fr * 60 + lay * 2 + t * 0.2) * H * amp \
                    + np.sin(self.xx[0] * fr * 170 + lay) * H * amp * 0.4
            mask = smoothstep(2.0, -2.0, self.yy - ridge[None, :])
            img = img * (1 - mask[..., None] * dim) + self.palette[0] * mask[..., None] * dim * 0.16

        # perspective grid
        horizon = H * 0.62
        yy = np.clip(self.yy - horizon, 0.01, None)
        grid = np.zeros((H, W), np.float32)
        for k in range(14):
            z = np.mod(k * 0.5 + t * 0.55, 7.0) + 0.25
            yl = horizon + H * 0.16 / z
            line = np.exp(-((self.yy - yl) / 1.8) ** 2) * (self.yy > horizon)
            grid += line
        for k in range(-12, 13):
            xline = W / 2 + k * W * 0.085
            slope = (self.xx - W / 2) * 1.4
            line = np.exp(-((self.xx - (xline + slope * (self.yy - horizon) / (H * 0.55) * 0)) / 1.6) ** 2)
            grid += line * (self.yy > horizon) * smoothstep(0, 0.2, (self.yy - horizon) / (H * 0.4))
        img = screen(img, self.palette[2] * grid[..., None] * 0.6)
        return img

    def _frame_plasma(self, t):
        H, W = self.H, self.W
        x, y = self.xx * 0.011, self.yy * 0.011
        v = (np.sin(x * 2.2 + t * 0.9) + np.sin(y * 1.8 - t * 0.7)
             + np.sin((x + y) * 1.5 + t * 0.5) + np.sin(np.sqrt(x * x + y * y) * 2.6 - t * 1.1))
        v = (v + 4) / 8
        n = cv2.resize(np.roll(self.noise, (int(t * 7) % (H // 2), int(t * 4) % (W // 2)), (0, 1)), (W, H),
                       interpolation=cv2.INTER_CUBIC)
        v = np.clip(v * 0.8 + n * 0.35, 0, 1)
        img = self.palette[0] * (1 - v)[..., None] * 0.6 + self.palette[1] * v[..., None] * 0.9
        img += self.palette[2] * np.clip(v - 0.62, 0, 1)[..., None] * 1.6
        img += self.palette[3] * np.clip(v - 0.82, 0, 1)[..., None] * 1.4
        img += self.bg
        return img

    def _frame_rings(self, t):
        H, W = self.H, self.W
        img = self.bg[None, None, :] * np.ones((H, W, 3), np.float32)
        glow = np.zeros((H, W, 3), np.float32)
        cx, cy = W / 2 + math.sin(t * 0.35) * W * 0.05, H / 2 + math.cos(t * 0.28) * H * 0.05
        rmax = math.hypot(W, H) * 0.62
        for k in range(7):
            r = np.mod(self._style_state['ph'][k] + t * 0.16, 1.0) * rmax
            if r < 6:
                continue
            fade = 1 - r / rmax
            col = self.palette[k % 4] * (0.4 + 0.6 * fade)
            cv2.circle(glow, (int(cx), int(cy)), int(r), col.tolist(), 2, cv2.LINE_AA)
        # floating dots
        for k in range(26):
            a = frand01(self.seed, 'da', k) * TAU + t * (0.12 + 0.1 * frand01(self.seed, 'ds', k))
            rr = (0.18 + 0.75 * frand01(self.seed, 'dr', k)) * min(W, H) * 0.5
            x = int(cx + math.cos(a) * rr * 1.1)
            y = int(cy + math.sin(a) * rr * 0.85)
            cv2.circle(glow, (x, y), 2, (self.palette[k % 4] * 0.8).tolist(), -1, cv2.LINE_AA)
        img = screen(img, glow * 1.5)
        img = screen(img, blur(glow, 8.0) * 1.4)
        return img

    def _frame_kaleido(self, t):
        H, W = self.H, self.W
        cx, cy = W / 2, H / 2
        dx, dy = self.xx - cx, self.yy - cy
        r = np.sqrt(dx * dx + dy * dy) / (min(W, H) * 0.5) + 1e-5
        th = np.arctan2(dy, dx)
        seg = TAU / self._style_state['segs']
        th2 = np.abs((th % seg) - seg / 2)
        u, v = th2 * 2.2, r * 2.4
        val = (np.sin(u * 3 + v * 2.2 - t * 0.9) + np.sin(v * 3.4 - u * 1.7 + t * 0.6)
               + np.sin((u + v) * 2.1 + t * 0.4))
        val = (val + 3) / 6
        img = self.palette[0] * (1 - val)[..., None] * 0.7 + self.palette[1] * val[..., None] * 0.8
        img += self.palette[2] * np.clip(val - 0.6, 0, 1)[..., None] * 1.5
        img += self.bg
        img *= (1 - smoothstep(0.85, 1.35, r))[..., None] * 0.8 + 0.2
        return img

    # ---- main --------------------------------------------------------
    def render_frame(self, i):
        self.i = i
        t = i / FPS
        fn = getattr(self, f'_frame_{self.style}', self._frame_particles)
        img = fn(t)
        img = self._post(img, t)
        img = self._title_overlay(img, t)
        return img

    @property
    def frame_count(self):
        return self.nframes


# ----------------------------------------------------------------- audio
def write_audio(path, dur, seed=0, sr=48000):
    """Synthesised score: sub drone + shimmer pad + riser + impact + bells."""
    n = int(dur * sr)
    t = np.linspace(0, dur, n, endpoint=False)
    rng = np.random.default_rng(seed)
    f0 = 44 + 8 * smoothstep(0, dur, t)
    drone = 0.5 * np.sin(TAU * np.cumsum(f0) / sr) + 0.22 * np.sin(TAU * np.cumsum(f0 * 1.5) / sr)
    pad = np.zeros(n)
    for k, (f, a) in enumerate([(110, 0.20), (164.8, 0.14), (220, 0.10), (329.6, 0.07), (440, 0.05)]):
        vib = 1 + 0.0025 * np.sin(TAU * (0.13 + 0.05 * k) * t + k)
        pad += a * np.sin(TAU * f * t * vib + k * 1.7)
    pad *= smoothstep(0.06 * dur, 0.6 * dur, t) * (0.6 + 0.4 * smoothstep(0.55 * dur, 0.95 * dur, t))
    noise = np.convolve(rng.normal(0, 1, n), np.ones(24) / 24, mode='same')
    riser = noise * smoothstep(0.25 * dur, 0.62 * dur, t) * (1 - smoothstep(0.62 * dur, 0.78 * dur, t)) * 0.5
    imp_t = np.clip(t - dur * 0.58, 0, None)
    imp = np.exp(-imp_t * 2.6) * np.sin(TAU * 62 * imp_t) * 0.55 * (t > dur * 0.58)
    bells = np.zeros(n)
    for i in range(int(26 * dur / 8)):
        st = rng.uniform(0.1 * dur, 0.94 * dur)
        f = rng.choice([880, 1174.7, 1318.5, 1760, 2093, 2637])
        idx = int(st * sr)
        L = min(int(0.5 * sr), n - idx)
        if L <= 0:
            continue
        tt = np.arange(L) / sr
        bells[idx:idx + L] += np.sin(TAU * f * tt) * np.exp(-tt * 7.5) * rng.uniform(0.03, 0.09)
    mix = drone * (0.55 + 0.35 * smoothstep(0, dur, t)) + pad + riser + imp + bells
    mix *= smoothstep(0, 0.06 * dur, t) * (1 - smoothstep(0.91 * dur, dur, t))
    mix = np.tanh(mix * 1.1) * 0.85
    st = np.stack([mix, np.roll(mix, int(0.011 * sr))], 1)
    pcm = (np.clip(st, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, 'wb') as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(pcm.tobytes())


# ----------------------------------------------------------------- encode
def encode(gen: VideoGen, out_path, progress=None, preset='faster', crf=19, thumb_path=None):
    """Render all frames to MP4 (optionally with synthesised score + poster)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    tmp = out_path + '.silent.mp4'
    cmd = [ff, '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{gen.W}x{gen.H}',
           '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', preset, '-crf', str(crf),
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-an', tmp]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    n = gen.frame_count
    for i in range(n):
        f = gen.render_frame(i)
        if thumb_path and i == int(n * 0.45):
            cv2.imwrite(thumb_path, cv2.cvtColor((f * 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
        p.stdin.write((f * 255).astype(np.uint8).tobytes())
        if progress and (i % 5 == 0 or i == n - 1):
            progress(i / n * 0.97)
    p.stdin.close()
    err = p.stderr.read().decode()[-800:]
    p.wait()
    if p.returncode != 0:
        raise RuntimeError(f'ffmpeg failed: {err}')

    if gen.soundtrack:
        wav = out_path + '.wav'
        write_audio(wav, gen.dur, gen.seed)
        cmd = [ff, '-y', '-i', tmp, '-i', wav, '-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k',
               '-shortest', '-movflags', '+faststart', out_path]
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        os.remove(wav)
        os.remove(tmp)
        if r.returncode != 0:
            raise RuntimeError(f'mux failed: {r.stderr.decode()[-600:]}')
    else:
        os.replace(tmp, out_path)

    if progress:
        progress(1.0)
    return out_path


# ----------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description='Prompt video generator')
    ap.add_argument('--prompt', type=str, default='dream beyond the stars')
    ap.add_argument('--style', type=str, default='particles', choices=list(STYLES))
    ap.add_argument('--theme', type=str, default='auto', choices=['auto'] + list(THEME_PALETTES))
    ap.add_argument('--aspect', type=str, default='16:9', choices=list(ASPECTS))
    ap.add_argument('--dur', type=float, default=8.0)
    ap.add_argument('--res', type=str, default='hd', choices=list(RES_LONG_SIDE))
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--title', type=str, default='')
    ap.add_argument('--no-audio', action='store_true')
    ap.add_argument('--out', type=str, default='work/generated/clip.mp4')
    ap.add_argument('--preview', action='store_true', help='contact sheet -> work/preview_sheet.jpg')
    ap.add_argument('--list', action='store_true', help='list styles and themes')
    args = ap.parse_args()

    if args.list:
        print('styles:')
        for k, v in STYLES.items():
            print(f'  {k:10s} {v}')
        print('themes:', ', '.join(['auto'] + list(THEME_PALETTES)))
        return

    gen = VideoGen(prompt=args.prompt, style=args.style, theme=args.theme, aspect=args.aspect,
                   dur=args.dur, res=args.res, seed=args.seed, title=args.title,
                   soundtrack=not args.no_audio)
    print(f'[{gen.style}] theme={gen.theme} seed={gen.seed} {gen.W}x{gen.H} {gen.dur}s')

    if args.preview:
        tiles = []
        times = np.linspace(0, gen.dur * 0.97, 12)
        for t in times:
            f = gen.render_frame(int(t * FPS))
            f = (f * 255).astype(np.uint8)
            f = cv2.resize(f, (256, 256 * gen.H // gen.W))
            cv2.putText(f, f'{t:.1f}s', (6, 18), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(f)
        rows = [np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]
        sheet = np.vstack(rows)
        os.makedirs('work', exist_ok=True)
        cv2.imwrite('work/preview_sheet.jpg', cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        print('preview -> work/preview_sheet.jpg', sheet.shape)
        return

    def pr(v):
        print(f'  render {v * 100:5.1f}%', flush=True)

    encode(gen, args.out, progress=pr)
    print('video ->', args.out, f'{os.path.getsize(args.out) / 1e6:.2f} MB')


if __name__ == '__main__':
    main()
