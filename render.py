"""
Cosmic Transformation — 10s cinematic VFX renderer.

Renders a 9:16 vertical video from the hero photo + AI nebula/portal plates:
frame-by-frame NumPy/OpenCV compositing streamed straight into ffmpeg.

    python render.py --preview            # contact sheet of key times (fast, low res)
    python render.py --out cosmic_1080.mp4 --res 1080
"""
import argparse
import math
import os
import subprocess
import sys

import cv2
import imageio_ffmpeg
import numpy as np

cv2.setNumThreads(4)
FPS = 30
DUR = 10.0
TAU = math.pi * 2

# ----------------------------------------------------------------------------- helpers
def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ease_out(x):
    x = np.clip(x, 0, 1)
    return 1 - (1 - x) ** 3


def ease_in_out(x):
    x = np.clip(x, 0, 1)
    return np.where(x < 0.5, 4 * x ** 3, 1 - (-2 * x + 2) ** 3 / 2)


def blur(img, sigma):
    if sigma <= 0.1:
        return img
    k = int(max(3, round(sigma * 3)) | 1)
    return cv2.GaussianBlur(img, (k, k), sigma, borderType=cv2.BORDER_REFLECT)


def add_glow(dst, layer, gain=1.0):
    dst += layer * gain
    return dst


def screen(dst, layer, gain=1.0):
    a = np.clip(dst, 0, 4)
    b = np.clip(layer * gain, 0, 4)
    dst[...] = 1.0 - (1.0 - np.clip(a, 0, 1)) * (1.0 - np.clip(b, 0, 1))
    return dst


def radial_field(h, w, cx, cy, rx, ry, power=2.0):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2)
    return np.clip(1.0 - d, 0, 1) ** power


def fbm_field(h, w, rng, octaves=5):
    """Cheap fractal noise field in [0,1]."""
    out = np.zeros((h, w), np.float32)
    amp = 1.0
    total = 0.0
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


# ----------------------------------------------------------------------------- assets
class Assets:
    def __init__(self, res, seed=7):
        self.res = res
        self.W = int(round(res * 9 / 16))
        self.H = res
        W, H = self.W, self.H
        rng = np.random.default_rng(seed)
        self.rng = rng
        sc = (res * 9 / 16) / 1080.0

        # ---- hero cutout -> full-canvas premultiplied RGBA -----------------
        hero = cv2.cvtColor(cv2.imread('assets/hero.jpg'), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        alpha = cv2.imread('assets/matte.png', cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        hero = cv2.GaussianBlur(hero, (0, 0), 0.6)
        # gentle cinematic contrast on the subject only
        hero = np.clip((hero - 0.5) * 1.06 + 0.5, 0, 1)
        HS = 1.72 * sc
        HW, HH = int(900 * HS), int(1600 * HS)
        hero_s = cv2.resize(hero, (HW, HH), interpolation=cv2.INTER_CUBIC)
        alpha_s = cv2.resize(alpha, (HW, HH), interpolation=cv2.INTER_CUBIC)
        # unsharp for the upscaled subject
        hero_s = np.clip(hero_s + (hero_s - cv2.GaussianBlur(hero_s, (0, 0), 1.6)) * 0.55, 0, 1)

        ox, oy = int(W / 2 - 560 * HS), int(420 * sc - 710 * HS)
        self.hero_canvas = np.zeros((H, W, 3), np.float32)
        self.alpha_canvas = np.zeros((H, W), np.float32)
        x0, y0 = max(0, ox), max(0, oy)
        x1, y1 = min(W, ox + HW), min(H, oy + HH)
        sx0, sy0 = x0 - ox, y0 - oy
        self.hero_canvas[y0:y1, x0:x1] = hero_s[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]
        self.alpha_canvas[y0:y1, x0:x1] = alpha_s[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]

        # rim / edge mask of the subject (for cosmic edge light)
        a8 = (self.alpha_canvas * 255).astype(np.uint8)
        er = cv2.erode(a8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        self.edge = np.clip(a8.astype(np.float32) - er.astype(np.float32), 0, 255) / 255.0
        self.edge_soft = blur(self.edge, 6 * sc)

        # ---- photo plate (the real world, same transform as the subject) ---
        MF = np.float32([[1, 0, ox], [0, 1, oy]])
        self.photo = cv2.warpAffine(hero_s, MF, (W, H), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REFLECT_101)

        # ---- nebula plate --------------------------------------------------
        neb = cv2.cvtColor(cv2.imread('assets/nebula_plate.png'), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        neb = cv2.resize(neb, (int(W * 1.45), int(H * 1.45)), interpolation=cv2.INTER_CUBIC)
        self.nebula_big = neb
        neb2 = cv2.resize(neb, (int(W * 0.95), int(H * 0.95)), interpolation=cv2.INTER_AREA)
        self.nebula_small = np.clip(neb2 * 1.15, 0, 1)

        # ---- portal --------------------------------------------------------
        por = cv2.cvtColor(cv2.imread('assets/portal_ring.png'), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        por = cv2.resize(por, (int(W * 1.9), int(W * 1.9)), interpolation=cv2.INTER_CUBIC)
        # keep only luminous content (it sits on black)
        self.portal_big = np.clip(por * 1.25, 0, 1)

        # ---- burn / dissolve noise fields ----------------------------------
        self.burn_field = fbm_field(H // 4, W // 4, rng, 5)
        self.burn_field = cv2.resize(self.burn_field, (W, H), interpolation=cv2.INTER_CUBIC)
        self.burn_field = (self.burn_field - 0.5) * 2.0

        self.dissolve_field = fbm_field(H // 3, W // 3, rng, 4)
        self.dissolve_field = cv2.resize(self.dissolve_field, (W, H), interpolation=cv2.INTER_CUBIC)
        self.dissolve_field2 = fbm_field(H // 2, W // 2, rng, 3)
        self.dissolve_field2 = cv2.resize(self.dissolve_field2, (W, H), interpolation=cv2.INTER_CUBIC)

        self.grain = [rng.normal(0, 1, (H, W, 1)).astype(np.float32) for _ in range(6)]

        # ---- geometry anchors (canvas coords) ------------------------------
        def cx_of(hx):
            return hx * HS + ox

        def cy_of(hy):
            return hy * HS + oy

        self.cx = W * 0.5
        self.head_top = cy_of(710)
        self.chest = cy_of(830)
        self.hips = self.hip = cy_of(1075)
        self.feet = cy_of(1316)
        self.torso = (self.head_top + self.feet) * 0.52
        self.face_box = (int(cx_of(505)), int(cy_of(725)), int(cx_of(585)), int(cy_of(815)))
        self.hand_l = (cx_of(472), cy_of(1040))
        self.hand_r = (cx_of(650), cy_of(1030))

        # ---- vignette ------------------------------------------------------
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
        self.vignette = np.clip(1.12 - 0.42 * np.clip(r - 0.35, 0, 3) ** 1.5, 0.25, 1.0)[..., None]
        self.soft_mask = np.clip(1.18 - 0.55 * np.clip(r - 0.2, 0, 3) ** 1.4, 0.0, 1.0).astype(np.float32)

        # ---------------- particle systems (deterministic) ------------------
        # starfield
        n = 620
        self.stars = dict(
            x=rng.random(n) * W, y=rng.random(n) * H,
            r=(0.6 + rng.random(n) ** 2 * 1.9) * sc,
            ph=rng.random(n) * TAU, sp=(0.6 + rng.random(n) * 2.4),
            c=rng.random(n), drift=6 * sc + rng.random(n) * 14 * sc,
        )
        # orbiters around the body
        n = 150
        self.orbit = dict(
            rad=(90 + rng.random(n) ** 0.8 * 300) * sc,
            sq=0.22 + rng.random(n) * 0.5,
            tilt=rng.normal(0, 0.35, n),
            sp=(0.5 + rng.random(n) * 1.9) * np.where(rng.random(n) < 0.5, 1, -1),
            ph=rng.random(n) * TAU,
            size=(1.1 + rng.random(n) ** 2 * 3.2) * sc,
            c=rng.random(n),
            yc=rng.normal(0, 170 * sc, n),
        )
        # ambient dust
        n = 260
        self.dust = dict(
            x=rng.random(n) * W, y=rng.random(n) * H,
            sp=10 * sc + rng.random(n) * 40 * sc,
            ph=rng.random(n) * TAU, r=(0.7 + rng.random(n) * 1.8) * sc,
            c=rng.random(n),
        )
        # inflow streams (4-6s)
        n = 210
        self.inflow = dict(
            ang=rng.random(n) * TAU,
            R0=(520 + rng.random(n) * 620) * sc,
            t0=3.2 + rng.random(n) * 2.4,
            dur=0.7 + rng.random(n) * 1.1,
            wob=rng.normal(0, 0.35, n),
            size=(1.2 + rng.random(n) ** 2 * 3.0) * sc,
            c=rng.random(n),
        )
        # stardust burst (6-8s)
        n = 320
        self.burst = dict(
            ang=rng.random(n) * TAU,
            sp=(420 + rng.random(n) ** 0.7 * 1500) * sc,
            t0=5.85 + rng.random(n) * 1.1,
            life=1.5 + rng.random(n) * 1.9,
            size=(1.2 + rng.random(n) ** 2 * 3.6) * sc,
            c=rng.random(n),
        )
        # body dissolve particles: born on the rising conversion front
        n = 340
        t0 = 5.94 + rng.random(n) ** 1.15 * 2.2
        leg_u = ease_in_out(smoothstep(5.95, 8.05, t0))
        front0 = self.feet - (self.feet - self.hip + 90 * sc) * leg_u
        half = 118 * sc
        self.diss = dict(
            t0=t0,
            x0=W * 0.5 + rng.normal(0, 0.45, n).clip(-1, 1) * half,
            y0=front0 + rng.normal(0, 26 * sc, n),
            vy=-(150 + rng.random(n) ** 0.8 * 330) * sc,
            vx=rng.normal(0, 55 * sc, n),
            amp=(5 + rng.random(n) * 30) * sc,
            fr=1.4 + rng.random(n) * 3.4,
            ph=rng.random(n) * TAU,
            life=1.15 + rng.random(n) * 1.9,
            size=(1.1 + rng.random(n) ** 2 * 3.4) * sc,
            c=rng.random(n),
        )
        # light rays
        n = 26
        self.rays = dict(ang=rng.random(n) * TAU, w=0.02 + rng.random(n) * 0.07,
                         sp=rng.normal(0, 0.12, n), ph=rng.random(n) * TAU,
                         L=(0.55 + rng.random(n) * 0.85), c=rng.random(n))


PALETTE = np.array([
    [0.55, 0.75, 1.00],   # electric blue
    [0.72, 0.45, 1.00],   # violet
    [1.00, 0.45, 0.85],   # magenta / pink
    [0.45, 0.95, 1.00],   # cyan
    [1.00, 0.90, 0.98],   # white pink
], np.float32)


def pal(c, arr=PALETTE):
    i = np.clip((c * len(arr)).astype(int), 0, len(arr) - 1)
    return arr[i]


# ----------------------------------------------------------------------------- frame
class Scene:
    def __init__(self, res):
        self.res = res
        self.A = Assets(res)
        self.W, self.H = self.A.W, self.A.H
        self.sc = self.W / 1080.0

    # ---------------------------------------------------------------- base bg
    def background(self, t):
        A, W, H, sc = self.A, self.W, self.H, self.sc
        u = float(smoothstep(0.35, 3.2, t))
        # --- nebula, slowly rotating + zooming
        ang = -2.2 * t
        zoom = 1.0 + 0.045 * t
        M = cv2.getRotationMatrix2D((A.nebula_big.shape[1] / 2, A.nebula_big.shape[0] / 2), ang, zoom)
        M[0, 2] += (A.nebula_big.shape[1] - W) / 2 * 0.5 + math.sin(t * 0.6) * 8 * sc
        M[1, 2] += (A.nebula_big.shape[0] - H) / 2 * 0.5 + math.cos(t * 0.5) * 10 * sc
        neb = cv2.warpAffine(A.nebula_big, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        # second, slower layer for depth
        M2 = cv2.getRotationMatrix2D((A.nebula_small.shape[1] / 2, A.nebula_small.shape[0] / 2), 1.6 * t, 1.0 + 0.03 * t)
        M2[0, 2] += (W - A.nebula_small.shape[1]) / 2 - math.sin(t * 0.4) * 14 * sc
        M2[1, 2] += (H - A.nebula_small.shape[0]) / 2 + math.cos(t * 0.33) * 16 * sc
        neb2 = cv2.warpAffine(A.nebula_small, M2, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        base = neb * (0.20 + 0.52 * u) + neb2 * (0.05 + 0.20 * u)
        # extra bloom-up at the very end
        end = float(smoothstep(8.6, 10.0, t))
        base = base * (1.0 + 0.45 * end)

        # --- the real world, burning away
        if t < 3.4:
            n = A.burn_field
            uu = float(smoothstep(0.3, 3.1, t))
            w = np.clip(1.0 - (uu * 1.55 - 0.55 * (1 - n) - 0.10), 0, 1)[..., None]
            ph = A.photo.copy()
            # darken + desaturate as the cosmos takes over
            g = ph.mean(2, keepdims=True)
            ph = ph * (1 - 0.55 * uu) + (ph * 0.55 + g * 0.45) * (0.0)
            ph = np.clip(ph * (1 - 0.45 * uu) + g * (0.30 * uu), 0, 1)
            base = base * (1 - w) + ph * w
            # burning edge glow
            edge = np.clip(cv2.Laplacian(w[..., 0], cv2.CV_32F), 0, 1)
            edge = blur(np.abs(edge), 5 * sc)[..., None]
            base += edge * np.array([0.85, 0.45, 1.0], np.float32) * (0.9 * uu * (1 - uu) * 4)
        return base

    # ---------------------------------------------------------------- portal
    def portal(self, t, base):
        A, W, H, sc = self.A, self.W, self.H, self.sc
        if t < 3.75:
            return base
        open_ = float(smoothstep(3.8, 5.9, t))
        sca = (0.16 + 0.36 * ease_out(open_)) * (1.0 + 0.10 * float(smoothstep(7.5, 10, t)))
        ang = 26 * t + 40 * open_
        src = A.portal_big
        M = cv2.getRotationMatrix2D((src.shape[1] / 2, src.shape[0] / 2), ang, sca)
        # place centre behind the torso
        M[0, 2] += W * 0.5 - src.shape[1] / 2
        M[1, 2] += A.torso + 40 * sc - src.shape[0] / 2 + math.sin(t * 1.4) * 6 * sc
        por = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        # mask the ring so it lives behind the subject, dimmer at the very centre
        intensity = (0.14 + 0.42 * open_) * (0.95 + 0.18 * float(smoothstep(8.2, 9.4, t)))
        intensity *= 1.0 - 0.65 * float(smoothstep(9.45, 9.95, t))
        flash = float(smoothstep(3.9, 4.35, t)) * (1 - float(smoothstep(4.35, 5.2, t))) * 0.7
        base += por * intensity
        if flash > 0:
            m = blur((por.max(2) > 0.05).astype(np.float32), 40 * sc)[..., None]
            base += flash * np.array([0.5, 0.7, 1.0], np.float32) * m
        return base

    # ---------------------------------------------------------------- person
    def person(self, t, base, fx):
        A, W, H, sc = self.A, self.W, self.H, self.sc
        # lift
        lift = -190 * sc * float(ease_in_out(smoothstep(3.8, 6.6, t)))
        sway_x = 5 * sc * math.sin(2.0 * t) * float(smoothstep(3.8, 5.0, t))
        sway_y = 6 * sc * math.sin(1.55 * t + 0.6) * float(smoothstep(3.8, 5.0, t))
        dx, dy = sway_x, lift + sway_y

        # breathing / cosmic wind on the body (subtle non-rigid warp)
        wind = float(smoothstep(2.0, 3.2, t)) * float(1.0 - 0.4 * smoothstep(8.0, 9.5, t))
        if wind > 0.01:
            amp = 3.4 * sc * wind
            gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
            sx = dx + amp * np.sin(gy / (46 * sc) + t * 5.0) * (0.35 + 0.65 * smoothstep(650, 950, gy))
            sy = dy + amp * 0.6 * np.sin(gx / (60 * sc) + t * 4.1)
            pm = cv2.remap(A.hero_canvas, (gx - sx), (gy - sy), cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT)
            pa = cv2.remap(A.alpha_canvas, (gx - sx), (gy - sy), cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT)
            ed = cv2.remap(A.edge_soft, (gx - sx), (gy - sy), cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT)
        else:
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            pm = cv2.warpAffine(A.hero_canvas, M, (W, H), borderMode=cv2.BORDER_CONSTANT)
            pa = cv2.warpAffine(A.alpha_canvas, M, (W, H), borderMode=cv2.BORDER_CONSTANT)
            ed = cv2.warpAffine(A.edge_soft, M, (W, H), borderMode=cv2.BORDER_CONSTANT)

        # ---- dissolve (lower body -> particles, then the whole body -> light)
        yy = np.mgrid[0:H, 0:W][0].astype(np.float32)
        leg_u = float(ease_in_out(smoothstep(5.95, 8.05, t)))
        front = A.feet - (A.feet - A.hip + 90 * sc) * leg_u
        n = A.dissolve_field
        n2 = A.dissolve_field2
        turb = (200 * sc * (n - 0.5) + 95 * sc * (n2 - 0.5)) * (0.45 + leg_u)
        keep = np.clip((front + turb - yy) / (95 * sc), 0, 1)
        # keep the face/head fully intact for as long as possible
        fx0, fy0, fx1, fy1 = A.face_box
        head_keep = np.zeros((H, W), np.float32)
        head_keep[max(0, fy0 - 90):fy1 + 40, max(0, fx0 - 40):fx1 + 40] = 1.0
        keep = np.maximum(keep, blur(head_keep, 8 * sc))
        alpha = pa * keep
        fade_all = float(smoothstep(9.42, 9.97, t))
        alpha = alpha * (1 - 0.96 * fade_all)

        # ---- emissive grade: he becomes a radiant cosmic being
        e = float(smoothstep(4.2, 8.6, t))
        lum = pm.mean(2, keepdims=True)
        emissive = np.clip(pm * (0.35 + 0.75 * e), 0, 1) + np.array([0.18, 0.13, 0.38], np.float32) * (
            e * (0.20 + 0.55 * lum))
        pm2 = np.clip(pm * (1 - 0.18 * e) + emissive * (0.18 * e), 0, 1.4)
        if e > 0.01:
            sheen = radial_field(H, W, W * 0.5 + dx, A.chest + dy, W * 0.55, H * 0.30, 1.6)
            pm2 = pm2 + (sheen * (0.42 * e))[..., None] * np.array([0.55, 0.42, 1.0], np.float32)

        # ---- rim light (cyan/violet) growing over time
        rim = ed * (0.12 + 0.55 * float(smoothstep(1.0, 5.2, t)) + 0.40 * e)
        # fake directional light: strongest on the left/inner edge (portal on his right)
        xxr = np.mgrid[0:H, 0:W][1].astype(np.float32)
        dirw = 0.55 + 0.65 * np.clip(1.0 - np.abs(xxr - (W * 0.5 + dx)) / (W * 0.55), 0, 1)
        rim = rim * dirw
        rim_col = (0.40 * PALETTE[3] + 0.35 * PALETTE[1] + 0.25 * PALETTE[2])
        rim_glow = blur(rim[..., None] * rim_col, 16 * sc) * 0.62
        rim_core = rim[..., None] * rim_col * 0.26

        # ---- light wrap: nebula light bleeds across his silhouette
        if e > 0.02:
            wrap = blur(base * 1.0, 22 * sc)
            pm2 = np.clip(pm2 + wrap * (0.30 * e), 0, 1.6)

        # ---- composite premultiplied over the background
        a3 = alpha[..., None]
        base *= (1 - np.clip(a3, 0, 1))
        base += pm2 * a3
        base += rim_glow * np.clip(a3 * 2.0, 0, 1) + rim_core * a3

        # ---- burning conversion edge, masked to the body silhouette
        if 5.85 < t < 8.7:
            kmax = float(smoothstep(5.85, 6.4, t)) * (1 - float(smoothstep(8.1, 8.7, t)))
            band = np.exp(-((yy - front - 10 * sc * (n - 0.5)) / (34 * sc)) ** 2)
            body = np.clip(pa * 1.6, 0, 1)
            base += (band * body)[..., None] * np.array([1.0, 0.46, 0.90], np.float32) * (0.26 * kmax)
            base += (blur(band * body, 22 * sc))[..., None] * np.array([0.62, 0.32, 1.0], np.float32) * (0.34 * kmax)

        # ---- residual light where the lower body was: he turns into stardust light
        leg_glow = float(smoothstep(6.0, 7.8, t))
        if leg_glow > 0.01:
            low = pa * np.clip((yy - (A.hip - 230 * sc + dy)) / (200 * sc), 0, 1)
            g = blur(low, 34 * sc) * (0.45 + 0.75 * n2)
            keep_l = 1.0 - 0.5 * float(smoothstep(9.35, 10.0, t))
            base += g[..., None] * np.array([0.60, 0.40, 1.0], np.float32) * (0.16 * leg_glow * keep_l)

        # ---- radiant halo behind the cosmic being
        hk = float(smoothstep(7.6, 9.4, t))
        if hk > 0.01:
            hal = radial_field(H, W, W * 0.5 + dx, A.torso + dy, W * 0.95, H * 0.42, 2.6)
            base += (hal * (0.55 * hk))[..., None] * np.array([0.85, 0.55, 1.0], np.float32)
        fx['alpha'] = alpha
        fx['person_bright'] = pm2
        fx['edge'] = rim
        fx['dxdy'] = (dx, dy)

        # ---- light pool under his feet while lifting
        if 3.0 < t < 8.0:
            k = float(smoothstep(3.0, 4.6, t)) * (1 - float(smoothstep(6.4, 8.0, t)))
            base += k * 0.22 * (radial_field(H, W, W * 0.5, A.feet + dy * 0.15, 210 * sc, 60 * sc, 2.2)[..., None]
                               * np.array([0.55, 0.42, 1.0], np.float32))
        return base

    # ---------------------------------------------------------------- particles
    def particles(self, t, base, fx, layer='back'):
        A, W, H, sc = self.A, self.W, self.H, self.sc
        lay = np.zeros((H, W, 3), np.float32)
        bright = np.zeros((H, W), np.float32)   # for bloom only

        def splat(img, xs, ys, sizes, cols, inten, core=True):
            m = (xs > -40) & (xs < W + 40) & (ys > -40) & (ys < H + 40)
            for x, y, s, c, i in zip(xs[m], ys[m], sizes[m], cols[m], inten[m]):
                if i <= 0.01:
                    continue
                cv2.circle(img, (int(x), int(y)), max(1, int(round(s))), tuple(float(v) for v in c * i), -1,
                           lineType=cv2.LINE_AA)

        back = layer == 'back'
        end = float(smoothstep(8.4, 10.0, t))
        raybuf = None

        # ---------------- stars (twinkle) --------------------------------
        if back:
            S = A.stars
            ph = S['ph'] + t * S['sp']
            inten = (0.35 + 0.65 * (0.5 + 0.5 * np.sin(ph))) * (0.55 + 0.75 * float(smoothstep(0.2, 2.6, t)))
            inten *= (0.8 + 0.7 * end)
            ys = (S['y'] + np.sin(t * 0.35 + S['ph']) * S['drift']) % H
            cols = pal(S['c'])
            splat(lay, S['x'], ys, S['r'], cols, inten * 1.15)

        else:
            # ---------------- orbiters -----------------------------------
            if t > 1.2 and t < 9.99:
                O = A.orbit
                on = float(smoothstep(1.2, 3.0, t)) * (0.75 + 0.5 * float(smoothstep(5.0, 8.0, t)))
                th = O['ph'] + t * O['sp']
                dx, dy = fx.get('dxdy', (0, 0))
                cxx, cyy = W * 0.5 + dx, A.torso + O['yc'] + dy * 0.9
                xx = cxx + np.cos(th + O['tilt']) * O['rad']
                yy2 = cyy + np.sin(th + O['tilt']) * O['rad'] * O['sq']
                depth = 0.55 + 0.45 * (0.5 + 0.5 * np.sin(th))
                inten = on * depth * 1.5
                splat(lay, xx, yy2, O['size'] * (0.7 + 0.6 * depth), pal(O['c']), inten)

            # ---------------- energy spirals (2-5s) ----------------------
            sp = float(smoothstep(1.9, 2.6, t)) * (1 - float(smoothstep(5.0, 6.6, t)))
            if sp > 0.01:
                dx, dy = fx.get('dxdy', (0, 0))
                for k in range(3):
                    u = np.linspace(0, 1, 120)
                    ang = u * TAU * 2.6 + t * 3.4 + k * TAU / 3
                    rad = (55 + 300 * u) * sc
                    yv = A.torso + dy * 0.9 + np.linspace(-1, 1, 120) * 330 * sc + dy * 0.1
                    xv = W * 0.5 + dx + np.cos(ang) * rad
                    yv = yv + np.sin(ang) * rad * 0.42
                    inten = (0.35 + 0.65 * np.sin(u * math.pi)) * sp * 0.9
                    col = PALETTE[(k + 1) % len(PALETTE)]
                    for i in range(0, 120, 2):
                        cv2.circle(lay, (int(xv[i]), int(yv[i])), max(1, int(3.2 * sc)),
                                   tuple(float(v) for v in col * inten[i] * 0.9), -1, lineType=cv2.LINE_AA)

            # ---------------- inflow streams (3.4-6.6s) ------------------
            I = A.inflow
            age = t - I['t0']
            m = (age > 0) & (age < I['dur'])
            if m.any():
                p = np.clip(age[m] / I['dur'][m], 0, 1)
                dx, dy = fx.get('dxdy', (0, 0))
                tgt_x = W * 0.5 + dx + np.sin(I['ang'][m] * 3) * 26 * sc
                tgt_y = A.torso + dy * 0.9 + np.cos(I['ang'][m] * 2) * 90 * sc
                R = I['R0'][m] * (1 - 0.65 * p)
                ang = I['ang'][m] + p * 3.2 + I['wob'][m]
                xx = tgt_x + np.cos(ang) * R
                yy2 = tgt_y + np.sin(ang) * R * 0.75
                inten = (np.sin(p * math.pi) ** 0.7) * 1.5
                splat(lay, xx, yy2, I['size'][m] * (0.8 + 0.6 * p), pal(I['c'][m]), inten)

            # ---------------- stardust burst (5.9-8s) --------------------
            B = A.burst
            bage = t - B['t0']
            m = (bage > 0) & (bage < B['life'])
            if m.any():
                p = bage[m] / B['life'][m]
                dx, dy = fx.get('dxdy', (0, 0))
                dist = B['sp'][m] * (1 - np.exp(-2.6 * p)) / 2.6
                xx = W * 0.5 + dx + np.cos(B['ang'][m]) * dist
                yy2 = A.torso + dy * 0.8 + np.sin(B['ang'][m]) * dist * 0.92
                inten = np.clip(1.25 - p, 0, 1) ** 1.3 * 1.25
                splat(lay, xx, yy2, B['size'][m] * (1 + 0.8 * p), pal(B['c'][m]), inten)

            # ---------------- shockwave ring on the burst ----------------
            if 5.9 < t < 7.4:
                k = float(smoothstep(5.9, 6.15, t)) * (1 - float(smoothstep(6.3, 7.4, t)))
                rr = (0.08 + 1.15 * float(ease_out(smoothstep(5.9, 7.2, t)))) * H * 0.75
                cv2.circle(lay, (int(W * 0.5), int(A.torso)), int(rr),
                           (0.55 * k, 0.42 * k, 0.95 * k), max(1, int(6 * sc + 26 * sc * k)),
                           lineType=cv2.LINE_AA)

            # ---------------- body dissolve particles --------------------
            D = A.diss
            dage = t - D['t0']
            m = (dage > 0) & (dage < D['life'])
            if m.any():
                p = dage[m] / D['life'][m]
                dx, dy = fx.get('dxdy', (0, 0))
                age = dage[m]
                xx = D['x0'][m] + dx + D['vx'][m] * age + np.sin(age * D['fr'][m] + D['ph'][m]) * D['amp'][m]
                yy2 = D['y0'][m] + dy + D['vy'][m] * age
                inten = (np.sin(np.clip(p, 0, 1) * math.pi) ** 0.55) * 1.9
                splat(lay, xx, yy2, D['size'][m] * (1.15 + 0.55 * p), pal(D['c'][m]), inten)

            # ---------------- ambient dust -------------------------------
            Du = A.dust
            ys = (Du['y'] - t * Du['sp']) % H
            xs = Du['x'] + np.sin(t * 0.6 + Du['ph']) * 18 * sc
            inten = (0.22 + 0.25 * (0.5 + 0.5 * np.sin(t * 1.7 + Du['ph']))) * (0.5 + 0.9 * end)
            splat(lay, xs, ys, Du['r'], pal(Du['c']), inten)

            # ---------------- glowing hands (4-6s) ----------------------
            hk = float(smoothstep(4.0, 4.8, t)) * (1 - 0.35 * float(smoothstep(7.0, 9.0, t)))
            if hk > 0.01:
                dx, dy = fx.get('dxdy', (0, 0))
                for (hx, hy) in (A.hand_l, A.hand_r):
                    r0 = 30 * sc
                    lay += hk * 0.55 * (radial_field(H, W, hx + dx, hy + dy, r0, r0, 2.6)[..., None]
                                        * np.array([0.80, 0.92, 1.0], np.float32))

            # ---------------- light rays (7.5-10s) -----------------------
            rk = float(smoothstep(7.2, 8.6, t))
            if rk > 0.01:
                raybuf = np.zeros((H, W, 3), np.float32)
                R = A.rays
                cxx, cyy = W * 0.5, A.torso
                Lmax = 1.6 * H
                for a, wdt, spd, ph, L, c in zip(R['ang'], R['w'], R['sp'], R['ph'], R['L'], R['c']):
                    ang = a + spd * t
                    ln = Lmax * L * float(ease_out(smoothstep(7.2, 9.2, t)))
                    inten = rk * (0.055 + 0.10 * (0.5 + 0.5 * math.sin(t * 3.0 + ph)))
                    col = PALETTE[int(c * len(PALETTE)) % len(PALETTE)]
                    p1 = (int(cxx), int(cyy))
                    p2 = (int(cxx + math.cos(ang) * ln), int(cyy + math.sin(ang) * ln))
                    cv2.line(raybuf, p1, p2, tuple(float(v) for v in col * inten), max(1, int(3 * sc + 10 * sc * wdt)),
                             lineType=cv2.LINE_AA)

        if raybuf is not None:
            lay += blur(raybuf, 7 * sc)
        if not back:
            lay = lay + blur(lay, 2.6 * sc) * 0.70 + blur(lay, 9 * sc) * 0.42
        if back:
            base += lay
            return base
        base += lay
        return base

    # ---------------------------------------------------------------- post
    def post(self, t, img):
        A, W, H, sc = self.A, self.W, self.H, self.sc
        gu = float(smoothstep(0.4, 2.6, t))
        # bloom
        lum = img.mean(2, keepdims=True)
        hi = np.clip(lum - 0.78, 0, None)
        warm = img * np.clip(hi * 6.0, 0, 1)
        bloom = blur(warm, 7 * sc) * 0.26 + blur(warm, 22 * sc) * 0.13 + blur(warm, 55 * sc) * 0.06
        img = img + bloom
        # global soft bloom pulse on the finale
        end = float(smoothstep(8.2, 10.0, t))
        if end > 0:
            img += end * 0.10 * blur(np.clip(img - 0.62, 0, None), 30 * sc)

        # tone map
        img = np.clip(img, 0, None)
        img = img / (1.0 + (0.10 + 0.13 * gu) * img)
        # contrast S-curve (luma-preserving)
        lum2 = img.mean(2, keepdims=True)
        s_curve = np.clip(lum2, 0, 1)
        s_curve = s_curve * s_curve * (3.0 - 2.0 * s_curve)
        gain = 1.0 + (0.18 + 0.42 * gu) * (s_curve - np.clip(lum2, 0, 1))
        img = img * gain
        img = np.clip((img - 0.008 * gu) / (1.0 - 0.008 * gu) * (1.0 + 0.03 * gu), 0, 1)
        # lift shadows toward deep violet
        img = img * (1 - 0.03 * gu) + np.array([0.026, 0.012, 0.048], np.float32) * gu * (
            1 - np.clip(img, 0, 1))
        # cool the highlights a touch so he sits in the cosmic palette
        img = img * (1.0 + gu * np.array([-0.015, -0.005, 0.02], np.float32))
        # vignette
        img *= A.vignette
        # chromatic aberration (radial, scales toward the edges)
        ca = 0.0016 + 0.0016 * float(smoothstep(5.0, 9.0, t))
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        cx, cy = W / 2, H / 2
        dxn = (xx - cx) * ca
        dyn = (yy - cy) * ca
        r = cv2.remap(img[..., 2], (xx + dxn), (yy + dyn), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        b = cv2.remap(img[..., 0], (xx - dxn), (yy - dyn), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        img = np.dstack([b, img[..., 1], r])
        # grain
        gi = int(t * FPS) % len(A.grain)
        img = img + A.grain[gi] * (0.012 + 0.006 * float(smoothstep(6.0, 9.0, t)))
        return np.clip(img, 0, 1)

    # ---------------------------------------------------------------- frame
    def frame(self, t):
        A, W, H, sc = self.A, self.W, self.H, self.sc
        fx = {}
        img = self.background(t)
        img = self.portal(t, img)
        img = self.particles(t, img, fx, layer='back')
        img = self.person(t, img, fx)
        img = self.particles(t, img, fx, layer='front')
        img = self.post(t, img)

        # camera: slow push-in + gentle drift
        z = 1.0 + 0.085 * float(ease_in_out(t / DUR)) + 0.02 * float(smoothstep(7.0, 10.0, t))
        M = cv2.getRotationMatrix2D((W / 2, H / 2), 0.0, z)
        M[0, 2] += math.sin(t * 0.5) * 4 * sc
        M[1, 2] += -14 * sc * float(smoothstep(0, DUR, t))
        if 5.88 < t < 6.9:
            k = math.exp(-(t - 6.05) * 5.5) if t >= 6.05 else (t - 5.88) / 0.17
            M[0, 2] += math.sin(t * 71.0) * 9 * sc * k
            M[1, 2] += math.cos(t * 63.0) * 9 * sc * k
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        # final bloom flash of the nebula
        if t > 9.62:
            fl = float(smoothstep(9.62, 9.86, t)) * (1 - 0.45 * float(smoothstep(9.9, 10.0, t)))
            img = img + fl * 0.22 * (1 - np.clip(img, 0, 1)) * np.array([1.0, 0.85, 1.0], np.float32)
        # fade in / out
        fade = float(smoothstep(0.0, 0.30, t))
        img = img * fade
        return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


# ----------------------------------------------------------------------------- audio
def write_audio(path, dur=DUR, sr=48000):
    n = int(dur * sr)
    t = np.linspace(0, dur, n, endpoint=False)
    rng = np.random.default_rng(3)
    # sub drone, slowly rising
    f0 = 44 + 8 * smoothstep(0, dur, t)
    drone = 0.5 * np.sin(TAU * np.cumsum(f0) / sr) + 0.22 * np.sin(TAU * np.cumsum(f0 * 1.5) / sr)
    # shimmer pad (fifths) swelling in
    pad = np.zeros(n)
    for k, (f, a) in enumerate([(110, 0.20), (164.8, 0.14), (220, 0.10), (329.6, 0.07), (440, 0.05)]):
        vib = 1 + 0.0025 * np.sin(TAU * (0.13 + 0.05 * k) * t + k)
        pad += a * np.sin(TAU * f * t * vib + k * 1.7)
    pad *= smoothstep(0.5, 6.5, t) * (0.6 + 0.4 * smoothstep(5.5, 9.5, t))
    # noise riser
    noise = rng.normal(0, 1, n)
    noise = np.convolve(noise, np.ones(24) / 24, mode='same')
    riser = noise * smoothstep(2.5, 6.2, t) * (1 - smoothstep(6.2, 7.6, t)) * 0.5
    # impact / swell at the burst
    imp = np.exp(-np.clip(t - 5.95, 0, None) * 2.6) * np.sin(TAU * 62 * np.clip(t - 5.95, 0, None)) * 0.55
    imp *= (t > 5.95)
    # sparkle bells
    bells = np.zeros(n)
    for i in range(46):
        st = rng.uniform(1.0, 9.4)
        f = rng.choice([880, 1174.7, 1318.5, 1760, 2093, 2637])
        idx = int(st * sr)
        L = min(int(0.5 * sr), n - idx)
        if L <= 0:
            continue
        tt = np.arange(L) / sr
        bells[idx:idx + L] += np.sin(TAU * f * tt) * np.exp(-tt * 7.5) * rng.uniform(0.03, 0.09)
    mix = drone * (0.55 + 0.35 * smoothstep(0, 9, t)) + pad + riser + imp + bells
    mix *= smoothstep(0, 0.6, t) * (1 - smoothstep(9.1, 10.0, t))
    mix = np.tanh(mix * 1.1) * 0.85
    # stereo widening
    st = np.stack([mix, np.roll(mix, int(0.011 * sr))], 1)
    pcm = (np.clip(st, -1, 1) * 32767).astype(np.int16)
    import wave
    with wave.open(path, 'wb') as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(pcm.tobytes())


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', type=int, default=1920)   # res = frame HEIGHT (9:16)
    ap.add_argument('--out', type=str, default=None)
    ap.add_argument('--preview', action='store_true')
    args = ap.parse_args()

    sc = Scene(args.res)

    if args.preview:
        times = [0.2, 1.0, 2.0, 3.0, 3.8, 4.6, 4.6, 5.6, 6.4, 7.2, 8.2, 9.2, 9.9]
        times = [0.3, 1.2, 2.2, 3.2, 4.0, 4.8, 5.6, 6.4, 7.2, 8.0, 8.8, 9.6]
        tiles = []
        for t in times:
            f = sc.frame(t)
            f = cv2.resize(f, (args.res // 3, args.res // 3 * 1920 // 1080))
            cv2.putText(f, f'{t:.1f}s', (6, 18), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(f)
        rows = [np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]
        sheet = np.vstack(rows)
        cv2.imwrite('work/preview_sheet.jpg', cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        print('preview ->', sheet.shape)
        return

    out = args.out or 'cosmic_1080p.mp4'
    nframes = int(DUR * FPS)
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ff, '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{sc.W}x{sc.H}', '-r', str(FPS),
           '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '19', '-pix_fmt', 'yuv420p',
           '-movflags', '+faststart', '-an', out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for i in range(nframes):
        t = i / FPS
        f = sc.frame(t)
        p.stdin.write(f.tobytes())
        if i % 30 == 0:
            print(f'  frame {i}/{nframes}', flush=True)
    p.stdin.close()
    err = p.stderr.read().decode()[-800:]
    p.wait()
    print(err)
    print('video ->', out, os.path.getsize(out) / 1e6, 'MB')


if __name__ == '__main__':
    main()
