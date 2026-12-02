"""
Cosmic Transformation II — 60 s cinematic VFX renderer (river portrait, 9:16).

Same procedural pipeline as render.py, rebuilt around a longer dramatic arc and a
softer, light-integrated compositing of the subject (no hard cut-out edges):

    python render2.py --preview --res 960
    python render2.py --res 1920 --out cosmic_river_60s.mp4            # single process
    python render2.py --res 1920 --part 0 --nparts 2 --out work/seg0.mp4
"""
import argparse
import math
import os
import subprocess
import wave

import cv2
import imageio_ffmpeg
import numpy as np

cv2.setNumThreads(2)
FPS = 30
DUR = 60.0
TAU = math.pi * 2


# ---------------------------------------------------------------- math helpers
def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ease_out(x):
    x = np.clip(x, 0, 1)
    return 1 - (1 - x) ** 3


def ease_io(x):
    x = np.clip(x, 0, 1)
    return np.where(x < 0.5, 4 * x ** 3, 1 - (-2 * x + 2) ** 3 / 2)


def blur(img, sigma):
    if sigma <= 0.15:
        return img
    k = int(max(3, round(sigma * 3)) | 1)
    return cv2.GaussianBlur(img, (k, k), sigma, borderType=cv2.BORDER_REFLECT)


def downsample(img, f):
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, int(w / f)), max(1, int(h / f))), interpolation=cv2.INTER_AREA)


def upsample(img, size):
    return cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)


def fbm(h, w, rng, octaves=5):
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        base = rng.random((4 * 2 ** o, 4 * 2 ** o)).astype(np.float32)
        out += cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC) * amp
        tot += amp
        amp *= 0.55
    out /= tot
    out -= out.min()
    return out / (out.max() + 1e-6)


PALETTE = np.array([
    [0.55, 0.76, 1.00],   # electric blue
    [0.74, 0.46, 1.00],   # violet
    [1.00, 0.48, 0.86],   # magenta
    [0.46, 0.97, 1.00],   # cyan
    [1.00, 0.93, 1.00],   # near-white
], np.float32)


def pal(c):
    return PALETTE[np.clip((c * len(PALETTE)).astype(int), 0, len(PALETTE) - 1)]


def sprite(radius, softness=1.0):
    r = max(2, int(round(radius)))
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    d2 = (x * x + y * y) / (r * r * 0.55 * softness)
    return np.exp(-d2 * 1.6).astype(np.float32)


# ---------------------------------------------------------------- assets
class Assets:
    """Hero cut-out + plates, sized for a res-tall 9:16 canvas."""

    def __init__(self, res, seed=11):
        self.res = res
        self.H = res
        self.W = int(round(res * 9 / 16))
        W, H = self.W, self.H
        sc = self.sc = W / 1080.0

        hero = cv2.cvtColor(cv2.imread('assets/hero2.jpg'), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        alpha = cv2.imread('assets/matte2.png', cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        hh, hw = hero.shape[:2]

        HS = self.HS = H / hh                     # cover the frame vertically
        ox = self.ox = int(W * 0.5 - 445 * HS)    # centre on the subject
        oy = self.oy = 0
        HW, HH = int(hw * HS), int(hh * HS)
        hero_s = cv2.resize(hero, (HW, HH), interpolation=cv2.INTER_CUBIC)
        alpha_s = cv2.resize(alpha, (HW, HH), interpolation=cv2.INTER_CUBIC)
        hero_s = np.clip(hero_s + (hero_s - cv2.GaussianBlur(hero_s, (0, 0), 1.5)) * 0.45, 0, 1)

        self.hero = np.zeros((H, W, 3), np.float32)
        self.alpha = np.zeros((H, W), np.float32)
        x0, y0 = max(0, ox), max(0, oy)
        x1, y1 = min(W, ox + HW), min(H, oy + HH)
        sx, sy = x0 - ox, y0 - oy
        self.hero[y0:y1, x0:x1] = hero_s[sy:sy + (y1 - y0), sx:sx + (x1 - x0)]
        self.alpha[y0:y1, x0:x1] = alpha_s[sy:sy + (y1 - y0), sx:sx + (x1 - x0)]
        # extend the subject to the frame edge (his shorts run out of frame) so the
        # silhouette never ends in a visible horizontal cut
        self.alpha[y1:, :] = np.where(self.alpha[y1 - 2:y1 - 1, :] > 0.3, self.alpha[y1 - 2:y1 - 1, :],
                                      self.alpha[y1:, :])
        self.hero[y1:, :] = self.hero[y1 - 1:y1, :]

        MF = np.float32([[1, 0, ox], [0, 1, oy]])
        self.photo = cv2.warpAffine(hero_s, MF, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        a8 = (self.alpha * 255).astype(np.uint8)
        er = cv2.erode(a8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        self.edge = np.clip(a8.astype(np.float32) - er.astype(np.float32), 0, 255) / 255.0
        self.edge_soft = blur(self.edge, 5 * sc)
        self.aura = blur(self.alpha, 26 * sc)     # luminous envelope

        # ---- plates
        neb = cv2.cvtColor(cv2.imread('assets/nebula_plate.png'), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        self.neb_a = cv2.resize(neb, (int(W * 1.5), int(H * 1.5)), interpolation=cv2.INTER_CUBIC)
        self.neb_b = cv2.resize(neb, (int(W * 1.02), int(H * 1.02)), interpolation=cv2.INTER_AREA)
        # ---- the girl: a vision in the nebula, feathered oval (no cut-out edge)
        gimg = cv2.cvtColor(cv2.imread('assets/girl_s.jpg'), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        ga = cv2.imread('assets/girl_a.png', cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        gs = self.gs = (W * 0.33) / 1000.0
        gw, gh = int(gimg.shape[1] * gs), int(gimg.shape[0] * gs)
        gs_img = cv2.resize(gimg, (gw, gh), interpolation=cv2.INTER_CUBIC)
        gs_a = np.clip(cv2.resize(ga, (gw, gh), interpolation=cv2.INTER_CUBIC), 0, 1)
        self.gcx, self.gcy = W * 0.655, H * 0.235
        gox, goy = int(self.gcx - 770 * gs), int(self.gcy - 950 * gs)
        self.gcan = np.zeros((H, W, 3), np.float32)
        self.gcan_a = np.zeros((H, W), np.float32)
        x0, y0 = max(0, gox), max(0, goy)
        x1, y1 = min(W, gox + gw), min(H, goy + gh)
        self.gcan[y0:y1, x0:x1] = gs_img[y0 - goy:y1 - goy, x0 - gox:x1 - gox]
        self.gcan_a[y0:y1, x0:x1] = gs_a[y0 - goy:y1 - goy, x0 - gox:x1 - gox]
        por = cv2.cvtColor(cv2.imread('assets/portal_ring.png'), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        self.portal = cv2.resize(por, (int(W * 1.9), int(W * 1.9)), interpolation=cv2.INTER_CUBIC) * 1.2

        rng = np.random.default_rng(seed)
        self.burn = fbm(H // 4, W // 4, rng, 5)
        self.burn = (cv2.resize(self.burn, (W, H), interpolation=cv2.INTER_CUBIC) - 0.5) * 2.0
        self.diss1 = cv2.resize(fbm(H // 3, W // 3, rng, 4), (W, H), interpolation=cv2.INTER_CUBIC)
        self.diss2 = cv2.resize(fbm(H // 2, W // 2, rng, 3), (W, H), interpolation=cv2.INTER_CUBIC)
        self.mist = cv2.resize(fbm(H // 6, W // 6, rng, 4), (W, H), interpolation=cv2.INTER_CUBIC)
        self.grain = [rng.normal(0, 1, (H, W, 1)).astype(np.float32) for _ in range(8)]
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.yy, self.xx = yy, xx

        # ---- anchors (canvas space)
        def cx_of(hx):
            return hx * HS + ox

        def cy_of(hy):
            return hy * HS + oy

        self.cx = cx_of(445)
        self.head_top = cy_of(400)
        self.face_box = (int(cx_of(378)), int(cy_of(430)), int(cx_of(510)), int(cy_of(580)))
        self.chest = cy_of(760)
        self.hip = cy_of(1180)
        self.bottom = float(H)
        self.hand_l = (cx_of(225), cy_of(875))
        self.hand_r = (cx_of(535), cy_of(820))
        self.torso = (self.head_top + self.bottom) * 0.42

        # vignette
        r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
        self.vign = np.clip(1.14 - 0.40 * np.clip(r - 0.32, 0, 3) ** 1.5, 0.22, 1.0)[..., None]

        # ---------------- particle systems ----------------
        n = 900
        self.stars = dict(x=rng.random(n) * W, y=rng.random(n) * H,
                          r=(0.55 + rng.random(n) ** 2 * 1.7) * sc,
                          ph=rng.random(n) * TAU, sp=0.5 + rng.random(n) * 2.2,
                          c=rng.random(n), dr=5 * sc + rng.random(n) * 12 * sc)

        n = 300
        self.orbit = dict(rad=(110 + rng.random(n) ** 0.75 * 430) * sc,
                          sq=0.20 + rng.random(n) * 0.55,
                          tilt=rng.normal(0, 0.4, n),
                          sp=(0.35 + rng.random(n) * 1.5) * np.where(rng.random(n) < 0.5, 1, -1),
                          ph=rng.random(n) * TAU,
                          size=(1.0 + rng.random(n) ** 2 * 2.6) * sc,
                          c=rng.random(n), yc=rng.normal(0, 210 * sc, n))

        n = 520
        self.dust = dict(x=rng.random(n) * W, y=rng.random(n) * H,
                         sp=8 * sc + rng.random(n) * 34 * sc, ph=rng.random(n) * TAU,
                         r=(0.6 + rng.random(n) * 1.7) * sc, c=rng.random(n))

        # foreground bokeh (drawn in front of the subject -> depth + hides edges)
        n = 46
        self.bokeh = dict(x=rng.random(n) * W, y=rng.random(n) * H,
                          sp=6 * sc + rng.random(n) * 26 * sc, ph=rng.random(n) * TAU,
                          r=(7 + rng.random(n) ** 1.8 * 20) * sc, c=rng.random(n),
                          a=0.025 + rng.random(n) * 0.06)

        # river of stars (flowing bottom band)
        n = 300
        self.river = dict(x=rng.random(n) * W, y=H * 0.55 + rng.random(n) ** 0.8 * H * 0.5,
                          sp=(50 + rng.random(n) * 190) * sc, ln=(10 + rng.random(n) * 90) * sc,
                          r=(0.7 + rng.random(n) * 1.9) * sc, ph=rng.random(n) * TAU, c=rng.random(n))

        # inflow (32-42s)
        n = 420
        self.inflow = dict(ang=rng.random(n) * TAU, R0=(620 + rng.random(n) * 700) * sc,
                           t0=31.0 + rng.random(n) * 11.0, dur=0.9 + rng.random(n) * 1.5,
                           wob=rng.normal(0, 0.32, n), size=(1.1 + rng.random(n) ** 2 * 2.8) * sc,
                           c=rng.random(n))

        # bursts
        n = 520
        self.burst = dict(ang=rng.random(n) * TAU, sp=(430 + rng.random(n) ** 0.7 * 1500) * sc,
                          t0=41.3 + rng.random(n) * 1.2, life=1.6 + rng.random(n) * 2.2,
                          size=(1.1 + rng.random(n) ** 2 * 3.2) * sc, c=rng.random(n))
        n = 260
        self.burst2 = dict(ang=rng.random(n) * TAU, sp=(380 + rng.random(n) ** 0.7 * 1100) * sc,
                           t0=51.6 + rng.random(n) * 0.9, life=1.8 + rng.random(n) * 2.4,
                           size=(1.0 + rng.random(n) ** 2 * 2.6) * sc, c=rng.random(n))

        # body dissolve particles, born on the rising conversion front
        n = 2600
        t0 = 20.0 + rng.random(n) ** 1.2 * 36.0
        front0 = np.array([self._front(float(x)) for x in t0])
        self.diss = dict(t0=t0,
                         x0=cx_of(445) + rng.normal(0, 0.42, n).clip(-1, 1) * (150 * sc),
                         y0=front0 + rng.normal(0, 30 * sc, n),
                         vy=-(90 + rng.random(n) ** 0.8 * 300) * sc,
                         vx=rng.normal(0, 55 * sc, n),
                         amp=(5 + rng.random(n) * 26) * sc, fr=1.2 + rng.random(n) * 3.2,
                         ph=rng.random(n) * TAU, life=1.6 + rng.random(n) * 1.9,
                         size=(1.0 + rng.random(n) ** 2 * 3.0) * sc, c=rng.random(n))

        n = 120
        self.wisps = dict(off=rng.normal(0, 0.85, n).clip(-1, 1),
                          sp=(90 + rng.random(n) ** 0.8 * 320) * sc,
                          ln=(30 + rng.random(n) * 110) * sc,
                          ph=rng.random(n) * TAU, w=(0.6 + rng.random(n) * 2.2) * sc,
                          c=rng.random(n))
        n = 34
        self.rays = dict(ang=rng.random(n) * TAU, w=0.02 + rng.random(n) * 0.06,
                         sp=rng.normal(0, 0.10, n), ph=rng.random(n) * TAU,
                         L=(0.5 + rng.random(n) * 0.9), c=rng.random(n))

        # sprites for fast additive splatting
        self.spr = {k: sprite(k, 1.0) for k in (2, 3, 4, 6, 9, 14, 26)}

    # dissolve front (unlifted canvas y) as a function of time
    def _front(self, t):
        H = self.bottom
        keys = [(0.0, H + 60), (20.0, H + 40), (30.0, H - 0.06 * H), (42.0, H - 0.18 * H),
                (48.0, H - 0.30 * H), (54.0, H - 0.55 * H), (58.5, self.head_top * 1.02)]
        for (t0, y0), (t1, y1) in zip(keys, keys[1:]):
            if t <= t1:
                u = float(ease_io(np.array((t - t0) / max(1e-6, t1 - t0))))
                return y0 + (y1 - y0) * u
        return keys[-1][1]


# ---------------------------------------------------------------- scene
class Scene:
    def __init__(self, res, dur=DUR):
        self.res = res
        self.dur = dur
        self.A = Assets(res)
        self.W, self.H, self.sc = self.A.W, self.A.H, self.A.sc

    # ------------------------------------------------ background
    def background(self, t):
        A, W, H, sc = self.A, self.W, self.H, self.sc
        yy_n = A.yy
        u = float(ss(3.0, 14.0, t))                     # nebula takeover
        grow = 0.28 + 0.62 * u

        ang = -1.1 * t
        M = cv2.getRotationMatrix2D((A.neb_a.shape[1] / 2, A.neb_a.shape[0] / 2), ang, 1.02 + 0.03 * t)
        M[0, 2] += (A.neb_a.shape[1] - W) / 2 + math.sin(t * 0.21) * 10 * sc
        M[1, 2] += (A.neb_a.shape[0] - H) / 2 + math.cos(t * 0.17) * 12 * sc
        neb = cv2.warpAffine(A.neb_a, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        M2 = cv2.getRotationMatrix2D((A.neb_b.shape[1] / 2, A.neb_b.shape[0] / 2), 0.9 * t, 1.0 + 0.02 * t)
        M2[0, 2] += (W - A.neb_b.shape[1]) / 2 - math.sin(t * 0.15) * 16 * sc
        M2[1, 2] += (H - A.neb_b.shape[0]) / 2 + math.cos(t * 0.12) * 18 * sc
        neb2 = cv2.warpAffine(A.neb_b, M2, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        base = neb * grow * 0.92 + neb2 * (0.04 + 0.20 * u)
        end = float(ss(56.0, 60.0, t))
        base *= 1.0 + 0.11 * end

        # the real world burning away, from the top down
        if t < 15.0:
            n = A.burn
            uu = float(ss(2.2, 10.2, t))
            vert = np.clip((A.yy / H) * 1.35 - 0.25, 0, 1)
            wgt = np.clip(1.0 - (uu * 1.75 - 0.55 * (1 - n) - 0.45 * (1 - vert)), 0, 1)[..., None]
            ph = A.photo
            g = ph.mean(2, keepdims=True)
            tint = np.array([0.46, 0.36, 0.78], np.float32)
            ph = ph * (1 - 0.50 * uu) * (1 - 0.22 * uu)
            ph = ph * (1 - 0.40 * uu) + (g * tint) * (0.62 * uu)
            # night falls: the daylight plate loses its glare before it burns away
            ph = ph * (1.0 - 0.34 * float(ss(3.4, 7.2, t)))
            base = base * (1 - wgt) + ph * wgt
            eg = blur(np.abs(cv2.Laplacian(wgt[..., 0], cv2.CV_32F)), 6 * sc)[..., None]
            base += eg * np.array([0.85, 0.45, 1.0], np.float32) * (1.1 * uu * (1 - uu) * 4)
            # a wavefront of stardust sweeps down the frame as the world turns over
            wy = 1.25 - 1.55 * float(ease_io(ss(2.2, 10.6, t)))
            sweep = np.exp(-((yy_n / H - wy) / 0.045) ** 2) * (1 - float(ss(9.6, 11.0, t)))
            base += (sweep * 0.32)[..., None] * np.array([0.75, 0.55, 1.0], np.float32) * float(ss(2.2, 3.2, t))
        return base

    # ------------------------------------------------ portal
    def portal_layer(self, t, base):
        A, W, H, sc = self.A, self.W, self.H, self.sc
        if t < 25.0:
            return base
        o = float(ss(25.0, 36.0, t))
        sca = (0.30 + 0.30 * ease_out(o)) * (1.0 + 0.10 * float(ss(48, 57, t)))
        M = cv2.getRotationMatrix2D((A.portal.shape[1] / 2, A.portal.shape[0] / 2), 20 * t + 55 * o, sca)
        M[0, 2] += W * 0.5 - A.portal.shape[1] / 2
        M[1, 2] += A.torso + 60 * sc - A.portal.shape[0] / 2 + math.sin(t * 1.1) * 7 * sc
        por = cv2.warpAffine(A.portal, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        por = blur(por, 3.2 * sc) * 0.85 + por * 0.35
        inten = (0.13 + 0.40 * o) * (1.0 + 0.18 * float(ss(46, 55, t)))
        inten *= 1.0 - 0.80 * float(ss(56.5, 59.4, t))
        base += por * inten
        # anamorphic lens streak through the core
        if o > 0.05:
            line = np.zeros((H, W, 3), np.float32)
            cy = int(A.torso + 60 * sc)
            for wdt, gain in ((2, 1.0), (9, 0.55), (28, 0.3)):
                cv2.line(line, (0, cy), (W, cy), (gain, gain, gain), wdt * max(1, int(sc * 3)),
                         lineType=cv2.LINE_AA)
            line = cv2.blur(line, (max(3, int(W * 0.06) | 1), 1))
            base += line * (o * (0.30 + 0.18 * float(ss(46, 55, t))) *
                            (1.0 - 0.85 * float(ss(56.0, 59.0, t)))) * \
                np.array([0.55, 0.70, 1.0], np.float32)
        # opening flash
        fl = float(ss(25.0, 25.8, t)) * (1 - float(ss(25.8, 27.5, t)))
        if fl > 0.01:
            m = blur((por.max(2) > 0.05).astype(np.float32), 40 * sc)[..., None]
            base += fl * 0.8 * m * np.array([0.5, 0.7, 1.0], np.float32)
        return base

    # ------------------------------------------------ subject
    # ------------------------------------------------ the girl: a vision
    def vision(self, t, base):
        """She emerges from the nebula as light above him, prays, and dissolves."""
        A, W, H, sc = self.A, self.W, self.H, self.sc
        ap = float(ss(12.6, 16.4, t)) * (1.0 - float(ss(29.8, 33.4, t)))
        if ap <= 0.004:
            return base
        cx, cy = A.gcx, A.gcy
        drift = -26 * sc * float(ease_io(ss(12.6, 33.4, t)))
        br = 1.0 + 0.015 * math.sin(t * 0.85)
        M = cv2.getRotationMatrix2D((cx, cy), math.sin(t * 0.42) * 0.7, br)
        M[0, 2] += math.sin(t * 0.5) * 3 * sc
        M[1, 2] += drift
        g = cv2.warpAffine(A.gcan, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        a = cv2.warpAffine(A.gcan_a, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        a = np.clip(a, 0, 1)
        # she fades away below the chin: a vision, not a floating head
        vf = np.clip(1.0 - (A.yy - (cy + 0.09 * H)) / (0.16 * H), 0, 1)
        a = a * (0.10 + 0.90 * vf ** 0.7)
        # breathing shimmer of the light body
        a = a * (0.80 + 0.20 * (0.5 + 0.5 * np.sin(t * 1.6 + A.yy / (90 * sc))))
        g = blur(g, 1.1 * sc)

        lum = g.mean(2, keepdims=True)
        gt = g * np.array([0.88, 0.90, 1.04], np.float32)
        gt = gt * (0.55 + 0.55 * np.clip(lum, 0, 1.2))
        gt = gt + (np.clip(1 - lum * 1.9, 0, 1) ** 1.5) * np.array([0.42, 0.30, 0.85], np.float32) * 0.65
        gt = gt * 1.12
        gt = gt / (1.0 + 0.22 * np.clip(gt, 0, None))
        rim = np.clip(a - blur(a, 6 * sc), 0, 1) * 2.2
        glow_col = 0.45 * np.array([0.62, 0.72, 1.0], np.float32) + 0.55 * np.array([0.85, 0.55, 1.0], np.float32)
        gt = gt + rim[..., None] * glow_col * 0.55

        k = ap
        # a starburst of rays blooms behind the vision
        ang = np.arctan2(A.yy - cy, (A.xx - cx) * 1.15)
        rad = np.sqrt(((A.xx - cx) / (0.42 * W)) ** 2 + ((A.yy - cy) / (0.36 * H)) ** 2)
        rays = np.clip(np.cos(ang * 11.0 + t * 0.5), 0, 1) ** 6
        rays = rays * np.clip(1.25 - rad, 0, 1) ** 1.6
        base += (rays * (0.10 * k))[..., None] * np.array([0.58, 0.62, 1.0], np.float32)
        base *= (1 - 0.22 * blur(a * k, 70 * sc))[..., None]     # she sits in front of a soft shadow
        base = base * (1 - 0.80 * (a * k)[..., None]) + gt * (a * k)[..., None]
        # soft bloom around her
        base += (blur(a * k, 34 * sc) * 0.26)[..., None] * glow_col * 0.6
        base += (blur(rim * k, 46 * sc) * 0.85)[..., None] * glow_col * 0.42

        # light rising from her hands: a soft column under the vision
        hx = cx
        colw = 0.085 * W
        col = np.exp(-((A.xx - hx) / colw) ** 2) * np.clip((A.yy - (cy + 0.10 * H)) / (0.42 * H), 0, 1)
        col = col * (1 - np.clip((A.yy - (cy + 0.10 * H)) / (0.42 * H), 0, 1) ** 2)
        base += (col * (0.16 * k))[..., None] * np.array([0.55, 0.78, 1.0], np.float32)
        # motes of light drifting off her
        ph = t * 1.4
        for i in range(26):
            aa = i * 2.399 + ph
            rr = (0.10 + 0.16 * ((i * 7) % 10) / 10.0) * H
            px = cx + math.cos(aa) * rr * 0.62
            py = cy + 0.06 * H + math.sin(aa * 1.1) * rr * 0.30 - ((t * 26 + i * 37) % (0.30 * H))
            if 0 <= px < W and 0 <= py < H:
                base[int(py):int(py) + 3, int(px):int(px) + 3] += np.array([0.85, 0.90, 1.0], np.float32) * (0.55 * k)
        return base

    def person(self, t, base, st):
        A, W, H, sc = self.A, self.W, self.H, self.sc

        lift = -215 * sc * float(ease_io(ss(23.5, 34.0, t))) - 40 * sc * float(ss(34, 56, t))
        sway_x = (6 * sc * math.sin(1.7 * t) + 3 * sc * math.sin(0.7 * t)) * float(ss(23.5, 26, t))
        sway_y = 5 * sc * math.sin(1.35 * t + 0.5) * float(ss(23.5, 26, t))
        dx, dy = sway_x, lift + sway_y

        # cosmic wind: gentle non-rigid warp while the energy builds
        wind = float(ss(9.0, 16.0, t)) * (1.0 - 0.5 * float(ss(50, 58, t)))
        if wind > 0.02:
            amp = 3.6 * sc * wind
            gy, gx = A.yy, A.xx
            sx = dx + amp * np.sin(gy / (52 * sc) + t * 4.2) * (0.35 + 0.65 * (gy / H))
            sy = dy + amp * 0.55 * np.sin(gx / (66 * sc) + t * 3.4)
            pm = cv2.remap(A.hero, gx - sx, gy - sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            pa = cv2.remap(A.alpha, gx - sx, gy - sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            ed = cv2.remap(A.edge_soft, gx - sx, gy - sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            au = cv2.remap(A.aura, gx - sx, gy - sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        else:
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            pm = cv2.warpAffine(A.hero, M, (W, H), borderMode=cv2.BORDER_CONSTANT)
            pa = cv2.warpAffine(A.alpha, M, (W, H), borderMode=cv2.BORDER_CONSTANT)
            ed = cv2.warpAffine(A.edge_soft, M, (W, H), borderMode=cv2.BORDER_CONSTANT)
            au = cv2.warpAffine(A.aura, M, (W, H), borderMode=cv2.BORDER_CONSTANT)

        # ---------------- dissolve (river vaporises his lower body first)
        yy = A.yy
        front = A._front(t) + dy
        u = float(np.clip((A.bottom - front) / (A.bottom - A.head_top), 0, 1))
        turb = (250 * sc * (A.diss1 - 0.5) + 120 * sc * (A.diss2 - 0.5)) * (0.35 + u)
        keep = np.clip((front + turb - yy) / (70 * sc), 0, 1)
        keep = np.clip(keep + 0.22 * (A.diss2 - 0.5), 0, 1) ** 1.3
        # gnawed-away holes so the boundary reads as disintegration, not a scissor cut
        near = np.clip((front + 150 * sc - yy) / (150 * sc), 0, 1) * np.clip(
            (yy - front + 190 * sc) / (190 * sc), 0, 1)
        holes = (A.diss2 > 0.60) & (A.diss1 > 0.42)
        keep = keep * (1.0 - 0.80 * (holes * near).astype(np.float32))
        # head/face stays crisp almost to the end
        fx0, fy0, fx1, fy1 = A.face_box
        hk = np.zeros((H, W), np.float32)
        hk[max(0, fy0 - 120):fy1 + 60, max(0, fx0 - 50):fx1 + 50] = 1.0
        hk *= (pa > 0.35).astype(np.float32)          # only inside his own silhouette
        keep = np.maximum(keep, blur(hk, 9 * sc))
        alpha = pa * keep
        fade = float(ss(56.0, 59.7, t))
        alpha *= 1 - 0.95 * fade

        # ---------------- grade into the scene (multiplicative: never blows out)
        bg0 = base.copy()                     # the cosmos behind him (before occlusion)
        e = float(ss(10.0, 40.0, t))          # integration with the cosmos
        fin = float(ss(51.0, 59.2, t))        # "becoming light" at the climax
        lum = pm.mean(2, keepdims=True)

        # a) light wrap: the environment's colour multiplies onto his surface.
        #    he occludes light, so he always sits *below* the ambient level
        amb = blur(base, 26 * sc)
        lit = np.clip(amb.mean(2, keepdims=True), 0, 1.3)
        pm2 = pm * (0.40 + 0.58 * lit) * (1.0 - 0.10 * e)
        # b) soft highlight rolloff so the pale shirt never clips
        pm2 = pm2 / (1.0 + 0.22 * np.clip(pm2, 0, None))
        # b2) restore a little colour separation
        pm2 = pm2 + (pm2 - pm2.mean(2, keepdims=True)) * 0.25
        # c) violet/blue light pooling in his shadows
        shadow = np.clip(1.0 - lum * 2.0, 0, 1)
        pm2 = pm2 + (shadow[..., 0] * (0.20 * e))[..., None] * np.array([0.34, 0.20, 0.62], np.float32)
        # c2) through-light: his shadow side lets the cosmos show *through* him,
        #     so he reads as standing inside the nebula, not pasted onto it
        thr = (np.clip(1.0 - lum * 2.4, 0, 1) ** 2.2) * (0.03 + 0.08 * e)
        pm2 = pm2 * (1 - thr) + bg0 * thr
        # d) hot rim + inward glow around the silhouette (coloured, never white-hot)
        rim = ed * (0.10 + 0.55 * float(ss(8, 30, t)))
        rim = rim * (0.55 + 0.55 * A.diss2) * (0.45 + 0.65 * np.clip(
            1.0 - np.abs(A.xx - (W * 0.5 + dx)) / (W * 0.62), 0, 1))
        rim_col = 0.34 * PALETTE[3] + 0.34 * PALETTE[1] + 0.32 * PALETTE[2]
        # e) luminous envelope: a halo that bleeds ~20px past the edge
        base += (blur(rim, 30 * sc) * (0.55 + 0.55 * fin))[..., None] * rim_col * 1.15
        base += (au * (0.05 + 0.14 * e))[..., None] * np.array([0.45, 0.34, 0.9], np.float32) * 0.55
        pm2 = pm2 + (rim * 0.55)[..., None] * rim_col * 0.9

        # f) final transformation: he turns into light from the inside out
        if fin > 0.01:
            hot = np.clip(0.22 + 0.62 * lum, 0, 0.95)
            glow_col = (0.16 * np.array([1.0, 0.92, 1.0], np.float32) +
                        0.44 * np.array([0.72, 0.48, 1.0], np.float32) +
                        0.22 * np.array([1.0, 0.42, 0.85], np.float32) +
                        0.18 * np.array([0.45, 0.85, 1.0], np.float32))
            pm2 = pm2 * (1 - 0.55 * fin) + (hot[..., 0] * 0.55 * fin)[..., None] * glow_col

        # edge defocus: match the optical softness of the cosmos around him
        bw = np.clip(ed * 2.6, 0, 1)[..., None]
        pm2 = pm2 * (1 - bw * 0.85) + blur(pm2, 1.4 * sc) * (bw * 0.85)

        # ---------------- occlusion: he blocks the light behind him
        occ = blur(pa, 34 * sc)
        base *= (1.0 - 0.30 * occ)[..., None]

        # ---------------- composite
        a3 = alpha[..., None]
        base *= (1 - np.clip(a3, 0, 1))
        base += pm2 * a3
        # atmospheric integration: a thin cosmic haze passes over everything,
        # so he sits *inside* the scene instead of on top of it
        hz = (0.05 + 0.13 * e + 0.06 * float(ss(30, 50, t))) * (0.45 + 0.55 * A.mist)
        base = base * (1 - hz[..., None]) + blur(base, 34 * sc) * (hz[..., None] * 1.25)
        # a veil of air directly in front of him: the atmosphere crosses his body
        veil = a3 * (0.03 + 0.05 * e)
        base = base * (1 - veil) + blur(base, 12 * sc) * veil

        # conversion edge where flesh turns to stardust
        if 20.0 < t < 52.0:
            k = float(ss(20.0, 23.0, t)) * (1 - float(ss(49, 52, t)))
            band = np.exp(-((yy - front - turb * 0.85) / (34 * sc)) ** 2)
            body = np.clip(pa * 1.6, 0, 1)
            band = band * (0.35 + 1.25 * A.diss2)
            base += (band * body)[..., None] * np.array([1.0, 0.48, 0.92], np.float32) * (0.20 * k)
            base += (blur(band * body, 24 * sc))[..., None] * np.array([0.62, 0.34, 1.0], np.float32) * (0.26 * k)

        # residual light where the dissolved body was
        lg = float(ss(24.0, 40.0, t))
        if lg > 0.01:
            low = pa * np.clip((yy - (A.hip - 260 * sc + dy)) / (220 * sc), 0, 1)
            g = blur(low, 34 * sc) * (0.45 + 0.75 * A.diss2)
            base += g[..., None] * np.array([0.60, 0.40, 1.0], np.float32) * (0.16 * lg * (1 - 0.5 * fade))

        # ripple of light where he leaves the river
        if 22.0 < t < 34.0:
            k = float(ss(22.0, 24.5, t)) * (1 - float(ss(28.5, 34.0, t)))
            ry = A.bottom - 40 * sc
            rr = (0.05 + 0.55 * float(ease_out(ss(22.0, 30.0, t)))) * W
            rip = np.exp(-((np.sqrt(((A.xx - W * 0.5) / 1.9) ** 2 + (yy - ry) ** 2) - rr) / (10 * sc)) ** 2)
            base += (rip * 0.30 * k)[..., None] * np.array([0.65, 0.85, 1.0], np.float32)

        # halo behind the radiant being
        hl = float(ss(38, 52, t))
        if hl > 0.01:
            rr = np.sqrt(((A.xx - (W * 0.5 + dx)) / (W * 0.95)) ** 2 +
                         ((yy - (A.torso + dy)) / (H * 0.40)) ** 2)
            hal = np.clip(1 - rr, 0, 1) ** 2.4
            base += (hal * (0.30 * hl * (1 - 0.4 * fade)))[..., None] * np.array([0.80, 0.50, 1.0], np.float32)

        # soft key light on the face: keeps the identity readable when backlit
        fk = (0.55 + 0.45 * float(ss(10, 30, t))) * (1 - 0.55 * fade)
        fcx, fcy = (fx0 + fx1) * 0.5 + dx, (fy0 + fy1) * 0.5 + dy
        fill = np.exp(-(((A.xx - fcx) / ((fx1 - fx0) * 0.72)) ** 2 +
                        ((yy - fcy) / ((fy1 - fy0) * 0.78)) ** 2))
        base += (fill * alpha * (0.13 * fk))[..., None] * np.array([1.0, 0.94, 0.92], np.float32)

        st['dxdy'] = (dx, dy)
        st['alpha'] = alpha
        st['pa'] = pa
        st['front'] = front
        return base

    # ------------------------------------------------ particles
    def particles(self, t, base, st, layer):
        A, W, H, sc = self.A, self.W, self.H, self.sc
        lay = np.zeros((H, W, 3), np.float32)
        raybuf = None
        end = float(ss(54, 60, t))

        def splat(xs, ys, sizes, cols, inten, buf=None):
            buf = lay if buf is None else buf
            xs = np.atleast_1d(np.asarray(xs, np.float32))
            ys = np.atleast_1d(np.asarray(ys, np.float32))
            sizes = np.broadcast_to(np.asarray(sizes, np.float32), xs.shape)
            inten = np.broadcast_to(np.asarray(inten, np.float32), xs.shape)
            cols = np.broadcast_to(np.asarray(cols, np.float32), xs.shape + (3,))
            m = (xs > -60) & (xs < W + 60) & (ys > -60) & (ys < H + 60) & (inten > 0.012)
            if not m.any():
                return
            xs, ys, sz, cols, inten = xs[m], ys[m], sizes[m], cols[m], inten[m]
            keys = sorted(A.spr.keys())
            bucket = np.clip(np.digitize(sz, [2.6, 4.2, 6.4, 9.6, 15.0, 27.0]), 0, len(keys) - 1)
            for b in np.unique(bucket):
                sel = bucket == b
                spk = A.spr[keys[int(b)]]
                r = spk.shape[0] // 2
                for x, y, c, i in zip(xs[sel], ys[sel], cols[sel], inten[sel]):
                    xi, yi = int(x), int(y)
                    xa, xb = max(0, xi - r), min(W, xi + r + 1)
                    ya, yb = max(0, yi - r), min(H, yi + r + 1)
                    if xa >= xb or ya >= yb:
                        continue
                    sp = spk[ya - (yi - r):yb - (yi - r), xa - (xi - r):xb - (xi - r)]
                    buf[ya:yb, xa:xb] += (sp * i)[..., None] * c

        if layer == 'back':
            S = A.stars
            ph = S['ph'] + t * S['sp']
            inten = (0.30 + 0.70 * (0.5 + 0.5 * np.sin(ph))) * (0.5 + 0.8 * float(ss(0.5, 8.0, t)))
            inten *= 0.75 + 0.6 * end
            ys = (S['y'] + np.sin(t * 0.22 + S['ph']) * S['dr']) % H
            splat(S['x'], ys, S['r'] * 3, pal(S['c']), inten * 0.9)
            # ambient dust
            Du = A.dust
            ys = (Du['y'] - t * Du['sp']) % H
            xs = Du['x'] + np.sin(t * 0.4 + Du['ph']) * 20 * sc
            splat(xs, ys, Du['r'] * 3, pal(Du['c']), 0.16 + 0.2 * end)
            base += lay
            return base

        # ---------- front layers
        # orbiters
        if 6.0 < t < 59.9:
            O = A.orbit
            on = float(ss(6.0, 14.0, t)) * (0.7 + 0.6 * float(ss(28, 44, t)))
            th = O['ph'] + t * O['sp']
            dx, dy = st.get('dxdy', (0, 0))
            cxx, cyy = W * 0.5 + dx, A.torso + O['yc'] + dy * 0.9
            xx = cxx + np.cos(th + O['tilt']) * O['rad']
            yv = cyy + np.sin(th + O['tilt']) * O['rad'] * O['sq']
            depth = 0.5 + 0.5 * (0.5 + 0.5 * np.sin(th))
            splat(xx, yv, O['size'] * 3 * (0.7 + 0.6 * depth), pal(O['c']), on * depth * 1.25)

        # energy spirals: smooth luminous ribbons (segments + soft bloom)
        sp = float(ss(8.0, 13.0, t)) * (1 - float(ss(30.0, 40.0, t)))
        if sp > 0.01:
            dx, dy = st.get('dxdy', (0, 0))
            rib = np.zeros((H, W, 3), np.float32)
            for k in range(2):
                u = np.linspace(0, 1, 190)
                ang = u * TAU * 2.1 + t * 1.4 + k * TAU / 2
                rad = (80 + 300 * u) * sc
                cy0 = A.torso + dy * 0.85 - 110 * sc
                yv = cy0 + np.linspace(-1, 1, 190) * 250 * sc + np.sin(ang) * rad * 0.42
                xv = W * 0.5 + dx + np.cos(ang) * rad
                env = (0.2 + 0.8 * np.sin(u * math.pi)) * sp
                col = PALETTE[(k + 1) % 5]
                for i in range(189):
                    a = float(env[i]) * 0.20
                    cv2.line(rib, (int(xv[i]), int(yv[i])), (int(xv[i + 1]), int(yv[i + 1])),
                             tuple(float(v) for v in col * a), max(1, int(2.2 * sc)),
                             lineType=cv2.LINE_AA)
                # sparkles riding the ribbon
                sel = slice(0, 190, 7)
                splat(xv[sel], yv[sel], np.full(len(xv[sel]), 5 * sc),
                      pal(np.full(len(xv[sel]), ((k + 1) % 5) / 5.0)), env[sel] * 1.1)
            lay += rib + blur(rib, 4.0 * sc)

        # river of stars
        rv = float(ss(8.0, 16.0, t))
        if rv > 0.01:
            R = A.river
            xs = (R['x'] + t * R['sp']) % (W + 200 * sc) - 100 * sc
            ys = R['y'] + np.sin(t * 0.8 + R['ph']) * 8 * sc
            band = np.clip((ys - H * 0.5) / (H * 0.5), 0, 1) ** 0.7
            inten = rv * band * (0.35 + 0.35 * np.sin(t * 2.0 + R['ph']))
            splat(xs, ys, R['r'] * 3, pal(R['c']), inten * (0.8 + 0.5 * end))

        # inflow streams into the body
        I = A.inflow
        age = t - I['t0']
        m = (age > 0) & (age < I['dur'])
        if m.any():
            p = np.clip(age[m] / I['dur'][m], 0, 1)
            dx, dy = st.get('dxdy', (0, 0))
            tx = W * 0.5 + dx + np.sin(I['ang'][m] * 3) * 30 * sc
            ty = A.chest + dy + np.cos(I['ang'][m] * 2) * 130 * sc
            Rr = I['R0'][m] * (1 - 0.62 * p)
            ang = I['ang'][m] + p * 3.4 + I['wob'][m]
            splat(tx + np.cos(ang) * Rr, ty + np.sin(ang) * Rr * 0.8,
                  I['size'][m] * 3 * (0.8 + 0.6 * p), pal(I['c'][m]),
                  (np.sin(p * math.pi) ** 0.7) * 1.35)

        # bursts
        for B, gain in ((A.burst, 1.0), (A.burst2, 0.8)):
            bage = t - B['t0']
            m = (bage > 0) & (bage < B['life'])
            if m.any():
                p = bage[m] / B['life'][m]
                dx, dy = st.get('dxdy', (0, 0))
                dist = B['sp'][m] * (1 - np.exp(-2.4 * p)) / 2.4
                splat(W * 0.5 + dx + np.cos(B['ang'][m]) * dist,
                      A.chest + dy + np.sin(B['ang'][m]) * dist * 0.92,
                      B['size'][m] * 3 * (1 + 0.7 * p), pal(B['c'][m]),
                      np.clip(1.2 - p, 0, 1) ** 1.3 * 1.15 * gain)

        # body dissolve sparks
        D = A.diss
        dage = t - D['t0']
        m = (dage > 0) & (dage < D['life'])
        if m.any():
            p = dage[m] / D['life'][m]
            a = dage[m]
            dx, dy = st.get('dxdy', (0, 0))
            xx = D['x0'][m] + dx + D['vx'][m] * a + np.sin(a * D['fr'][m] + D['ph'][m]) * D['amp'][m]
            yv = D['y0'][m] + dy + D['vy'][m] * a
            splat(xx, yv, D['size'][m] * 3 * (1.1 + 0.5 * p), pal(D['c'][m]),
                  (np.sin(np.clip(p, 0, 1) * math.pi) ** 0.55) * 1.5)

        # rising wisps from the conversion front
        if 20.0 < t < 58.0 and st.get('front', 1e9) < H - 70 * sc:
            Wp = A.wisps
            fr = st.get('front', A.bottom)
            k = float(ss(20.0, 24.0, t)) * (1 - float(ss(54, 58, t)))
            if k > 0.01:
                dx, dy = st.get('dxdy', (0, 0))
                phs = (t * 0.6 + Wp['ph']) % 1.0
                col = pal(Wp['c'])
                for off, sp, ln, ph, w, c in zip(Wp['off'], Wp['sp'], Wp['ln'],
                                                 Wp['ph'], Wp['w'], col):
                    x = W * 0.5 + dx + off * 165 * sc
                    y0 = fr + math.sin(t * 1.7 + ph) * 12 * sc
                    y1 = y0 - ln * 0.55 * (0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * 2.3 + ph)))
                    a = k * (0.04 + 0.11 * (0.5 + 0.5 * math.sin(t * 3.1 + ph)))
                    cv2.line(lay, (int(x), int(y0)), (int(x + sp * 0.02), int(y1)),
                             tuple(float(v) for v in c * a), max(1, int(w * 2)), lineType=cv2.LINE_AA)

        # hand / chest glow
        hk = float(ss(18.0, 26.0, t)) * (1 - 0.4 * float(ss(48, 58, t)))
        if hk > 0.01:
            dx, dy = st.get('dxdy', (0, 0))
            for (hx, hy), r0 in ((A.hand_l, 42), (A.hand_r, 46)):
                yy2, xx2 = A.yy, A.xx
                g = np.clip(1 - np.sqrt(((xx2 - hx - dx) / (r0 * 2.6 * sc)) ** 2 +
                                        ((yy2 - hy - dy) / (r0 * 2.6 * sc)) ** 2), 0, 1) ** 2.6
                lay += (g * 0.5 * hk)[..., None] * np.array([0.75, 0.92, 1.0], np.float32)

        # shockwave rings
        for t0, base_r in ((41.3, 0.10), (51.6, 0.12)):
            if t0 < t < t0 + 2.6:
                k = float(ss(t0, t0 + 0.25, t)) * (1 - float(ss(t0 + 0.5, t0 + 2.6, t)))
                rr = (base_r + 1.1 * float(ease_out(ss(t0, t0 + 2.4, t)))) * H * 0.72
                cv2.circle(lay, (int(W * 0.5), int(A.chest)), int(rr),
                           (0.5 * k, 0.38 * k, 0.9 * k), max(1, int(6 * sc + 24 * sc * k)),
                           lineType=cv2.LINE_AA)

        # light rays
        rk = float(ss(34.0, 46.0, t))
        if rk > 0.01:
            raybuf = np.zeros((H, W, 3), np.float32)
            for a, wdt, spd, ph, L, c in zip(A.rays['ang'], A.rays['w'], A.rays['sp'],
                                             A.rays['ph'], A.rays['L'], A.rays['c']):
                ang = a + spd * t
                ln = 1.7 * H * L * float(ease_out(ss(34.0, 46.0, t)))
                inten = rk * (0.05 + 0.09 * (0.5 + 0.5 * math.sin(t * 2.4 + ph)))
                col = PALETTE[int(c * 5) % 5]
                cv2.line(raybuf, (int(W * 0.5), int(A.chest)),
                         (int(W * 0.5 + math.cos(ang) * ln), int(A.chest + math.sin(ang) * ln)),
                         tuple(float(v) for v in col * inten), max(1, int(3 * sc + 9 * sc * wdt)),
                         lineType=cv2.LINE_AA)

        # foreground bokeh + mist (in front of the subject)
        fg = float(ss(10.0, 20.0, t))
        if fg > 0.01:
            Bk = A.bokeh
            xs = Bk['x'] + np.sin(t * 0.3 + Bk['ph']) * 26 * sc
            ys = (Bk['y'] - t * Bk['sp']) % H
            for x, y, r, c, a in zip(xs, ys, Bk['r'], Bk['c'], Bk['a']):
                col = PALETTE[int(c * 5) % 5]
                cv2.circle(lay, (int(x), int(y)), max(2, int(r)), tuple(float(v) for v in col * a * fg * 0.55),
                           -1, lineType=cv2.LINE_AA)

        if raybuf is not None:
            lay += blur(raybuf, 8 * sc)
        lay = lay + blur(lay, 3 * sc) * 0.6
        base += lay
        return base

    # ------------------------------------------------ post
    def post(self, t, img):
        A, W, H, sc = self.A, self.W, self.H, self.sc
        gu = float(ss(2.0, 10.0, t))
        # bloom at reduced resolution (cheap + soft)
        half = downsample(img, 2.0)
        lum = half.mean(2, keepdims=True)
        hi = np.clip(lum - 0.80, 0, None)
        warm = half * np.clip(hi * 7.0, 0, 1)
        bl = (blur(warm, 3.5 * sc) * 0.30 + blur(warm, 11 * sc) * 0.17 + blur(warm, 26 * sc) * 0.09)
        img = img + upsample(bl, (W, H))
        end = float(ss(52, 60, t))
        if end > 0:
            q = downsample(img, 3.0)
            gl = blur(np.clip(q - 0.66, 0, None), 14 * sc) * (0.10 * end)
            img = img + upsample(gl, (W, H))

        # filmic curve + S
        img = np.clip(img, 0, None)
        img = img / (1.0 + (0.10 + 0.13 * gu) * img)
        l2 = np.clip(img.mean(2, keepdims=True), 0, 1)
        s = l2 * l2 * (3 - 2 * l2)
        img = img * (1.0 + (0.18 + 0.40 * gu) * (s - l2))
        img = np.clip((img - 0.008 * gu) / (1.0 - 0.008 * gu) * (1.0 + 0.03 * gu), 0, 1)
        img = img * (1 - 0.03 * gu) + np.array([0.026, 0.012, 0.048], np.float32) * gu * (1 - np.clip(img, 0, 1))
        img = img * (1.0 + gu * np.array([-0.015, -0.005, 0.02], np.float32))
        img *= A.vign

        # cheap chromatic aberration: radial channel scale via remap on a small grid
        ca = 0.0013 + 0.0012 * float(ss(20, 50, t))
        if ca > 0.0014:
            M = np.float32([[1 + ca, 0, -W * ca / 2], [0, 1 + ca, -H * ca / 2]])
            r = cv2.warpAffine(img[..., 2], M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            M2 = np.float32([[1 - ca, 0, W * ca / 2], [0, 1 - ca, H * ca / 2]])
            b = cv2.warpAffine(img[..., 0], M2, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            img = np.dstack([b, img[..., 1], r])

        gi = int(t * FPS) % len(A.grain)
        img = img + A.grain[gi] * (0.010 + 0.006 * gu)
        return np.clip(img, 0, 1)

    # ------------------------------------------------ frame
    def frame(self, t):
        W, H, sc = self.W, self.H, self.sc
        st = {}
        img = self.background(t)
        img = self.portal_layer(t, img)
        img = self.vision(t, img)
        img = self.particles(t, img, st, 'back')
        img = self.person(t, img, st)
        img = self.particles(t, img, st, 'front')
        img = self.post(t, img)

        # camera: slow push, gentle orbit, crane up, impact shake
        z = 1.0 + 0.055 * float(ease_io(t / self.dur)) + 0.035 * float(ss(48, 60, t))
        rot = -1.6 * float(ss(22, 52, t)) + 0.8 * float(ss(52, 60, t))
        M = cv2.getRotationMatrix2D((W / 2, H * 0.52), rot, z)
        M[0, 2] += math.sin(t * 0.21) * 5 * sc
        M[1, 2] += -26 * sc * float(ss(0, self.dur, t))
        for t0, amp in ((41.3, 9.0), (51.6, 5.0)):
            if t0 < t < t0 + 1.0:
                k = math.exp(-(t - t0) * 5.0)
                M[0, 2] += math.sin(t * 68.0) * amp * sc * k
                M[1, 2] += math.cos(t * 61.0) * amp * sc * k
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        fade = float(ss(0.0, 2.2, t))
        img = img * fade
        return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


# ---------------------------------------------------------------- audio
def write_audio(path, dur=DUR, sr=48000):
    n = int(dur * sr)
    t = np.arange(n) / sr
    rng = np.random.default_rng(5)

    def env(a, b, c, d):
        return ss(a, b, t) * (1 - ss(c, d, t))

    # evolving drone
    f = 40 + 10 * ss(0, 40, t) + 4 * ss(40, 58, t)
    phase = TAU * np.cumsum(f) / sr
    drone = 0.42 * np.sin(phase) + 0.20 * np.sin(1.5 * phase + 0.4) + 0.10 * np.sin(2.0 * phase + 1.1)
    drone *= 0.55 + 0.45 * ss(2, 40, t)

    # pad chords swelling through the piece
    pad = np.zeros(n)
    chords = [
        ((110.0, 164.8, 261.6), 3, 20),
        ((123.5, 185.0, 293.7), 16, 34),
        ((146.8, 220.0, 349.2), 30, 46),
        ((110.0, 164.8, 329.6), 44, 60),
    ]
    for notes, a, b in chords:
        g = env(a - 2, a + 4, b - 2, b + 4)
        for k, fr in enumerate(notes):
            pad += g * (0.055 / (1 + k)) * np.sin(TAU * fr * t + k)
    # shimmer / risers
    noise = rng.normal(0, 1, n)
    noise = np.convolve(noise, np.ones(20) / 20, mode='same')
    riser = noise * (env(6, 20, 24, 30) * 0.35 + env(28, 40, 42, 46) * 0.45 + env(46, 54, 56, 59) * 0.4)
    # impact swells
    imp = np.zeros(n)
    for t0, g in ((41.3, 0.55), (51.6, 0.4), (25.3, 0.3)):
        k = np.clip(t - t0, 0, None)
        imp += (t > t0) * np.exp(-k * 2.2) * np.sin(TAU * 58 * k) * g
    # glass bells
    bells = np.zeros(n)
    for i in range(110):
        st = rng.uniform(2.0, 58.0)
        fr = rng.choice([880, 1046.5, 1174.7, 1318.5, 1568, 1760, 2093, 2637])
        idx = int(st * sr)
        L = min(int(0.8 * sr), n - idx)
        if L <= 0:
            continue
        tt = np.arange(L) / sr
        bells[idx:idx + L] += np.sin(TAU * fr * tt) * np.exp(-tt * 5.0) * rng.uniform(0.012, 0.05)
    mix = drone * 0.9 + pad + riser + imp + bells
    mix *= ss(0, 2.0, t) * (1 - ss(58.6, 60.0, t))
    mix = np.tanh(mix * 1.05) * 0.85
    st_ = np.stack([mix, np.roll(mix, int(0.012 * sr))], 1)
    pcm = (np.clip(st_, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, 'wb') as fh:
        fh.setnchannels(2)
        fh.setsampwidth(2)
        fh.setframerate(sr)
        fh.writeframes(pcm.tobytes())


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', type=int, default=1920)
    ap.add_argument('--out', default=None)
    ap.add_argument('--preview', action='store_true')
    ap.add_argument('--times', default=None, help='comma separated preview times')
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--nparts', type=int, default=1)
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()

    sc = Scene(args.res)

    if args.preview:
        ts = [float(x) for x in args.times.split(',')] if args.times else \
            [1.0, 6.0, 10.0, 14.0, 18.0, 22.0, 26.0, 30.0, 34.0, 38.0, 42.0, 46.0, 50.0, 54.0, 57.5, 59.5]
        tiles = []
        for t in ts:
            f = sc.frame(t)
            f = cv2.resize(f, (300, 533))
            cv2.putText(f, f'{t:.0f}s', (6, 22), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(f)
        while len(tiles) % 8:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]
        cv2.imwrite('work/preview2.jpg', cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        print('preview -> work/preview2.jpg')
        return

    out = args.out or 'cosmic_river_60s.mp4'
    total = int(DUR * FPS)
    per = (total + args.nparts - 1) // args.nparts
    f0, f1 = args.part * per, min(total, (args.part + 1) * per)
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ff, '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{sc.W}x{sc.H}',
           '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '20',
           '-pix_fmt', 'yuv420p', '-g', '60', '-an', out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for i in range(f0, f1):
        p.stdin.write(sc.frame(i / FPS).tobytes())
        if i % 60 == 0:
            print(f'[{args.part}] frame {i}/{f1}', flush=True)
    p.stdin.close()
    p.wait()
    print('done', out, os.path.getsize(out) / 1e6, 'MB')


if __name__ == '__main__':
    main()
