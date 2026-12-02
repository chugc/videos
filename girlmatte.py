"""Soft 'apparition' mask for the girl's portrait.

No hard cut-out: an oval of light centred on her face, feathered by ~30% of its
radius, with the bright indoor background (yellow wall / red frame) suppressed so
only she remains inside the glow.
"""
import cv2, numpy as np

SRC = 'assets/girl.jpg'
OUT_RGB = 'assets/girl_s.jpg'
OUT_A = 'assets/girl_a.png'


def face_bbox(img):
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    skin = ((cr > 133) & (cr < 178) & (cb > 80) & (cb < 132) & (y > 60)).astype(np.uint8)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(skin, 8)
    if n < 2:
        return 0, 0, img.shape[1], img.shape[0]
    i = 1 + int(np.argmax(stats[1:, 4]))
    x, y_, w, h, _ = stats[i]
    return x, y_, w, h


def main():
    img = cv2.imread(SRC)
    h, w = img.shape[:2]
    # head + hijab, measured off the portrait (see work/girl_grid2.jpg)
    cx, cy = 770.0, 950.0
    rx, ry = 520.0, 700.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    oval = np.clip((1.0 - r) / 0.42, 0, 1)
    oval = oval * oval * (3 - 2 * oval)
    # suppress the bright indoor background inside the oval
    b, g, rr = img[..., 0].astype(np.float32), img[..., 1].astype(np.float32), img[..., 2].astype(np.float32)
    bright = ((rr > 130) & (g > 105) & (b < 115)).astype(np.float32)
    bright = cv2.GaussianBlur(bright, (0, 0), 30)
    ring = np.clip((r - 0.52) / 0.34, 0, 1)      # only the outer ring, never her face
    a = np.clip(oval * (1.0 - 0.80 * np.clip(bright * 1.8, 0, 1) * ring), 0, 1)
    cv2.imwrite(OUT_A, (a * 255).astype(np.uint8))
    cv2.imwrite(OUT_RGB, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    bg = np.zeros_like(img, np.float32)
    bg[:] = (70, 45, 120)
    comp = img.astype(np.float32) * a[..., None] + bg * (1 - a[..., None])
    cv2.imwrite('work/girl_prev.jpg', cv2.resize(comp.astype(np.uint8), (w // 2, h // 2)), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print('alpha mean', round(float(a.mean()), 3))


if __name__ == '__main__':
    main()
