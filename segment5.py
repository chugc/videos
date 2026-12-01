"""Final matte: shape prior (traced polygon) + colour evidence."""
import cv2
import numpy as np

img = cv2.imread('assets/hero.jpg')
H, W = img.shape[:2]
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
b, g, r = [img[..., i].astype(np.int16) for i in range(3)]
h, s, v = [hsv[..., i].astype(np.int16) for i in range(3)]
yg, xg = np.mgrid[0:H, 0:W]

PTS = [(533, 710), (548, 716), (560, 740), (562, 762), (557, 790), (552, 808), (543, 818),
 (560, 832), (578, 845), (590, 862), (596, 890), (597, 918), (603, 945), (612, 968),
 (622, 988), (632, 1003), (645, 1012), (660, 1018), (668, 1030), (665, 1042),
 (648, 1046), (632, 1040), (616, 1028), (604, 1010), (597, 998), (590, 1002),
 (590, 1040), (587, 1080), (586, 1100), (590, 1112), (592, 1128), (586, 1140),
 (582, 1200), (579, 1250), (579, 1292), (584, 1306), (560, 1312), (520, 1316),
 (480, 1316), (462, 1304), (456, 1270), (454, 1230), (456, 1190), (460, 1150),
 (466, 1118), (472, 1104), (478, 1090), (480, 1060), (470, 1050), (462, 1030),
 (456, 1000), (452, 960), (452, 925), (450, 890), (455, 865), (470, 845),
 (492, 832), (508, 822), (512, 808), (508, 785), (509, 760), (513, 735), (520, 718)]
poly = np.zeros((H, W), np.uint8)
cv2.fillPoly(poly, [np.array(PTS, np.int32)], 255)
shape = cv2.dilate(poly, np.ones((7, 7), np.uint8)) > 0        # +3px tolerance

# ---- colour evidence ----
purple = (h > 122) & (h < 180) & (s > 55) & (v > 30)
denim = (b > r + 4) & (h > 85) & (h < 142) & (s > 8) & (v > 30)
corridors = np.zeros((H, W), bool)                              # skin is only allowed here
corridors[710:830, 490:605] = True                              # face / neck
corridors[828:1075, 438:515] = True                             # left arm
corridors[900:1075, 570:702] = True                             # right arm + hand
skinc = ((ycrcb[..., 1] > 132) & (ycrcb[..., 1] < 185) & (ycrcb[..., 2] > 78)
         & (ycrcb[..., 2] < 135) & (v > 55) & corridors)
dark = (v < 105) & (s < 110)                                    # hair, collar, sandals
head_zone = (yg > 700) & (yg < 835) & (xg > 490) & (xg < 610)
dark_ok = dark & head_zone
feet = (yg > 1262)
fgcolour = purple | denim | skinc | dark_ok | feet

# ---- background evidence ----
veg = (h > 30) & (h < 96) & (s > 55) & (v > 30) & ~denim
cream = (v > 150) & (s < 48) & ~denim
beige = (h < 28) & (s > 60) & (v > 85) & ~skinc & ~purple
bgc = veg | cream | beige

a = shape & (fgcolour | ~bgc)
a = (a * 255).astype(np.uint8)
a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
# fill enclosed holes
inv = cv2.bitwise_not(a); ffl = inv.copy(); mm = np.zeros((H + 2, W + 2), np.uint8)
cv2.floodFill(ffl, mm, (0, 0), 0)
holes = (ffl > 0) & (a == 0)
a[ffl > 0] = 255
a[(bgc & ~fgcolour & ~holes)] = 0
# cream / wall remnants inside enclosed holes (between the legs, by the hands)
a[cream & ~fgcolour & ~skinc] = 0
a[veg & ~fgcolour] = 0
# strip bright neutral fringes (wall / sky haze) that hug the silhouette
a8 = (a > 120).astype(np.uint8) * 255
edge_zone = (cv2.dilate(a8, np.ones((13, 13), np.uint8)) > 0) & (cv2.erode(a8, np.ones((9, 9), np.uint8)) == 0)
frac = (v > 138) & (s < 52) & ~fgcolour
a[edge_zone & frac] = 0
# keep the substantial blobs only
n, lab, stats, _ = cv2.connectedComponentsWithStats((a > 120).astype(np.uint8), 8)
if n > 2:
    order = np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1] + 1
    keep = np.zeros((H, W), bool)
    for i in order:
        if stats[i, cv2.CC_STAT_AREA] > 500:
            keep |= (lab == i)
    a = np.where(keep, a, 0).astype(np.uint8)
# clean sole: fade the matte out just above the sandals so no grass rides along
ff = np.clip((1294 - yg.astype(np.float32)) / 14.0, 0, 1)
a = (a.astype(np.float32) * ff).astype(np.uint8)
a = cv2.medianBlur(a, 5)
alpha = cv2.GaussianBlur(a, (0, 0), 1.2)
alpha = np.clip(alpha.astype(np.float32) * 1.45 - 25, 0, 255).astype(np.uint8)
cv2.imwrite('assets/matte.png', alpha)

mag = np.zeros_like(img); mag[..., 0] = 140; mag[..., 2] = 110
prev = (img.astype(np.float32) * (alpha[..., None] / 255.0) + mag * (1 - alpha[..., None] / 255.0))
cv2.imwrite('work/m5.jpg', cv2.resize(prev[690:1340, 400:700], None, fx=1.73, fy=1.73))
print('ok')
