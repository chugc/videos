"""Silhouette matte for the river portrait (soft-edged, no hard cut-out look)."""
import cv2
import numpy as np

SRC = 'assets/hero2.jpg'
OUT = 'assets/matte2.png'

PTS = [(455,398),(474,402),(492,420),(499,450),(501,478),(498,508),(492,535),(481,558),(470,573),
 (472,583),(478,599),(484,615),(494,627),
 (512,637),(540,651),(572,665),(592,683),(604,705),(610,742),(610,790),(608,830),(602,862),
 (596,874),(590,892),(588,932),(580,982),(570,1042),(560,1102),(552,1152),(548,1186),
 (550,1232),(542,1296),
 (300,1296),(288,1240),(282,1180),(276,1120),(272,1060),(268,1000),(266,950),(264,928),
 (250,920),(232,914),(215,905),(203,890),(199,874),(206,858),(222,844),(240,833),(246,818),
 (248,790),(250,760),(252,730),(262,710),(274,690),(296,672),(326,658),(360,648),(390,636),
 (404,618),(410,600),(404,586),(396,572),(386,550),(379,520),(378,490),(382,460),(392,432),(410,410),(432,400)]

img = cv2.imread(SRC)
H, W = img.shape[:2]

# smooth the traced outline (chaikin subdivision) so it has no polygon corners
pts = np.array(PTS, np.float32)
for _ in range(3):
    out = []
    n = len(pts)
    for i in range(n):
        p, q = pts[i], pts[(i + 1) % n]
        out.append(0.75 * p + 0.25 * q)
        out.append(0.25 * p + 0.75 * q)
    pts = np.array(out, np.float32)

mask = np.zeros((H, W), np.uint8)
cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255)
# shave the fringe and soften the edge so it reads as light falloff, not a scissor cut
mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
alpha = cv2.GaussianBlur(mask, (0, 0), 2.6)
alpha = np.clip(alpha.astype(np.float32) * 1.25 - 18, 0, 255).astype(np.uint8)
cv2.imwrite(OUT, alpha)

prev = np.dstack([img.astype(np.float32) * (alpha[..., None] / 255.0) +
                  np.full_like(img, (110, 20, 140), np.float32) * (1 - alpha[..., None] / 255.0)])
cv2.imwrite('work/matte2_prev.jpg', np.clip(prev, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 88])
print('matte2 written', alpha.shape, int((alpha > 40).sum()))
