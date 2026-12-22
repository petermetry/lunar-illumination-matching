"""Template-grid matching in different feature spaces, plus keypoint baselines.
Input: rectified descent image (192 px), map (640 px), predicted map position of its corner.
Output: matched pixel pairs after a robust similarity fit."""

import cv2, numpy as np, torch, torch.nn as nn

SR, T = 48, 40  # search radius and template size [px]
GX, GY = np.meshgrid(np.arange(12, 192 - 12 - T + 1, 16), np.arange(12, 192 - 12 - T + 1, 16))
GRID = np.c_[GX.ravel(), GY.ravel()]


def fit(a, b, thr=2.5):
    """RANSAC similarity b = S a.  Returns inlier mask and matrix."""
    if len(a) < 4:
        return None
    M, m = cv2.estimateAffinePartial2D(
        a.astype(np.float32),
        b.astype(np.float32),
        ransacReprojThreshold=thr,
        maxIters=5000,
        confidence=0.999,
    )
    if M is None:
        return None
    s = np.hypot(M[0, 0], M[1, 0])
    r = abs(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    m = m[:, 0].astype(bool)
    return (
        (M, m) if 0.85 < s < 1.15 and r < 8 and m.sum() >= 5 else None
    )  # consistent with the navigation prior


def dense(fr, fm, corner, mask=None):
    """fr, fm: (C,H,W) feature stacks.  Zero-mean normalised correlation of every template over the search window."""
    cx, cy = int(round(corner[0])), int(round(corner[1]))
    A, B, S = [], [], []
    for x, y in GRID:
        t = fr[:, y : y + T, x : x + T]
        x0, y0 = cx + x - SR, cy + y - SR
        if x0 < 0 or y0 < 0 or x0 + T + 2 * SR > fm.shape[2] or y0 + T + 2 * SR > fm.shape[1]:
            continue
        w = fm[:, y0 : y0 + T + 2 * SR, x0 : x0 + T + 2 * SR]
        r = 0
        for c in range(len(t)):
            r = r + cv2.matchTemplate(
                w[c], t[c], cv2.TM_CCOEFF if len(t) > 1 else cv2.TM_CCOEFF_NORMED
            )
        _, v, _, (i, j) = cv2.minMaxLoc(r)
        dx = dy = 0.0
        if 0 < i < r.shape[1] - 1 and 0 < j < r.shape[0] - 1:
            q = r[j, i - 1 : i + 2]
            dx = 0.5 * (q[0] - q[2]) / (q[0] - 2 * q[1] + q[2] - 1e-9)
            q = r[j - 1 : j + 2, i]
            dy = 0.5 * (q[0] - q[2]) / (q[0] - 2 * q[1] + q[2] - 1e-9)
        A.append((x + T / 2 - 0.5, y + T / 2 - 0.5))
        B.append((x0 + i + dx + T / 2 - 0.5, y0 + j + dy + T / 2 - 0.5))
        S.append((v - r.mean()) / (r.std() + 1e-9))
    return np.array(A), np.array(B), np.array(S)


def f_gray(I):
    return cv2.GaussianBlur(I, (0, 0), 0.8).astype(np.float32)[None]


def f_orient(I, nb=8):
    """Oriented-gradient channels with direction taken modulo 180 deg, so a relit edge of opposite sign still agrees."""
    g = cv2.GaussianBlur(I, (0, 0), 1.0).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    th = np.arange(nb) * np.pi / nb
    F = np.abs(gx[None] * np.cos(th)[:, None, None] + gy[None] * np.sin(th)[:, None, None]) ** 1.0
    F = np.stack([cv2.GaussianBlur(f, (0, 0), 1.5) for f in F.astype(np.float32)])
    return (F / np.sqrt((F**2).sum(0) + 20.0)).astype(np.float32)


class Net(nn.Module):
    """Dense descriptor: 6 convolutions, receptive field 45 px, 16 channels, unit length."""

    def __init__(self, c=32, d=16):
        super().__init__()
        L, k = [], 1
        for dil in (1, 1, 2, 3, 5, 8):
            L += [nn.Conv2d(k, c, 3, padding=dil, dilation=dil), nn.BatchNorm2d(c), nn.ReLU()]
            k = c
        self.f = nn.Sequential(*L, nn.Conv2d(c, d, 1))

    def forward(self, x):
        return nn.functional.normalize(self.f(x), dim=1)


def norm_t(I):
    x = torch.as_tensor(np.asarray(I, np.float32))[..., None, :, :] / 255.0
    return (x - x.mean((-1, -2), True)) / (x.std((-1, -2), keepdim=True) + 1e-3)


class Learned:
    def __init__(self, path):
        self.net = Net()
        self.net.load_state_dict(torch.load(path))
        self.net.eval()

    def __call__(self, I):
        with torch.no_grad():
            return self.net(norm_t(I[None]))[0].numpy()


def keypoints(kind, I, M, corner):
    d = dict(
        SIFT=lambda: cv2.SIFT_create(3000, contrastThreshold=0.01),
        ORB=lambda: cv2.ORB_create(3000, fastThreshold=5),
    )[kind]()
    x0, y0 = np.maximum(np.round(corner).astype(int) - SR - 8, 0)
    W = M[y0 : y0 + 192 + 2 * SR + 16, x0 : x0 + 192 + 2 * SR + 16]
    k1, d1 = d.detectAndCompute(I, None)
    k2, d2 = d.detectAndCompute(W, None)
    if d1 is None or d2 is None or len(k2) < 2:
        return np.zeros((0, 2)), np.zeros((0, 2)), None
    m = [
        p[0]
        for p in cv2.BFMatcher(cv2.NORM_L2 if kind == "SIFT" else cv2.NORM_HAMMING).knnMatch(
            d1, d2, k=2
        )
        if len(p) == 2 and p[0].distance < 0.85 * p[1].distance
    ]
    return (
        np.array([k1[q.queryIdx].pt for q in m]).reshape(-1, 2),
        np.array([k2[q.trainIdx].pt for q in m]).reshape(-1, 2) + [x0, y0],
        None,
    )
