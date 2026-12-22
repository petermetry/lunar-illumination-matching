"""Map / descent image pairs of the same site under different Sun positions."""

from lunar import *
import cv2

GSD, N = 2.0, 640  # map: 640 x 640 px at 2 m


def site(seed):
    return make_terrain(
        N, GSD, seed, relief=9, beta=4.0, dmin=9, dmax=420, density=0.45, slope_b=1.9
    )


def ortho(ter, sun, rng=None):
    """Map-projected image: every DEM cell seen from straight above."""
    ax = ter.axis()
    X, Y = np.meshgrid(ax, ax[::-1])
    lit = ter.shadow(sun)
    I = (
        shade(ter, sun, np.array([0, 0, 1.0]), X.ravel(), Y.ravel(), lit).reshape(N, N)
        + 0.004 * ter.albedo[::-1]
    )
    return camera_dn(I, rng or np.random.default_rng(0))


def descent(ter, sun, rng, h=700.0, px=320, off=90.0, tilt=6.0, exact=False):
    """Camera view near the site centre.  Returns the image rectified to map scale with the (imperfect) navigation
    state and the true similarity from rectified pixel to map pixel, as a function."""
    p = np.array([*rng.uniform(-off, off, 2), h * rng.uniform(0.85, 1.15)])
    t = np.radians(tilt) * rng.normal(size=3) * [0.5, 0.5, 1]
    up = np.array([np.sin(t[2]), np.cos(t[2]), 0])
    R = look_at(p, p + np.array([np.tan(t[0]), np.tan(t[1]), -1]), up)
    f = px * 1.0
    I, _, _ = render(ter, p, R, f, px, px, sun)
    img = camera_dn(I, rng)
    # navigation errors: position (what must be estimated), altitude 2 %, attitude 0.5 deg
    pe = np.array([*rng.uniform(-80, 80, 2), 0.02 * h * rng.normal()])
    te = np.radians(0.5) * rng.normal(size=3)
    Rn = cv2.Rodrigues(te)[0] @ R
    pn = p + pe
    g = (np.arange(192) - 95.5) * GSD
    zg = float(ter.sample(ter.z, p[0], p[1]))
    X, Y = np.meshgrid(g, -g)
    c = pn[:2] + (pn[2] - zg) * np.array(
        [(Rn[0, 2] / -Rn[2, 2]), (Rn[1, 2] / -Rn[2, 2])]
    )  # nominal boresight point on the ground
    W = np.stack([X + c[0], Y + c[1], np.full_like(X, zg)], -1)
    q = (W - pn) @ Rn
    u = f * q[..., :2] / q[..., 2:] + (px - 1) / 2
    rect = cv2.remap(img, u.astype(np.float32), None, cv2.INTER_LINEAR)
    # truth: ground point really seen at each rectified pixel (flat-Earth at local height is enough for the centre)
    d = np.concatenate([(u - (px - 1) / 2) / f, np.ones_like(u[..., :1])], -1) @ R.T
    s = (zg - p[2]) / d[..., 2]
    G = p + d * s[..., None]
    for _ in range(3):
        s = (ter.sample(ter.z, G[..., 0], G[..., 1]) - p[2]) / d[..., 2]
        G = p + d * s[..., None]
    tm = np.stack(
        [(G[..., 0] - ter.x0) / GSD, (N - 1) - (G[..., 1] - ter.x0) / GSD], -1
    )  # map pixel (col,row)
    nom = np.stack([(W[..., 0] - ter.x0) / GSD, (N - 1) - (W[..., 1] - ter.x0) / GSD], -1)
    return rect, tm.astype(np.float32), nom[0, 0].astype(np.float32), img
