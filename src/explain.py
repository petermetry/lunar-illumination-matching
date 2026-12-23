"""One crater under three Suns: what stays the same?  Writes ../figures/edges.png."""

import sys
from matplotlib.colors import hsv_to_rgb
from plotstyle import *
from evaluate import *

F = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "figures")
ter = site(5003)
LD = Learned(f"{OUT}/descriptor.pt")
x, y, D = max(
    (c[:3] for c in ter.craters if 120 < c[2] < 260 and max(abs(c[0]), abs(c[1])) < 400),
    key=lambda c: c[2],
)
j, i = int((x - ter.x0) / GSD), int((N - 1) - (y - ter.x0) / GSD)
r = int(0.85 * D / GSD)
cut = lambda f: f[..., i - r : i + r, j - r : j + r]
corr = lambda a, b: float(
    np.sum((a - a.mean((-1, -2), keepdims=True)) * (b - b.mean((-1, -2), keepdims=True)))
    / np.sqrt(
        np.sum((a - a.mean((-1, -2), keepdims=True)) ** 2)
        * np.sum((b - b.mean((-1, -2), keepdims=True)) ** 2)
    )
)
S = [("Sun on the left", 180), ("Sun moved by 90\u00b0", 90), ("Sun moved by 180\u00b0", 0)]
I = [ortho(ter, sun_vector(a, 20), np.random.default_rng(1)) for _, a in S]
G = {
    "grey values": [cut(f_gray(q)) for q in I],
    "edge directions": [cut(f_orient(q)) for q in I],
    "learned": [cut(LD(q)) for q in I],
}
fig, ax = plt.subplots(2, 4, figsize=(7.2, 3.9), width_ratios=(1, 1, 1, 0.95))
for k, (t, a) in enumerate(S):
    q = cut(I[k])
    ax[0, k].imshow(q, cmap="gray")
    ax[0, k].set_title(t)
    g = cv2.GaussianBlur(I[k], (0, 0), 1.5).astype(np.float32)
    gx, gy = cut(cv2.Sobel(g, cv2.CV_32F, 1, 0)), cut(cv2.Sobel(g, cv2.CV_32F, 0, 1))
    m = np.hypot(gx, gy)
    ax[1, k].imshow(
        hsv_to_rgb(
            np.stack(
                [
                    (np.arctan2(gy, gx) % np.pi) / np.pi,
                    np.full_like(m, 0.85),
                    np.clip(m / np.percentile(m, 97), 0, 1),
                ],
                -1,
            )
        )
    )
    d = np.array([np.cos(np.radians(a)), -np.sin(np.radians(a))])
    ax[0, k].annotate(
        "",
        r + 0.45 * r * d,
        r + 0.95 * r * d,
        arrowprops=dict(arrowstyle="-|>", color=C["gold"], lw=2.5),
    )
    noaxis(ax[0, k])
    noaxis(ax[1, k])
ax[0, 0].set_ylabel("brightness")
ax[1, 0].set_ylabel("edge direction (colour)")
b = fig.add_subplot(ax[0, 3].get_gridspec()[:, 3])
[a.remove() for a in ax[:, 3]]
for q, (n, c, h) in enumerate(zip(G, (C["orange"], C["blue"], C["purple"]), ("", "//", ".."))):
    v = [corr(G[n][0], G[n][k]) for k in (1, 2)]
    b.bar(np.arange(2) + 0.27 * (q - 1), v, 0.25, color=c, hatch=h, edgecolor="w", label=n)
    [
        b.text(p + 0.27 * (q - 1), max(u, 0) + 0.03, f"{u:.2f}", ha="center", fontsize=7)
        for p, u in enumerate(v)
    ]
    print(n, np.round(v, 2))
b.axhline(0, color="k", lw=0.8)
b.set(
    xticks=[0, 1],
    xticklabels=["90\u00b0", "180\u00b0"],
    title="Correlation with\nthe first image",
    ylim=(-1.05, 1.5),
)
b.legend(fontsize=7.5, loc="upper center")
fig.savefig(f"{F}/edges.png")
print("crater diameter", D)
