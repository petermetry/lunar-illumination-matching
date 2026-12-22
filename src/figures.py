import json
from plotstyle import *
from evaluate import *

F = os.path.join(here, "..", "figures")
R = json.load(open(f"{OUT}/results.json"))
E = R["errors"]
n = R["n"]
M = {
    "SIFT": (C["grey"], "s", "SIFT"),
    "ORB": (C["light"], "D", "ORB"),
    "grey correlation": (C["orange"], "^", "grey-level correlation"),
    "learned descriptor": (C["purple"], "v", "learned descriptor"),
    "oriented gradients": (C["blue"], "o", "oriented gradients"),
    "re-rendered DEM": (C["green"], "P", "map relit from DEM"),
}
ok = lambda v: 100 * np.mean([q[0] < 2 for q in v])

ter = site(5003)
FT = {"oriented gradients": f_orient}
fig, ax = plt.subplots(2, 4, figsize=(7.2, 3.9))
s0 = sun_vector(200, 20)
dem = coarse(ter, seed=3)


def matched(ax, W, a, b, c, title):
    """Show a part of the map with the templates that agree on one position (circles) and the others (crosses)."""
    m = fit(a, b)
    g = np.zeros(len(a), bool) if m is None else m[1]
    x0, y0 = c.astype(int) - 8
    ax.imshow(W[y0 : y0 + 208, x0 : x0 + 208], cmap="gray")
    ax.plot(*(b[g] - [x0, y0]).T, "o", mfc="none", color=C["gold"], ms=5, mew=1.2)
    ax.plot(*(b[~g] - [x0, y0]).T, "x", color=C["red"], ms=4, mew=1)
    ax.set_title(f"{title}: {g.sum()} of {len(g)} agree", fontsize=8)
    ax.set(xlim=(-0.5, 207.5), ylim=(207.5, -0.5))


for j, d in enumerate((0, 90, 180)):
    r, (I, Mp, tm, c, Pr) = case(ter, dem, FT, s0, sun_vector(200 + d, 20), 31)
    ax[0, j].imshow(I, cmap="gray")
    ax[0, j].set_title(f"Camera, Sun moved {d}\u00b0", fontsize=8)
    a, b, _ = dense(f_orient(I), f_orient(Mp), c)
    matched(ax[1, j], Mp, a, b, c, "Map")
    if d == 90:
        ax[0, 3].imshow(I, cmap="gray")
        ax[0, 3].set_title("Camera, Sun moved 90\u00b0", fontsize=8)
        a, b, _ = dense(f_gray(I), f_gray(Pr), c)
        matched(ax[1, 3], Pr, a, b, c, "Relit map")
[noaxis(a) for a in ax.flat]
ax[1, 0].set_ylabel("map")
ax[0, 0].set_ylabel("lander camera")
fig.savefig(f"{F}/example.png")
plt.close(fig)

fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.0), width_ratios=(1.15, 1))
ax = ax.ravel()
for k, (c, mk, l) in M.items():
    for a, tag in ((ax[0], "azimuth"), (ax[1], "elevation")):
        x = [float(q) for q in E[tag][k]]
        a.plot(
            x,
            [ok(v) for v in E[tag][k].values()],
            marker=mk,
            color=c,
            label=l,
            ls=LS[list(M).index(k) % 5],
            lw=1.3,
            ms=6 if k == "learned descriptor" else 4,
        )
ax[0].set(
    xlabel="change of the Sun's azimuth [deg]",
    ylabel="images matched [%]",
    title=f"Azimuth, {n} sites each",
    xticks=[0, 45, 90, 135, 180],
    ylim=(-4, 106),
)
ax[1].set(
    xlabel="Sun elevation at descent [deg]",
    title="Elevation, azimuth changed by 90 deg",
    ylim=(-4, 106),
    xscale="log",
    xticks=[3, 6, 12, 25, 45],
    xticklabels=["3", "6", "12", "25", "45"],
)
ax[1].minorticks_off()
Tn = list(E["terrain"]["ORB"])
K = ["grey correlation", "oriented gradients", "learned descriptor", "re-rendered DEM"]
for i, k in enumerate(K):
    y = [ok(E["terrain"][k][t]) for t in Tn]
    x = np.arange(len(Tn)) + (i - 1.5) * 0.2
    ax[2].bar(x, y, 0.18, color=M[k][0], hatch=["", "//", "..", "xx"][i], edgecolor="w", lw=0.4)
    [ax[2].text(p, v + 2, f"{v:.0f}", ha="center", fontsize=6.5) for p, v in zip(x, y) if v < 99]
ax[2].set(
    xticks=range(len(Tn)),
    xticklabels=["as in\ntraining", "few\ncraters", "rough", "strong\nalbedo"],
    ylabel="images matched [%]",
    title="Other terrain, 90 deg",
    ylim=(0, 112),
    yticks=[0, 50, 100],
)
q = R["dem_quality"]
ax[3].plot([float(k) for k in q], [100 * v for v in q.values()], "P-", color=C["green"])
ax[3].set(
    xscale="log",
    xticks=[4, 8, 16, 32],
    xticklabels=["4", "8", "16", "32"],
    xlabel="grid of the elevation model [m]",
    title="How good an elevation model?",
    ylim=(-4, 106),
)
ax[3].minorticks_off()
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
[letter(a, s) for a, s in zip(ax, "abcd")]
fig.savefig(f"{F}/results.png")
for tag in E:
    print(tag)
    [
        print(
            "  %-20s" % k,
            {
                x: (
                    round(ok(v)),
                    round(float(np.median([q[0] for q in v if q[0] < 2] or [np.nan])), 2),
                )
                for x, v in E[tag][k].items()
            },
        )
        for k in M
    ]
