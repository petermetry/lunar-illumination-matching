"""The Sun moves around the site while the map stays the same.  Writes ../figures/sun.gif; about 3 min on one core."""

import sys
from plotstyle import *
from evaluate import *

F = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "figures")
if __name__ == "__main__":
    ter = site(5003)
    dem, s0 = coarse(ter, seed=3), sun_vector(200, 20)
    LD = Learned(f"{OUT}/descriptor.pt")
    Mp = ortho(ter, s0, np.random.default_rng(31))
    fm = {"oriented gradients": f_orient(Mp), "learned descriptor": LD(Mp)}
    AZ = np.arange(0, 181, 5)
    fig = plt.figure(figsize=(8.0, 5.3), dpi=100)
    g = fig.add_gridspec(2, 4, height_ratios=(1.25, 1))
    ax = [fig.add_subplot(g[0, j]) for j in range(4)]
    B = fig.add_subplot(g[1, :])
    K = {
        "oriented gradients": C["blue"],
        "learned descriptor": C["purple"],
        "map relit from DEM": C["green"],
    }
    im = [a.imshow(np.zeros((208, 208)), cmap="gray", vmin=0, vmax=255) for a in ax]
    on = [a.plot([], [], "o", mfc="none", color=C["gold"], ms=4, mew=1.1)[0] for a in ax]
    no = [a.plot([], [], "x", color=C["red"], ms=3.5, mew=0.9)[0] for a in ax]
    ln = {
        k: B.plot([], [], color=c, ls=LS[i], marker=MK[i], ms=3.5, label=k)[0]
        for i, (k, c) in enumerate(K.items())
    }
    [noaxis(a) for a in ax]
    [
        a.set_title(t, color=c, fontsize=8.5)
        for a, t, c in zip(
            ax,
            (
                "Lander camera",
                "Map: oriented gradients",
                "Map: learned descriptor",
                "Map relit from DEM",
            ),
            ("k", *K.values()),
        )
    ]
    ar = ax[0].annotate(
        "", (0, 0), (0, 0), arrowprops=dict(arrowstyle="-|>", color=C["gold"], lw=2.5)
    )
    B.set(
        xlim=(-3, 183),
        ylim=(-3, 86),
        xlabel="change of the Sun's azimuth [deg]",
        title="Templates that agree on one position, of 81",
        xticks=np.arange(0, 181, 30),
    )
    B.legend(loc="center left", bbox_to_anchor=(0.0, 0.42), fontsize=8)
    H = {k: [] for k in K}

    def draw(n):
        rng = np.random.default_rng(31)
        ortho(ter, s0, rng)  # the same camera pose and navigation error at every step
        s1 = sun_vector(200 + AZ[n], 20)
        I, tm, c, _ = descent(ter, s1, rng)
        P = ortho(dem, s1, rng)
        x0, y0 = c.astype(int) - 8
        im[0].set_data(I)
        im[0].set_extent((-0.5, 191.5, 191.5, -0.5))
        for j, (k, W, f, h) in enumerate(
            (
                ("oriented gradients", Mp, fm["oriented gradients"], f_orient),
                ("learned descriptor", Mp, fm["learned descriptor"], LD),
                ("map relit from DEM", P, f_gray(P), f_gray),
            ),
            1,
        ):
            a, b, _ = dense(h(I), f, c)
            m = fit(a, b)
            q = np.zeros(len(a), bool) if m is None else m[1]
            H[k].append(q.sum())
            im[j].set_data(W[y0 : y0 + 208, x0 : x0 + 208])
            on[j].set_data(*(b[q] - [x0, y0]).T)
            no[j].set_data(*(b[~q] - [x0, y0]).T)
            ln[k].set_data(AZ[: n + 1], H[k])
        d = np.array([s1[0], -s1[1]]) / np.hypot(
            *s1[:2]
        )  # from the Sun towards the centre of the image
        ar.set_position(tuple(np.clip(95 + 92 * d, 3, 188)))
        ar.xy = tuple(95 + 45 * d)

    movie(
        f"{F}/sun.gif",
        fig,
        draw,
        len(AZ),
        fps=5,
        colors=128,
        dither="bayer:bayer_scale=4",
        hold=2.5,
    )
    print({k: [int(v[i]) for i in (0, 6, 12, 18, 24, 30, 36)] for k, v in H.items()})
