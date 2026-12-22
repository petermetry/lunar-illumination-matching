import json, os, time
from data import *
from matchers import *
from scipy.ndimage import zoom

here = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(here, "..", "results")
torch.set_num_threads(int(os.environ.get("THREADS", 2)))


def coarse(ter, k=4, noise=1.0, seed=0):
    """DEM of the kind available before landing: k times coarser than the map, with vertical noise [m]."""
    z = (
        ter.z.reshape(N // k, k, N // k, k).mean((1, 3))
        + noise
        * gaussian_filter(np.random.default_rng(seed).normal(size=(N // k, N // k)), 1)
        * 3.5
    )
    return Terrain(
        cv2.resize(z.astype(np.float32), (N, N), interpolation=cv2.INTER_CUBIC),
        GSD,
        np.full((N, N), 0.12),
    )


def error(m, tm):
    if m is None:
        return np.inf
    p = np.mgrid[24:168:24, 24:168:24].reshape(2, -1).T
    q = p[:, ::-1] @ m[0][:, :2].T + m[0][:, 2]
    return float(np.median(np.linalg.norm(q - tm[p[:, 0], p[:, 1]], axis=1)))


def case(ter, dem, F, s_map, s_now, seed, M=None):
    rng = np.random.default_rng(seed)
    M = ortho(ter, s_map, rng) if M is None else M
    I, tm, c, raw = descent(ter, s_now, rng)
    R = {}
    for k in ("SIFT", "ORB"):
        a, b, _ = keypoints(k, I, M, c)
        m = fit(a, b)
        R[k] = (error(m, tm), 0 if m is None else int(m[1].sum()))
    for k, f in F.items():
        a, b, _ = dense(f(I), f(M), c)
        m = fit(a, b)
        R[k] = (error(m, tm), 0 if m is None else int(m[1].sum()))
    P = ortho(dem, s_now, rng)
    a, b, _ = dense(f_gray(I), f_gray(P), c)
    m = fit(a, b)
    R["re-rendered DEM"] = (error(m, tm), 0 if m is None else int(m[1].sum()))
    return R, (I, M, tm, c, P)


if __name__ == "__main__":
    t = time.time()
    F = {
        "grey correlation": f_gray,
        "oriented gradients": f_orient,
        "learned descriptor": Learned(f"{OUT}/descriptor.pt"),
    }
    NS = 30
    res = {}
    sites = [(s, coarse(s, seed=i)) for i, s in enumerate(site(5000 + i) for i in range(NS))]
    tm_ = {k: [] for k in F}
    I0 = ortho(sites[0][0], sun_vector(0, 20))
    for k, f in F.items():
        q = time.perf_counter()
        fr = f(I0[:192, :192])
        fm = f(I0[: 192 + 2 * SR, : 192 + 2 * SR])
        q1 = time.perf_counter()
        dense(fr, np.pad(fm, ((0, 0), (0, 200), (0, 200))), (SR, SR))
        tm_[k] = [1e3 * (q1 - q), 1e3 * (time.perf_counter() - q1)]

    def sweep(tag, conds):
        # sites is looked up when called, so the terrain sweep can swap it
        for name, (e0, e1, daz) in conds:
            for i, (s, d) in enumerate(sites):
                a0 = 360 * ((i * 0.618) % 1)
                r, _ = case(
                    s,
                    d,
                    F,
                    sun_vector(a0, e0),
                    sun_vector(a0 + daz * (1 if i % 2 else -1), e1),
                    10 * i + 1,
                )
                for k, v in r.items():
                    res.setdefault(tag, {}).setdefault(k, {}).setdefault(name, []).append(v)
            print(
                tag,
                name,
                {
                    k: round(float(np.mean([v[0] < 2 for v in q[name]])), 2)
                    for k, q in res[tag].items()
                },
                round(time.time() - t),
                flush=True,
            )

    sweep("azimuth", [(str(a), (20, 20, a)) for a in (0, 15, 30, 60, 90, 120, 150, 180)])
    sweep("elevation", [(f"{b}", (35, b, 90)) for b in (3, 6, 12, 25, 45)])
    base = sites
    TERRAIN = {
        "as in training": {},
        "few craters": dict(density=0.10, relief=5),
        "rough": dict(relief=22, beta=3.3, density=0.7),
        "strong albedo": dict(albedo_var=0.4),
    }  # terrain unlike the training sites
    for name, kw in TERRAIN.items():
        sites = [
            (t_, coarse(t_, seed=i))
            for i, t_ in enumerate(
                make_terrain(
                    N,
                    GSD,
                    7000 + i,
                    **{
                        **dict(relief=9, beta=4.0, dmin=9, dmax=420, density=0.45, slope_b=1.9),
                        **kw,
                    },
                )
                for i in range(NS)
            )
        ]
        sweep("terrain", [(name, (20, 20, 90))])
    sites = base
    dq = {}
    for k in (2, 4, 8, 16):  # how good must the DEM be?
        e = []
        for i, (s, _) in enumerate(sites):
            a0 = 360 * ((i * 0.618) % 1)
            rng = np.random.default_rng(10 * i + 1)
            I, tm, c, _ = descent(s, sun_vector(a0 + 90, 20), rng)
            P = ortho(coarse(s, k, k / 4, i), sun_vector(a0 + 90, 20), rng)
            a, b, _ = dense(f_gray(I), f_gray(P), c)
            e.append(error(fit(a, b), tm))
        dq[str(k * GSD)] = float(np.mean(np.array(e) < 2))
    json.dump(
        dict(errors=res, dem_quality=dq, time_ms=tm_, n=NS, gsd=GSD),
        open(f"{OUT}/results.json", "w"),
    )
    print(dq, tm_, round(time.time() - t))
