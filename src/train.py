import os, sys, time, json
from data import *
from matchers import *

torch.set_num_threads(int(os.environ.get("THREADS", 2)))
here = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(here, "..", "results")


def images(nsite=36, nsun=7, seed=0):
    rng = np.random.default_rng(seed)
    X = np.zeros((nsite, nsun, N, N), np.uint8)
    for i in range(nsite):
        t = site(1000 + i)
        for j in range(nsun):
            X[i, j] = ortho(t, sun_vector(rng.uniform(0, 360), rng.uniform(4, 45)), rng)
    return X


if __name__ == "__main__":
    t = time.time()
    X = images()
    print("images", X.shape, round(time.time() - t), flush=True)
    torch.manual_seed(0)
    rng = np.random.default_rng(1)
    net = Net()
    IT, B, S, K = 1500, 6, 128, 160
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, IT)
    hist = []
    for it in range(IT):
        A, C = np.zeros((B, S, S), np.float32), np.zeros((B, S, S), np.float32)
        pa, pc = np.zeros((B, K, 2)), np.zeros((B, K, 2))
        for b in range(B):  # small rotation, scale and shift between the two crops
            i, (j, k) = rng.integers(len(X)), rng.choice(X.shape[1], 2, False)
            c = rng.uniform(110, N - 110, 2)
            th, s = np.radians(rng.uniform(-5, 5)), rng.uniform(0.93, 1.07)
            M = np.array([[s * np.cos(th), -s * np.sin(th)], [s * np.sin(th), s * np.cos(th)]])
            A[b] = cv2.warpAffine(
                X[i, j],
                np.c_[M, c - M @ [S / 2, S / 2]],
                (S, S),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            )
            sh = rng.uniform(-6, 6, 2)
            C[b] = cv2.warpAffine(
                X[i, k],
                np.c_[np.eye(2), c - S / 2 + sh],
                (S, S),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            )
            q = rng.uniform(10, S - 10, (K, 2))
            w = (q - S / 2) @ M.T + S / 2 - sh
            pa[b], pc[b] = q, w
            if rng.random() < 0.5:
                A[b] = A[b] * rng.uniform(0.5, 1) + rng.uniform(0, 30)
        fa, fc = net(norm_t(A)), net(norm_t(C))
        g = lambda f, p: nn.functional.normalize(
            nn.functional.grid_sample(
                f,
                torch.tensor(2 * (p[:, None] + 0.5) / S - 1, dtype=torch.float32),
                align_corners=False,
            )[:, :, 0],
            dim=1,
        )
        da, dc = g(fa, pa), g(fc, pc)
        L = torch.einsum("bdi,bdj->bij", da, dc) / 0.07
        ok = torch.tensor(((pc > 4) & (pc < S - 4)).all(-1))
        far = (
            torch.tensor(np.linalg.norm(pc[:, :, None] - pc[:, None], axis=-1) > 5)
            | torch.eye(K, dtype=bool)[None]
        )
        L = L.masked_fill(~far, -1e4)
        y = torch.arange(K).expand(B, K)
        l = 0.5 * (
            nn.functional.cross_entropy(L.transpose(1, 2), y, reduction="none")[ok].mean()
            + nn.functional.cross_entropy(L, y, reduction="none")[ok].mean()
        )
        opt.zero_grad()
        l.backward()
        opt.step()
        sch.step()
        hist.append(l.item())
        if it % 100 == 99:
            print(it + 1, round(np.mean(hist[-100:]), 3), round(time.time() - t), flush=True)
    torch.save(net.state_dict(), f"{OUT}/descriptor.pt")
    json.dump(hist, open(f"{OUT}/train_loss.json", "w"))
