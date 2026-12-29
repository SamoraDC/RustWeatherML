"""Same per-station online ridge as ridge.py, faster: one station at a time, BLAS for the sums and LAPACK for the solves, single precision sums with double precision solves; coefficients may be refreshed every n days while tuning."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np
from concurrent.futures import ThreadPoolExecutor
def _station(F, r, w, lams, halves, delay, days, lev):
    """F[D,H,p], r[D,H], w[D,H]; lams[q,p]. forecasts for `days` only: [len(halves), q, len(days), H]"""
    D, H, p = F.shape; Fw = F * w[..., None]; G = np.matmul(Fw.transpose(0, 2, 1), F); c = np.matmul(Fw.transpose(0, 2, 1), r[..., None])[..., 0]; P = np.zeros((len(halves), len(lams), len(days), H), np.float32); V = np.zeros((len(days), H), np.float32); I = np.arange(p); Fd = F[days].astype(np.float64)
    for a, half in enumerate(halves):
        g = np.float32(.5 ** (1 / half)); S = np.zeros((p, p), np.float32); b = np.zeros(p, np.float32); SS = np.zeros((len(days), p, p)); BB = np.zeros((len(days), p)); where = {d: i for i, d in enumerate(days)}
        for d in range(days[-1] + 1):
            S *= g; b *= g; e = d - delay
            if e >= 0: S += G[e]; b += c[e]
            i = where.get(d)
            if i is not None: SS[i] = S; BB[i] = b
        for q, lam in enumerate(lams):
            K = SS.copy(); K[:, I, I] += lam
            if lev and a == 0 and q == 0: X = np.linalg.solve(K, np.concatenate([BB[..., None], Fd.transpose(0, 2, 1)], -1)); P[a, q] = np.einsum('dhp,dp->dh', Fd, X[..., 0]); V[:] = np.einsum('dhp,dph->dh', Fd, X[..., 1:])
            else: P[a, q] = np.einsum('dhp,dp->dh', Fd, np.linalg.solve(K, BB[..., None])[..., 0])
    return P, V
def run(feat, st, R, W, lams, halves, delay=2, days=None, lev=False, threads=2):
    """feat(station) -> [D, H, p]; R, W [station, D, H]; returns [half, q, len(st), len(days), H] (and the leverage of the first setting)"""
    lams = np.atleast_2d(np.asarray(lams, np.float64)); halves = np.atleast_1d(halves); days = np.arange(R.shape[1]) if days is None else np.asarray(days); D = days[-1] + 1
    f = lambda s: _station(np.asarray(feat(s)[:D], np.float32), np.nan_to_num(R[s, :D]).astype(np.float32), W[s, :D].astype(np.float32), lams, halves, delay, days, lev)
    with ThreadPoolExecutor(threads) as ex: L = list(ex.map(f, st))
    P = np.stack([l[0] for l in L], 2); return (P, np.stack([l[1] for l in L])) if lev else P
if __name__ == '__main__':
    import time, ridge as Rg
    rng = np.random.default_rng(0); S, D, H, p = 4, 400, 8, 51; F = rng.normal(size=(S, D, H, p)).astype(np.float32); R = rng.normal(size=(S, D, H)).astype(np.float32); W = ((rng.random((S, D, H)) < .8) * rng.random((S, D, H))).astype(np.float32); lam = np.stack([np.full(p, 2.), rng.random(p) + .1])
    a, v = Rg.online(F, R, W, lam, 60., lev=True); t = time.time(); c = time.process_time(); b, u = run(lambda s: F[s], range(S), R, W, lam, [60.], lev=True); print('against the checked kernel: forecast', np.abs(a - b[0]).max(), 'leverage', np.abs(v - u).max(), f'| {1e3 * (time.process_time() - c) / S / D / 2:.3f} ms of CPU per station-day-setting')
    t = time.process_time(); Rg.online(F, R, W, lam, 60.); print(f'old kernel {1e3 * (time.process_time() - t) / S / D / 2:.3f} ms')
