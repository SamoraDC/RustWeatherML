"""Shared pieces of the audit lens "a simpler explanation". CPU only, exploration tier only (table ../dados/linhas_pool/explora_pool_temp_p3).

Layout everywhere: [station, day, slot] with 8 three-hour slots per day, 731 days (2024-02-01 .. 2026-01-31), 541 stations.
Memory rule copied from the model under attack: on day D the memory holds days <= D-2.
Score copied from s8/compara_ma.py: MAE on the year-2 rows (day >= 366), paired gain with arnes.ganho_pool (cells x weeks)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..', '..')
for p in (os.path.join(ROOT, 's8'), ROOT): sys.path.insert(0, p)
import numpy as np, numba as nb
import arnes as A
A0 = A.hora(2025, 2, 1); DAY2 = A0 // 24; LIM = (A0 - A.EMBARGO) // 24  # first day of year 2; first day NOT used in training
CACHE = os.path.join(HERE, 'cache')


def dense():
    """Z[541,731,8,54] standardised inputs (memory-mapped), Y (units of ey), M, dict(U, cell, ey, names)"""
    m = np.load(f'{CACHE}/meta.npz', allow_pickle=False)
    return np.load(f'{CACHE}/Z.npy', mmap_mode='r'), np.load(f'{CACHE}/Y.npy'), np.load(f'{CACHE}/M.npy'), dict(U=m['U'], cell=m['cell'], ey=float(m['ey']), names=[str(n) for n in m['names']])


def folds():
    m = np.load(f'{CACHE}/meta.npz'); return [(m[f'tr{k}'], m[f'te{k}']) for k in range(5)]


def paired(ea, eb, ok, cell):
    """ea, eb = absolute errors [station, day of year 2, slot]; same sums as s8/compara_ma.py"""
    ok = ok & np.isfinite(ea) & np.isfinite(eb); W = ok.shape[1] // 7
    f = lambda e: np.where(ok, e, 0.)[:, :W * 7].reshape(len(e), W, -1).sum(2)
    k = f(np.ones_like(ea)).sum(1) > 0
    return A.ganho_pool(f(ea)[k], f(eb)[k], np.asarray(cell)[k])


@nb.njit(parallel=True, fastmath=True, cache=True)
def _ridge(F, R, W, lam, g, delay, first_pred, var):
    """F[s,d,h,p] features, R target, W weight (0 = missing), lam[q,p] prior precision of each coefficient for q settings, g = weight kept per day.
    Returns the forecast [q,s,d,h] made with days <= D-delay only and, if var, the leverage x'(S+lam)^-1 x of the first setting."""
    S, D, H, p = F.shape; nq = lam.shape[0]
    P = np.zeros((nq, S, D, H), np.float32); V = np.zeros((S if var else 1, D if var else 1, H), np.float32)
    for s in nb.prange(S):
        G = np.zeros((p, p)); b = np.zeros(p); L = np.zeros((p, p)); c = np.zeros(p); x = np.zeros(p)
        for d in range(D):
            for i in range(p):
                b[i] *= g
                for j in range(i + 1): G[i, j] *= g
            e = d - delay
            if e >= 0:
                for h in range(H):
                    w = W[s, e, h]
                    if w <= 0: continue
                    r = w * R[s, e, h]
                    for i in range(p): x[i] = F[s, e, h, i]
                    for i in range(p):
                        b[i] += r * x[i]; wi = w * x[i]
                        for j in range(i + 1): G[i, j] += wi * x[j]
            if d < first_pred: continue
            for q in range(nq):
                # Cholesky of G + diag(lam), forward and backward substitution
                for i in range(p):
                    for j in range(i + 1):
                        t = G[i, j]
                        if i == j: t += lam[q, i]
                        for k in range(j): t -= L[i, k] * L[j, k]
                        L[i, j] = np.sqrt(t) if i == j else t / L[j, j]
                for i in range(p):
                    t = b[i]
                    for k in range(i): t -= L[i, k] * c[k]
                    c[i] = t / L[i, i]
                for i in range(p - 1, -1, -1):
                    t = c[i]
                    for k in range(i + 1, p): t -= L[k, i] * c[k]
                    c[i] = t / L[i, i]
                for h in range(H):
                    t = 0.
                    for i in range(p): t += F[s, d, h, i] * c[i]
                    P[q, s, d, h] = t
                if var and q == 0:
                    for h in range(H):
                        t = 0.
                        for i in range(p):
                            u = F[s, d, h, i] * 1.
                            for k in range(i): u -= L[i, k] * x[k]
                            x[i] = u / L[i, i]; t += x[i] * x[i]
                        V[s, d, h] = t
    return P, V


def ridge(F, R, W, lam, half, delay=2, first_pred=0, var=False, chunk=64):
    """online ridge per station; F may be a function (station indices) -> features, evaluated in chunks. lam [q,p] or [p]"""
    lam = np.atleast_2d(np.asarray(lam, np.float64)); g = .5 ** (1 / half); n = len(R); out = []; lev = []
    for i in range(0, n, chunk):
        j = np.arange(i, min(n, i + chunk)); f = F(j) if callable(F) else np.asarray(F[j])
        p, v = _ridge(np.ascontiguousarray(f, np.float32), np.nan_to_num(R[j]).astype(np.float32), W[j].astype(np.float32), lam, g, delay, first_pred, var); out.append(p); lev.append(v)
    p = np.concatenate(out, 1); p = p[0] if len(lam) == 1 else p
    return (p, np.concatenate(lev)) if var else p
