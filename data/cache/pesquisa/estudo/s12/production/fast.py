"""Independent row-by-row implementation of the 50 raw inputs (temperature), written from the description and checked against s8/crua.py (p12_check_fast.py).
It can also mix two sources as the live job does: `cur` = the run in force at issue time (hours after the issue), `past` = the archived fixed-lead forecasts (hours up to the issue)."""
import numpy as np
import numba as nb

HL = np.array([3., 12., 40., 20.])


@nb.njit(cache=True)
def _dew_gap(t, rh):
    r = min(max(rh, 1.), 100.); g = np.log(r / 100) + 17.625 * t / (243.04 + t); return t - 243.04 * g / (17.625 - g)


@nb.njit(cache=True)
def _gap(t, rh):
    out = np.empty(len(t))
    for i in range(len(t)): out[i] = _dew_gap(t[i], rh[i])
    return out


@nb.njit(cache=True)
def _mean(T):
    n, q = T.shape; m = np.empty(n)
    for i in range(n):
        s = 0.; c = 0
        for j in range(q):
            if np.isfinite(T[i, j]): s += T[i, j]; c += 1
        m[i] = s / c if c else np.nan
    return m


@nb.njit(cache=True)
def _chains(e, hl):
    """same-hour and all-hours exponential sums"""
    n = len(e); lam = .5 ** (1 / hl); lh = lam ** (1 / 24); C = np.zeros(n); N = np.zeros(n); Ca = np.zeros(n); Na = np.zeros(n); a = b = 0.
    for h in range(n):
        c = lam * C[h - 24] if h >= 24 else 0.; k = lam * N[h - 24] if h >= 24 else 0.; a *= lh; b *= lh
        if np.isfinite(e[h]): c += e[h]; k += 1; a += e[h]; b += 1
        C[h] = c; N[h] = k; Ca[h] = a; Na[h] = b
    return C, N, Ca, Na


@nb.njit(cache=True)
def _recall(S, h, k, hl):
    """(shrunk same-hour mean, all-hours mean) from what was known k hours before h"""
    C, N, Ca, Na = S; lam = .5 ** (1 / hl); z = lambda x, i: x[i] if i >= 0 else 0.
    c = z(C, h - k) + .5 * z(C, h - k - 1) + .5 * lam * z(C, h - k - 23); n = z(N, h - k) + .5 * z(N, h - k - 1) + .5 * lam * z(N, h - k - 23); ba = z(Ca, h - k) / (z(Na, h - k) + 48.); return (c + 3. * ba) / (n + 3.), ba


@nb.njit(cache=True)
def _back(cur, past, h, lag, L):
    return np.nan if h < lag else (past[h - lag] if lag >= L else cur[h - lag])


@nb.njit(cache=True)
def _station(T, Tp, F, Fp, y, solar, season, rows, L):
    """T[n,7] and F[n,8] = gap, cloud, rad, pres, u, v, gust, (cape), + gfs cloud in F[:,8]; *p = archived version"""
    n = len(y); m = _mean(T); mp = _mean(Tp); res = y - mp; S3 = _chains(res, 3.); S12 = _chains(res, 12.); S40 = _chains(res, 40.); S20 = _chains(np.abs(res), 20.); X = np.full((len(rows), 50), np.nan); w = 2 * np.pi
    ws = np.sqrt(F[:, 4] ** 2 + F[:, 5] ** 2); wsp = np.sqrt(Fp[:, 4] ** 2 + Fp[:, 5] ** 2)
    for i in range(len(rows)):
        h = rows[i]; lo = np.inf; hi = -np.inf; v = 0.; c = 0
        for q in range(7):
            t = T[h, q]
            if np.isfinite(t): X[i, q] = t - m[h]; lo = min(lo, t); hi = max(hi, t); v += (t - m[h]) ** 2; c += 1
        if c: X[i, 7] = np.sqrt(v / c); X[i, 8] = hi - lo
        X[i, 9], X[i, 10] = _recall(S3, h, L, 3.); X[i, 11], X[i, 12] = _recall(S12, h, L, 12.); X[i, 13], X[i, 14] = _recall(S40, h, L, 40.); X[i, 15] = _recall(S20, h, L, 20.)[0]
        s = 0.; c = 0
        for j in range(24):
            if h - L - j >= 0 and np.isfinite(res[h - L - j]): s += res[h - L - j]; c += 1
        if c >= 8: X[i, 16] = s / c
        so, es = solar[h], season[h]; X[i, 17] = np.sin(so * w / 24); X[i, 18] = np.cos(so * w / 24); X[i, 19] = np.sin(so * w / 12); X[i, 20] = np.cos(so * w / 12); X[i, 21] = np.sin(es * w); X[i, 22] = np.cos(es * w); X[i, 23] = so
        X[i, 24] = m[h]; X[i, 25] = m[h] - _back(m, mp, h, 24, L); X[i, 26] = m[h] - _back(m, mp, h, 3, L); X[i, 27] = m[h]; X[i, 28] = X[i, 25]
        X[i, 29] = F[h, 0]; X[i, 30] = F[h, 1]; X[i, 31] = F[h, 2]; X[i, 32] = F[h, 3]; X[i, 33] = ws[h]; X[i, 34] = F[h, 4]; X[i, 35] = F[h, 5]; X[i, 36] = F[h, 6]
        for k in range(9):  # today minus the last 14 days: gap cloud rad pres ws u v gust base
            s = 0.; c = 0
            for j in range(1, 15):
                lag = 24 * j
                if h < lag: break
                a = lag >= L; r = h - lag
                if k < 4: x = Fp[r, k] if a else F[r, k]
                elif k == 4: x = wsp[r] if a else ws[r]
                elif k < 8: x = Fp[r, k - 1] if a else F[r, k - 1]
                else: x = mp[r] if a else m[r]
                if np.isfinite(x): s += x; c += 1
            if c >= 3: X[i, 37 + k] = (ws[h] if k == 4 else m[h] if k == 8 else F[h, k] if k < 4 else F[h, k - 1]) - s / c
        X[i, 46] = F[h, 3] - (np.nan if h < 24 else (Fp[h - 24, 3] if 24 >= L else F[h - 24, 3])); s = 0.; c = 0
        for j in range(6):
            if h - j >= 0:
                x = _back(F[:, 2], Fp[:, 2], h, j, L)
                if np.isfinite(x): s += x; c += 1
        if c: X[i, 47] = s / c
        X[i, 48] = F[h, 7]; X[i, 49] = F[h, 8]
    return X, m


def fields(Z):
    """[station, hour, 9] float64: gap cloud rad pres u v gust cape gfs-cloud (ICON except the last two)"""
    S, n = Z['C'].shape; f = np.empty((S, n, 9))
    for i in range(S): f[i, :, 0] = _gap(np.asarray(Z['T'][i, :, 2], np.float64), np.asarray(Z['RH'][i, :, 2], np.float64))
    if 'GAP' in Z: f[..., 0] = np.where(np.isfinite(Z['GAP']), Z['GAP'], f[..., 0])
    for k, x in enumerate((Z['C'], Z['SR'], Z['PR'][..., 2], Z['U'][..., 2], Z['V'][..., 2], Z['G'][..., 2], Z['CAPE'], Z['CG'])): f[..., k + 1] = x
    return f


def features(Z, y, lat, lon, rows, L=24, past=None, sol=None):
    """rows [station, r] hours wanted. Returns X [station, r, 50] float32 and the base [station, r]. past: Z-like archive for hours up to the issue (default: the same)."""
    import arnes as A
    S, n = y.shape; so, es = (sol or A.sol)(n, lat, lon); F = fields(Z); Fp = F if past is None else fields(past); Tp = Z['T'] if past is None else past['T']; X = np.empty((S, rows.shape[1], 50), np.float32); b = np.empty(rows.shape, np.float32)
    for i in range(S): x, m = _station(np.asarray(Z['T'][i], np.float64), np.asarray(Tp[i], np.float64), F[i], Fp[i], np.asarray(y[i], np.float64), np.asarray(so[i], np.float64), np.asarray(es[i], np.float64), rows[i], L); X[i] = x; b[i] = m[rows[i]]
    return X, b
