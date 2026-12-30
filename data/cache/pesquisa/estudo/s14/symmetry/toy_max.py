"""Paper test with made-up days only (no project data). Hourly truth = curve + sigma_day * AR(1) error. How far is the maximum of the mean curve below the expected maximum, how much does the gap change
from day to day, and does Clark's closed recursion reproduce it?"""
import numpy as np
from scipy.stats import norm
g = np.random.default_rng(1); N = 40000; h = np.arange(24)
def clark(mu, s, rho, slow=0.):
    """normal approximation of max over hours; correlation between hours i,j = slow + (1 - slow) rho^|i-j|; returns mean and sd"""
    n = mu.shape[1]; lag = np.abs(np.arange(n)[:, None] - np.arange(n)); R = slow + (1 - slow) * rho**lag; m, v = mu[:, 0].copy(), s**2 * np.ones(len(mu)); c = np.repeat(R[0][None], len(mu), 0)  # c = correlation of the running maximum with each hour
    for j in range(1, n):
        a, sd = mu[:, j], np.sqrt(v); th = np.sqrt(np.maximum(v + s**2 - 2 * c[:, j] * sd * s, 1e-9)); al = (m - a) / th; P, p = norm.cdf(al), norm.pdf(al); e1 = m * P + a * (1 - P) + th * p; e2 = (m**2 + v) * P + (a**2 + s**2) * (1 - P) + (m + a) * th * p; nv = np.maximum(e2 - e1**2, 1e-9)
        c = np.clip((sd[:, None] * c * P[:, None] + s[:, None] * R[j][None] * (1 - P)[:, None]) / np.sqrt(nv)[:, None], -1, 1); m, v = e1, nv
    return m, np.sqrt(v)
for name, rho, slow in (('errors forgotten fast (0.75 per hour, as the pool shows at 0-6 h)', .75, 0.), ('half of the error lasts all day', .75, .5), ('70 % of the error lasts all day', .75, .7)):
    amp = np.clip(g.normal(9, 3.5, N), 1.5, 18); s = np.exp(g.normal(np.log(1.0), .3, N)); peak = g.normal(15, 1, N); mu = amp[:, None] * (.5 * np.cos(2 * np.pi * (h - peak[:, None]) / 24) + .12 * np.cos(4 * np.pi * (h - peak[:, None]) / 24)); lag = np.abs(h[:, None] - h); L = np.linalg.cholesky(slow + (1 - slow) * rho**lag + 1e-9 * np.eye(24)); T = mu + s[:, None] * (g.normal(size=(N, 24)) @ L.T)
    for side in ('maximum', 'minimum'):
        q = 1 if side == 'maximum' else -1; M = (q * T).max(1); b = (q * mu).max(1); m, sd = clark(q * mu, s, rho, slow); gap = m - b; mae = lambda p: np.abs(M - p).mean(); const = b + np.median(M - b); X = np.c_[np.ones(N), s, s**2, 1 / amp, s / amp, s**2 / amp]; reg = b + X @ np.linalg.lstsq(X, M - b, rcond=None)[0]; hit = np.abs(M - m) < 1.2816 * sd
        print(f'{name:70} {side}: gap mean {(M - b).mean():.2f} C, closed form {gap.mean():.2f}, its change between days {gap.std():.2f} | MAE raw {mae(b):.3f} constant shift {mae(const):.3f} closed form {mae(m):.3f} (over raw {100 * (1 - mae(m) / mae(b)):+.1f} %, over constant {100 * (1 - mae(m) / mae(const)):+.2f} %), regression on spread and amplitude {mae(reg):.3f}; the 80 % band holds {100 * hit.mean():.0f} %')
