"""Same paper test with sharper nights and errors that last longer, to see which mixture gives the biases the real trees remove (about 0.35 C for the maximum, 0.18 C for the minimum). Made-up days only."""
import numpy as np, re
src = open('toy_max.py').read(); exec(src.split("for name, rho, slow in")[0])
def curve(amp, rise, peak, tau=6.):
    """sine from sunrise to peak and on to sunset, then slow cooling to the next sunrise (Parton and Logan 1981 shape)"""
    t = (h - rise[:, None]) % 24; day = 12.; w = peak - rise; sun = np.sin(np.pi * np.minimum(t, day) / (2 * w[:, None])); end = np.sin(np.pi * day / (2 * w)); n = np.maximum(t - day, 0); return amp[:, None] * np.where(t <= day, sun, end[:, None] * np.exp(-n / tau))
for rho, slow in ((.75, 0.), (.75, .3), (.75, .5), (.75, .7), (.9, .3), (.9, .5)):
    amp = np.clip(g.normal(9, 3.5, N), 1.5, 18); s = np.exp(g.normal(np.log(1.05), .3, N)); rise = g.normal(6, .4, N); peak = g.normal(14.5, .8, N); mu = curve(amp, rise, peak); lag = np.abs(h[:, None] - h); L = np.linalg.cholesky(slow + (1 - slow) * rho**lag + 1e-9 * np.eye(24)); T = mu + s[:, None] * (g.normal(size=(N, 24)) @ L.T); out = []
    for q in (1, -1): M = (q * T).max(1); b = (q * mu).max(1); m, sd = clark(q * mu, s, rho, slow); mae = lambda p: np.abs(M - p).mean(); const = b + np.median(M - b); out.append(f"{'max' if q == 1 else 'min'}: gap {(M - b).mean():.2f} (closed form {(m - b).mean():.2f}, changes by {(m - b).std():.2f}), over raw {100 * (1 - mae(m) / mae(b)):+.1f} %, over constant shift {100 * (1 - mae(m) / mae(const)):+.2f} %, band {100 * (np.abs(M - m) < 1.2816 * sd).mean():.0f} %")
    print(f'memory {rho} per hour, share lasting all day {slow}: ' + ' | '.join(out))
