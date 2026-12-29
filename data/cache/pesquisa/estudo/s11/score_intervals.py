"""80 % intervals at the 14 cities, days 1-3, Feb 2025 to Jan 2026. usage: score_intervals.py label seeds
Today's bands: one fixed pair (10 % and 90 % points of past errors) per city, day and 3-hour block of solar time, refitted every two months on earlier errors only, as the production system does.
New: the network's own spread for each hour, around the average of both forecasts. Interval score = width + 10 x the distance by which the truth falls outside (lower is better)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); import arnes as A, numpy as np
label, seeds = sys.argv[1], sys.argv[2].split(','); z = np.load('s5/cid_cru_temp.npz'); y = z['y'][..., None]; T = y.shape[1]; hour = np.arange(T); v3 = np.load('base/v3_visto.npy'); N = [np.load(f's8/cid_{label}_s{s}.npz') for s in seeds]; new = np.mean([q['m'] for q in N], 0); sd = np.sqrt(np.mean([q['dp']**2 for q in N], 0)); blend = (v3 + new) / 2; block = (A.sol(T, A.LAT, A.LON)[0] // 3).astype(int) % 8
def bands(m):
    lo, hi = np.full(m.shape, np.nan), np.full(m.shape, np.nan); e = y - m
    for a, b in A.blocos(meses=2):
        past = hour < a - A.EMBARGO
        for c in range(14):
            for l in range(3):
                for k in range(8): r = e[c, past & (block[c] == k), l]; r = r[np.isfinite(r)]; t = np.flatnonzero((hour >= a) & (hour < b) & (block[c] == k)); lo[c, t, l], hi[c, t, l] = m[c, t, l] + np.percentile(r, 10), m[c, t, l] + np.percentile(r, 90)
    return lo, hi
R = {'v3 with fixed bands': bands(v3), 'average with fixed bands': bands(np.where(np.isfinite(new), blend, v3)), 'average with the new spread': (blend - 1.2816 * sd, blend + 1.2816 * sd)}; ok = np.isfinite(y) & np.isfinite(sd) & np.isfinite(v3)
for lo, hi in R.values(): ok = ok & np.isfinite(lo)
S = {k: np.where(ok, A.intervalo(y, lo, hi), np.nan) for k, (lo, hi) in R.items()}
for where, c in (('14 cities', slice(None)), ('Brazil', slice(0, 4))):
    for k, (lo, hi) in R.items(): inside = np.where(ok, (y >= lo) & (y <= hi), np.nan); print(f"{where:9} {k:28} score {np.nanmean(S[k][c], (0, 1)).round(3)} coverage {(100 * np.nanmean(inside[c], (0, 1))).round(1)} width {np.nanmean(np.where(ok, hi - lo, np.nan)[c], (0, 1)).round(2)}")
names = list(R)
for a, b in ((0, 1), (1, 2), (0, 2)): g, h = A.ganho_t(S[names[a]], S[names[b]]), A.ganho_t(S[names[a]], S[names[b]], cid=range(4)); print(f"{names[a]} -> {names[b]}: {g['ganho']:+.2f}% {g['ic']} | Brazil {h['ganho']:+.2f}% {h['ic']}"); A.registra(f's11_interval_score_{label}_{names[a]}_to_{names[b]}', all=str(g), brazil=str(h))
