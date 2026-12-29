"""Where the from-scratch model stands at the 14 cities, days 1-3, Feb 2025 to Jan 2026 (exploration tier). Same hours for every row."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); import arnes as A, numpy as np
from math import erf, sqrt
z = np.load('s5/cid_cru_temp.npz'); y = z['y'][..., None]; h = np.arange(y.shape[1]); w = (h >= A.hora(2025, 2, 1))[None, :, None]; T = np.load(f'{A.R}/explora_ms/T.npy')[:, :, :3, :7]; n = np.load('s8/cid_cru_temp_lead_visto_s1.npz'); v3 = np.load('base/v3_visto.npy')
R = {'plain mean of 7 models': z['an'], 'ECMWF alone': T[..., 0], 'production v3': v3, 'from scratch (1 seed)': n['m'], 'average of both': (n['m'] + v3) / 2}; ok = w & np.isfinite(y); 
for r in R.values(): ok = ok & np.isfinite(r)
print('hours per lead', ok.sum((0, 1)))
for name, c in (('14 cities', slice(None)), ('Brazil', slice(0, 4))):
    for k, r in R.items():
        e = np.where(ok, r - y, np.nan)[c]; a = np.abs(e); f = lambda q: np.round(np.nanmean(q, (0, 1)), 3).tolist(); g = lambda t: [round(100 * float(np.nanmean(np.where(np.isfinite(a[..., l]), a[..., l] <= t, np.nan))), 1) for l in range(3)]
        print(f'{name:9} {k:24} MAE {f(a)} bias {f(e)} RMSE {np.sqrt(np.nanmean(e**2, (0, 1))).round(2).tolist()} within 1C {g(1)} within 2C {g(2)}')
    d = n['dp']; q = np.where(ok, np.abs(n['m'] - y) / d, np.nan)[c]
    for p, k in ((50, .6745), (80, 1.2816), (90, 1.6449), (95, 1.96)): print(f"{name:9} interval {p} %: real coverage {[round(100 * float(np.nanmean(np.where(np.isfinite(q[..., l]), q[..., l] <= k, np.nan))), 1) for l in range(3)]} half-width {np.nanmean(np.where(ok, d * k, np.nan)[c], (0, 1)).round(2).tolist()} C")
for a, b in (('production v3', 'from scratch (1 seed)'), ('production v3', 'average of both'), ('plain mean of 7 models', 'from scratch (1 seed)'), ('ECMWF alone', 'from scratch (1 seed)')):
    p, q = (np.where(ok, np.abs(y - R[k]), np.nan) for k in (a, b)); g, b_ = A.ganho_t(p, q), A.ganho_t(p, q, cid=range(4)); print(f"{a} -> {b}: all {g['ganho']:+.2f}% {g['ic']} | Brazil {b_['ganho']:+.2f}% {b_['ic']} | per city {np.round(g['por'], 1).tolist()}")
