"""Paired comparison at the 14 cities, days 1-3, Feb 2025 to Jan 2026. usage: compare_cities.py A B [A B ...]
A, B = v3 | trees | filter | <file label>:<seeds> (s8/cid_<label>_s<seed>.npz), joined by + for an equal-weight blend. Every line goes to the ledger."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); import arnes as A, numpy as np
z = np.load('s5/cid_temp.npz'); y = z['y'][..., None]; hour = np.arange(y.shape[1]); year2 = (hour >= A.hora(2025, 2, 1))[None, :, None]
def one(r):
    if r == 'v3': return np.load('base/v3_visto.npy')
    if r == 'trees': return np.load('s4/UP_enc.npy')
    if r == 'filter': return z['an']
    label, seeds = r.split(':'); return np.mean([np.load(f's8/cid_{label}_s{s}.npz')['m'] for s in seeds.split(',')], 0)
read = lambda r: np.mean([one(q) for q in r.split('+')], 0)
for a, b in zip(sys.argv[1::2], sys.argv[2::2]):
    p, q = (np.where(year2, np.abs(y - read(r)), np.nan) for r in (a, b)); ok = np.isfinite(p) & np.isfinite(q); p, q = np.where(ok, p, np.nan), np.where(ok, q, np.nan); g, h = A.ganho_t(p, q), A.ganho_t(p, q, cid=range(4)); day = lambda l, c=slice(None): np.nanmean(l[c], (0, 1)).round(4)
    print(f"{a} -> {b}: {day(p)} -> {day(q)} | all {g['ganho']:+.2f}% [{g['ic'][0]:+.2f}; {g['ic'][1]:+.2f}] p={g['p']:.2g} | Brazil {h['ganho']:+.2f}% [{h['ic'][0]:+.2f}; {h['ic'][1]:+.2f}] {day(q, slice(0, 4))}"); A.registra(f's11_cities_{a}_to_{b}', metric='MAE', all=str(g), brazil=str(h))
