"""RAW version at the 14 cities never seen: own forward pass and own memory (24 slots a day, weight 1/3, days <= D - l - 2) against the saved forecasts. Then the memory delay is moved: one day too fresh (a leak) and later arrival of the observations."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, memory_np as N, numpy as np, torch
from cities import gain, E, F, y, S, BR, ALL, H0
t = time.time(); c = np.load(C.path('s5', 'cid_cru_temp.npz')); names = list(c['nomes']); saved = np.load(C.path('s8', 'cid_cru_temp_base_s1.npz'))['m']; Tm = c['X'].shape[1] // 24; r0 = (c['y'][..., None] - c['an']) / c['esc']; ok = np.isfinite(r0); P = {d: np.full(saved.shape, np.nan) for d in (-1, 0, 1, 3, 7, 30)}; edge = [8784, 11664, 14592, 17544]
for a, b in zip(edge, edge[1:]):
    e = torch.load(C.path('s8', f'mc_cru_temp_base_s1_{a}.pt'), map_location='cpu', weights_only=False); w = {k: x.numpy().astype(np.float64) for k, x in e['est'].items()}; X = np.nan_to_num(np.clip((c['X'][..., [names.index(n) for n in e['N']]] - e['me']) / e['dp'], -5, 5)).astype(np.float64); ey = float(e['ey']); n = b // 24
    for l in range(3):
        f, ph, sg = N.trunk(w, X[:, :b, l].reshape(14, n, 24, -1)); Y = np.nan_to_num(r0[:, :b, l] / ey).reshape(14, n, 24); M = ok[:, :b, l].reshape(14, n, 24).astype(float)
        for d in P: P[d][:, a:b, l] = (c['an'][..., l] + c['esc'][..., l] * ey * np.pad(N.memory(f, ph, sg, Y, M, np.exp(w['ltx']), np.exp(w['lka']), l + 2 + d, step=1 / 3).reshape(14, -1), ((0, 0), (0, saved.shape[1] - b))))[:, a:b]
    print(a, b, f'{time.time() - t:.0f}s', flush=True)
k = np.isfinite(saved) & np.isfinite(P[0]); k[:, :H0] = False; print('largest difference between own and saved forecast, C:', np.abs(saved - P[0])[k].max(), 'rows', int(k.sum())); out = dict(max_difference=float(np.abs(saved - P[0])[k].max()))
for d in P: E[f'd{d}'] = y - P[d][:, H0:]
for d in P: 
    if d: r, h = gain('d0', f'd{d}'), gain('d0', f'd{d}', BR); out[f'delay {d:+d}'] = dict(all=[r['gain'], r['lo'], r['hi']], brazil=[h['gain'], h['lo'], h['hi']]); print(f"memory delay l+2{d:+d} days against l+2: all {S(r)}  Brazil {S(h)}" + ('   <- would be a leak' if d < 0 else ''))
C.record('cities_reproduce', out)
