"""How often is each weather model really missing in the exploration archive? City table (days 1-3) and pool (0-6 h). Only exploration-tier files."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..', '..'); sys.path.insert(0, ROOT)
import numpy as np, arnes as A, datetime as dt
T = np.load(f'{A.R}/explora_ms/T.npy', mmap_mode='r'); obs = np.load(f'{A.R}/explora_ms/obs.npy', mmap_mode='r')[..., 0]
months = [(2024 + (1 + k) // 12, (1 + k) % 12 + 1) for k in range(24)]; edge = [A.hora(y, m, 1) for y, m in months] + [T.shape[1]]
print('cities, % of hours missing by month, lead 1 | 2 | 3')
for m, name in enumerate(A.M7):
    print(f'{name:24}', ' | '.join(' '.join(f'{100 * np.isnan(T[:, a:b, l, m]).mean():3.0f}' for a, b in zip(edge, edge[1:])) for l in (0, 2)))
print('longest gap (h) after the series starts, per model, lead 1, over cities; number of gaps >= 6 h, >= 24 h, >= 72 h')
def gaps(x):
    bad = np.isnan(x); ok = np.flatnonzero(~bad)
    if len(ok) == 0: return []
    bad = bad[ok[0]:]; d = np.diff(np.concatenate([[0], bad.astype(int), [0]])); return list(np.flatnonzero(d == -1) - np.flatnonzero(d == 1))
for m, name in enumerate(A.M7):
    for l in range(3):
        g = [q for c in range(14) for q in gaps(np.asarray(T[c, :, l, m]))]; g0 = gaps(np.asarray(T[0, :, l, m])); first = [int(np.flatnonzero(np.isfinite(T[c, :, l, m]))[0]) for c in range(14)]
        print(f'  {name:24} lead {l + 1}: first hour {min(first)}..{max(first)}, longest {max(g) if g else 0}, >=6 h {sum(q >= 6 for q in g)}, >=24 h {sum(q >= 24 for q in g)}, >=72 h {sum(q >= 72 for q in g)}; Sao Paulo gaps {sorted(g0)[-5:]}')
for k in ('I_dew', 'I_cloud', 'I_ws', 'I_wd', 'I_gust', 'I_pres', 'I_rad', 'G_cape', 'G_cloud'):
    x = np.load(f'{A.R}/explora_ms/{k}.npy', mmap_mode='r'); print(f'{k:8} missing % lead 1-3', [round(100 * float(np.isnan(x[:, :, l]).mean()), 2) for l in range(3)], 'by month lead 1', ' '.join(f'{100 * np.isnan(x[:, a:b, 0]).mean():.0f}' for a, b in zip(edge, edge[1:])))
print('observed temperature missing % by city', dict(zip(A.CID, (100 * np.isnan(obs).mean(1)).round(1).tolist())))
ZT = np.load(f'{A.R}/explora_pool/Z_T.npy', mmap_mode='r'); J = json.load(open(f'{A.R}/explora_pool/pool.json')); use = np.flatnonzero(J['usa'])[::6]
print('pool, % missing by month, every 6th usable station', len(use))
for m, name in enumerate(A.M7): x = np.isnan(np.asarray(ZT[use][:, :, m])); print(f'{name:24}', ' '.join(f'{100 * x[:, a:b].mean():3.0f}' for a, b in zip(edge, edge[1:])))
