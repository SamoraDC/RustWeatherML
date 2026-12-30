"""Station history length by intervention: the closed-form memory of every held-out station is emptied on 1 Feb 2025 and refilled day by day (weights unchanged, own memory code). Gain by days since the restart, against the memory with all the past and against the trees. Only the apprentice restarts: the inputs keep their own short memories. usage: cold_start.py raw|filter"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, memory_np as N, numpy as np
v = sys.argv[1]; t = time.time(); T = np.load(f'{C.CACHE}/trunk_{v}.npz'); m = C.meta(); ok, cell = m['ok'], m['cell']; Y, M, f, sg, fold, ey = (T[k] for k in ('Y', 'M', 'f', 'sg', 'fold', 'ey')); phi = T['phi'][:, 366:]; q = np.zeros((541, 365, 8))
for k in range(5): i = np.flatnonzero(fold == k); q[i] = N.memory(f[i, 366:].astype(np.float64), phi[i], sg[i, 366:].astype(np.float64), Y[i, 366:].astype(np.float64), M[i, 366:], T['rate'][k], T['kappa'][k])
new = (Y[:, 366:] - q) * float(ey); full = C.load('raw_s1' if v == 'raw' else 'ma_s1'); tree = C.load('treel1_s1'); f0 = (Y[:, 366:] - f[:, 366:]) * float(ey); out = {}; print(v, f'{time.time() - t:.0f}s'); days = np.arange(365)[None, :, None]
for a, b in ((0, 2), (2, 9), (9, 16), (16, 30), (30, 60), (60, 90), (90, 180), (180, 365)):
    k = ok & (days >= a) & (days < b); r = {n: C.paired_pool(x, y_, k, cell, days=1, one_way='unit') for n, x, y_ in (('restarted against trees', tree, new), ('full memory against trees', tree, full), ('restarted against full memory', full, new))}; out[f'{a}-{b}'] = {n: {q_: x[q_] for q_ in ('gain', 'lo', 'hi')} for n, x in r.items()}; print(f'   days {a:3}-{b - 1:3} after the restart: ' + '   '.join(f'{n} {C.show(x)}' for n, x in r.items()))
C.record(f'cold_start_{v}', out)
