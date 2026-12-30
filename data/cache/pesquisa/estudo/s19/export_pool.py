"""Writes data/cache/pool.bin, the lessons of the far stations for the trainer in Rust (src/training/school.rs).
Format: one line of JSON (inputs, mean, scale, unit, stations, days, first day), then little-endian i16: the inputs [station, day, slot, input] in thousandths of a standard deviation, then the targets [station, day, slot] in thousandths of `unit`, -32768 where the station was silent. Slot q of station i is 3 q + phase UTC."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, '..', d) for d in ('s11', 's8', '')]
import numpy as np, dados_ma as D
A, Q = D.A, D.Q; d = f'{A.R}/linhas_pool/cru_temp_plain_p3/'; names = json.load(open(d + 'nomes.json')); y, s, h = (np.load(d + k + '.npy') for k in 'ysh'); X = np.load(d + 'X.npy', mmap_mode='r'); drop = [i for i, n in enumerate(names) if n not in ('lead', 'models')]; early = h < D.LIM * 24
sample = np.asarray(X[np.flatnonzero(early)[::9]])[:, drop]; me, dp = np.nanmean(sample, 0), np.nanstd(sample, 0) + 1e-6; unit = float(y[early].std()); del sample; U = np.unique(s); far = Q.longe(list(range(14)), Q.info())[U]; at = np.full(int(s.max()) + 1, -1); at[U[far]] = np.arange(far.sum()); keep = np.flatnonzero(at[s] >= 0); days = int(h.max()) // 24 + 1; k = len(drop)
q = np.load(f'{HERE}/../s11/lead_raw_live_s1_b2.pt', allow_pickle=True) if False else None; head = dict(inputs=[names[i] for i in drop], mean=[float(v) for v in me], scale=[float(v) for v in dp], unit=unit, stations=int(far.sum()), days=days, first='2024-02-01'); path = f'{HERE}/../../../pool.bin'; line = (json.dumps(head) + '\n').encode(); shape = (int(far.sum()), days, 8, k); total = int(np.prod(shape))
with open(path, 'wb') as f: f.write(line); f.truncate(len(line) + 2 * (total + total // k))
Z = np.memmap(path, '<i2', 'r+', len(line), shape); Y = np.memmap(path, '<i2', 'r+', len(line) + 2 * total, shape[:3]); Y[:] = -32768; seen = 0
for r in np.array_split(keep, 60):
    x = np.asarray(X[r[0]:r[-1] + 1])[r - r[0]][:, drop]; a, b, c = at[s[r]], h[r] // 24, h[r] % 24 // 3; Z[a, b, c] = np.round(1000 * np.nan_to_num(np.clip((x - me) / dp, -5, 5))).astype(np.int16); t = y[r] / unit; good = np.isfinite(t); Y[a[good], b[good], c[good]] = np.clip(np.round(1000 * t[good]), -32767, 32767).astype(np.int16); seen += int(good.sum())
Z.flush(); Y.flush(); print(shape, seen, 'observed rows', os.path.getsize(path) / 1e6, 'MB; unit', round(unit, 4), 'names', head['inputs'][:9], '...', head['inputs'][-3:])
