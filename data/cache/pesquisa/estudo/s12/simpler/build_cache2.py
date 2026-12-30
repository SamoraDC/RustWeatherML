"""Dense copies of both tables (raw = cru_temp_p3, filt = explora_pool_temp_p3): same rows, inputs, standardisation and folds as s8/dados_ma.py.
Layout [station, day, slot(, input)], 541 stations, 731 days, 8 three-hour slots. Y in C relative to the base of the table; B = base in C."""
import os, sys, time, json
H = os.path.dirname(os.path.abspath(__file__)); R_ = os.path.join(H, '..', '..')
for p in (os.path.join(R_, 's8'), R_): sys.path.insert(0, p)
import numpy as np, dados_ma as D
t = time.time(); C = f'{H}/cache'; keep = {}
for tag, var in (('raw', 'cru_temp'), ('filt', 'temp')):
    Z, Y, M, U, ey, N, (me, dp), (y, s, h) = D.carrega(var); F, cell = D.folds(U)
    d = f"{D.A.R}/linhas_pool/" + (f"{var}_p3" if var.startswith('cru_') else f"explora_pool_{var}_p3") + '/'; an, esc = np.load(d + 'an.npy'), np.load(d + 'esc.npy'); assert (esc == 1).all()
    B = np.full(Y.shape, np.nan, np.float32); i = np.searchsorted(U, s); B[i, h // 24, (h % 24) // 3] = an
    np.save(f'{C}/Z_{tag}.npy', Z); np.save(f'{C}/Y_{tag}.npy', (Y * ey).astype(np.float32)); np.save(f'{C}/B_{tag}.npy', B); np.save(f'{C}/M_{tag}.npy', M.astype(bool))
    np.savez(f'{C}/rows_{tag}.npz', i=i.astype(np.int32), d=(h // 24).astype(np.int32), q=((h % 24) // 3).astype(np.int8), h=h, y=y)
    np.savez(f'{C}/meta_{tag}.npz', U=U, cell=cell, ey=ey, names=np.array(N), me=me, dp=dp, **{f'{a}{k}': f[j] for k, f in enumerate(F) for j, a in enumerate(('tr', 'te'))})
    keep[tag] = (M.astype(bool), Y * ey + B, U); print(tag, Z.shape, 'ey', round(ey, 4), 'rows', int(M.sum()), f'{time.time() - t:.0f}s', flush=True); del Z
(Ma, Oa, Ua), (Mb, Ob, Ub) = keep['raw'], keep['filt']; print('same stations', (Ua == Ub).all(), 'rows only raw', int((Ma & ~Mb).sum()), 'only filter', int((Mb & ~Ma).sum())); ok = Ma & Mb; print('max |obs difference| between tables', float(np.nanmax(np.abs(Oa - Ob)[ok])))
print('folds (train, test stations):', [(len(a), len(b)) for a, b in F], 'cells', len(np.unique(cell)))
