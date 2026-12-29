"""Dense copy of the table (same rows, inputs, standardisation and folds as s8/dados_ma.py) for memory-mapped use by the other scripts of this folder."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, numpy as np, dados_ma as D
t = time.time(); Z, Y, M, U, ey, N, (me, dp), (y, s, h) = D.carrega('temp'); F, cell = D.folds(U); os.makedirs(C.CACHE, exist_ok=True)
print(Z.shape, 'ey', ey, 'rows', int(M.sum()), f'{time.time() - t:.0f}s', flush=True)
np.save(f'{C.CACHE}/Z.npy', Z); np.save(f'{C.CACHE}/Y.npy', Y); np.save(f'{C.CACHE}/M.npy', M.astype(bool))
np.savez(f'{C.CACHE}/meta.npz', U=U, cell=cell, ey=ey, names=np.array(N), me=me, dp=dp, **{f'{a}{k}': f[i] for k, f in enumerate(F) for i, a in enumerate(('tr', 'te'))})
print('folds', [(len(a), len(b)) for a, b in F], f'{time.time() - t:.0f}s')
