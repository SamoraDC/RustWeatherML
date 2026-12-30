"""How do the airports report temperature? Share of values on whole, half and tenth degrees and on whole Fahrenheit, per station."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, numpy as np
m = C.meta(); U = m['U']; raw = np.load(f'{C.DATA}/explora_pool/obs.npy', mmap_mode='r'); R = np.zeros((len(U), 5))
for j, u in enumerate(U):
    o = np.asarray(raw[u, C.DAY2 * 24:, 0], float); o = o[np.isfinite(o)]; f = o * 9 / 5 + 32; near = lambda x, t=.03: np.abs(x - np.round(x)) < t
    R[j] = near(o).mean(), near(2 * o).mean(), near(10 * o).mean(), near(f, .12).mean(), len(o)
net, reg = m['net'], m['region']
for g in ('Brazil', 'North America', 'Latin America', 'Europe', 'Africa+Middle East', 'Asia', 'Oceania'):
    k = reg == g; print(f"{g:20} n={k.sum():3d}  whole {np.quantile(R[k,0],[.1,.5,.9]).round(2)}  half {np.quantile(R[k,1],[.1,.5,.9]).round(2)}  tenth {np.quantile(R[k,2],[.1,.5,.9]).round(2)}  whole F {np.quantile(R[k,3],[.1,.5,.9]).round(2)}")
cls = np.where(R[:, 0] > .97, 'whole', np.where(R[:, 1] > .9, 'whole averaged', np.where(R[:, 2] > .95, 'tenth', 'other'))); print(dict(zip(*np.unique(cls, return_counts=True))))
k = cls == 'other'; print('other', [(int(U[j]), str(reg[j]), R[j].round(2).tolist()) for j in np.flatnonzero(k)[:12]])
k = cls == 'whole averaged'; print('whole averaged', [(int(U[j]), str(reg[j]), R[j].round(2).tolist()) for j in np.flatnonzero(k)[:12]])
np.save(f'{C.CACHE}/report_class.npy', cls); np.save(f'{C.CACHE}/report_share.npy', R)
# city observations
y = np.load(C.path('s5', 'cid_temp.npz'))['y']
for i, c in enumerate(C.CITIES): o = y[i][np.isfinite(y[i])].astype(float); print(f'{c:12} whole {np.mean(np.abs(o - np.round(o)) < .03):.2f} half {np.mean(np.abs(2 * o - np.round(2 * o)) < .03):.2f} tenth {np.mean(np.abs(10 * o - np.round(10 * o)) < .03):.2f} n {len(o)}')
