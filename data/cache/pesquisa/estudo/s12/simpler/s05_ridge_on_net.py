"""(b) no-memory network + online ridge per station on (constant + standardised inputs). usage: s05_ridge_on_net.py diag|eb"""
from importlib import util; import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from stage2 import *
mode = sys.argv[1]; t = time.time(); m = meta('filt'); ey = m['ey']; z = np.load(f'{OUT}/net_nomem_oof.npz'); r = np.where(arr('M', 'filt'), arr('Y', 'filt') / ey - z['f'], np.nan); F = feats_linear('filt')
U, V, picks = tune_and_run(r, z['s'], m['folds'], lambda k: F, mode); new = arr('B', 'filt')[:, DAY2:] + (z['f'] + U)[:, DAY2:] * ey; np.savez(f'{OUT}/b_net_ridge_{mode}.npz', F=new, U=U, V=V)
base = saved('sem_aprendiz', 'filt'); print(f'{time.time() - t:.0f}s')
for n, a in (('no-memory net', base), ('published two-stage', arr('B', 'filt')[:, DAY2:] + np.load(f'{ROOT}/s8/abl_temp_duas_s1.npz')['duas'][..., 0] * ey), ('trees L1 filter (3)', trees_filter())): log(script='s05', name=f'{n} -> net + ridge ({mode})', picks=str(picks), **cmp(a, new, f'{n} -> net + ridge ({mode})'))
log(script='s05', name=f'net + ridge ({mode}) -> MA filter, same seed', **cmp(new, saved('base', 'filt'), f'net + ridge ({mode}) -> MA filter (1 seed)'))
