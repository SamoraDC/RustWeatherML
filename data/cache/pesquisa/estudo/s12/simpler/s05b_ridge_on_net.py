"""(b) no-memory network (filter inputs) + online ridge per station on (constant + the same 54 standardised inputs)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from stage2b import *
m = meta('filt'); ey = m['ey']; z = np.load(f'{OUT}/net_nomem_oof.npz'); r = np.where(arr('M', 'filt'), arr('Y', 'filt') / ey - z['f'], np.nan); F = linear('filt'); B = arr('B', 'filt')[:, DAY2:]
for name, sc in (('weights 1/s^2 of the network', z['s'] / np.nanmedian(z['s'])), ):
    print(name); U, V, picks, _ = diag(r, sc, m['folds'], F, [(10., 60.), (10., 200.), (10., 600.), (60., 200.), (60., 600.)], (30., 60., 120.)); new = B + (z['f'] + U)[:, DAY2:] * ey
np.savez(f'{OUT}/b_net_ridge.npz', F=new, U=U, V=V); base = saved('sem_aprendiz', 'filt')
for n, a in (('no-memory net', base), ('published two-stage', B + np.load(f'{ROOT}/s8/abl_temp_duas_s1.npz')['duas'][..., 0] * ey), ('trees L1 filter (3)', trees_filter())): log(script='s05b', name=f'{n} -> net + ridge', picks=str(picks), **cmp(a, new, f'{n} -> net + diagonal ridge'))
log(script='s05b', name='net + ridge -> MA filter, same seed', **cmp(new, saved('base', 'filt'), 'net + diagonal ridge -> MA filter (1 seed)'))
