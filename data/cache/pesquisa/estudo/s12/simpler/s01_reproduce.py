"""Reproduces the published pool numbers from the saved files with this audit's scorer (absolute C, identical rows)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib import *
O, M, cell, fold = obs2(); print('rows year 2', int(M.sum()), 'stations', len(O))
F = dict(means=arr('B', 'raw')[:, DAY2:], filter=arr('B', 'filt')[:, DAY2:], trees_l1=trees_filter(), trees_l1_s1=trees_filter((1,)), ma_f3=saved('base', 'filt', (1, 2, 3)), ma_f1=saved('base', 'filt'), ma_f_long=saved('longo', 'filt'), nomem=saved('sem_aprendiz', 'filt'), ma_r1=saved('base', 'raw'), ma_r_long=saved('longo', 'raw'))
z = np.load(f'{ROOT}/s8/abl_temp_duas_s1.npz'); F['two_stage'] = arr('B', 'filt')[:, DAY2:] + z['duas'][..., 0] * meta('filt')['ey']; F['wide'] = arr('B', 'filt')[:, DAY2:] + np.load(f'{ROOT}/s8/abl_temp_grande_s1.npz')['grande'][..., 0] * meta('filt')['ey']
F['linear'] = arr('B', 'filt')[:, DAY2:] + np.load(f'{ROOT}/s8/abl_temp_linear_s1.npz')['linear'][..., 0] * meta('filt')['ey']
for k, v in F.items(): print(f'{k:12s} MAE over rows {np.abs(O - v)[M & np.isfinite(v)].mean():.4f}')
for a, b, n in (('trees_l1', 'ma_f3', 'C1 trees L1 (3) -> MA filter (3)'), ('nomem', 'ma_f1', 'C2 no memory -> memory'), ('two_stage', 'ma_f1', 'C3 two-stage -> end to end'), ('nomem', 'two_stage', '   no memory -> two-stage'), ('nomem', 'linear', '   no memory -> MA with linear directions'), ('nomem', 'wide', '   no memory -> 4x wider, 3x longer'), ('trees_l1', 'ma_r1', 'trees L1 on filter (3) -> MA raw, 600 steps'), ('trees_l1', 'ma_r_long', 'trees L1 on filter (3) -> MA raw, 1800 steps'), ('ma_f1', 'ma_r1', 'MA filter -> MA raw, 600 steps'), ('ma_f_long', 'ma_r_long', 'MA filter -> MA raw, 1800 steps'), ('trees_l1', 'nomem', 'trees L1 -> no-memory net')):
    log(script='s01_reproduce.py', name=n, **cmp(F[a], F[b], n))
for k in range(5): cmp(F['trees_l1'], F['ma_f3'], f'C1 fold {k}', folds=[k]); cmp(F['nomem'], F['ma_f1'], f'C2 fold {k}', folds=[k])
