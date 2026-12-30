"""(a) absolute-error trees on the RAW table (first time they are scored) against the saved forecasts. usage: s07_raw_trees.py folds"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib import *
fo = [int(c) for c in sys.argv[1]]; F = np.full((541, 731, 8), np.nan, np.float32)
for k in fo: z = np.load(f'{OUT}/tree_raw_{k}_s1_l1_500.npz'); F[z['st']] = z['P']
np.save(f'{OUT}/tree_raw_oof.npy', F); T = arr('B', 'raw')[:, DAY2:] + F[:, DAY2:]
for n, a, b in (('trees L1 filter (1 seed) -> trees L1 raw', trees_filter((1,)), T), ('no-memory net filter -> trees L1 raw', saved('sem_aprendiz', 'filt'), T), ('ridge alone -> trees L1 raw', np.load(f'{OUT}/abs_ridge_only.npy'), T), ('trees L1 raw -> MA raw, 600 steps', T, saved('base', 'raw')), ('trees L1 raw -> MA raw, 1800 steps', T, saved('longo', 'raw')), ('trees L1 raw -> MA filter, 1 seed', T, saved('base', 'filt'))): log(script='s07', folds=fo, name=n, **cmp(a, b, n, folds=fo))
r1 = np.load(f'{OUT}/abs_ridge_only.npy'); cmp(T, .5 * T + .5 * r1, 'trees L1 raw -> half-half with the ridge alone', folds=fo); cmp(.5 * T + .5 * r1, saved('longo', 'raw'), 'that average -> MA raw, 1800 steps', folds=fo)
