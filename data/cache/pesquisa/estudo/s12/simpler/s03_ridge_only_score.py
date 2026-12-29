"""Year-2 score of the ridge alone with the settings chosen by s02 (per fold, training stations, year 1)."""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib import *; import ridge as Rg
t = time.time(); m = meta('raw'); ey = m['ey']; Z = arr('Z', 'raw', True); Y = arr('Y', 'raw') / ey; W = arr('M', 'raw').astype(np.float32); B = arr('B', 'raw')[:, DAY2:]; pick = np.load(f'{OUT}/pick_ridge_only.npy', allow_pickle=True).item(); F = np.full((541, 365, 8), np.nan, np.float32); V = np.full((541, 731, 8), np.nan, np.float32)
feat = lambda j: np.concatenate([np.ones((len(j), *Z.shape[1:3], 1), np.float32), np.asarray(Z[j])], -1)
for k, (tr, te) in enumerate(m['folds']):
    half, a, b = pick[k]; P = Rg.online(lambda j, te=te: feat(te[j]), Y[te], W[te], [a] + [b] * 50, half); V[te] = P; F[te] = P[:, DAY2:] * ey + B[te]
np.save(f'{OUT}/ridge_only_all_days.npy', V); np.save(f'{OUT}/abs_ridge_only.npy', F); print(f'{time.time() - t:.0f}s')
for n, a in (('means', arr('B', 'raw')[:, DAY2:]), ('filter', arr('B', 'filt')[:, DAY2:]), ('no-memory net on the filter', saved('sem_aprendiz', 'filt')), ('trees L1 on the filter (3)', trees_filter()), ('MA raw long', saved('longo', 'raw')), ('MA filter (3)', saved('base', 'filt', (1, 2, 3)))): log(script='s03', name=f'{n} -> ridge alone on raw inputs', **cmp(a, F, f'{n} -> ridge alone on raw inputs'))
