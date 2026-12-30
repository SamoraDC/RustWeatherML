"""v3-like trees (the study's replica of the production table and parameters) trained only on year 1, saved so that it can be stressed. Same call as confirm/run_v3.py: every 2nd hour, seven-day embargo."""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
t = time.time(); D = A.carrega('explora_ms', chaves=['T', 'obs', 'I_dew', 'I_cloud', 'I_ws', 'I_wd', 'I_gust', 'I_pres', 'I_rad', 'G_cape', 'G_cloud']); y = D['obs'][..., 0][..., None]
n1 = YEAR2; D1 = {k: np.array(v[:, :n1]) for k, v in D.items()}; X, names, base = A.tabela_v3(D1); r = (y[:, :n1] - base); h = np.arange(n1)[None, :, None]
ok = np.isfinite(r) & (h >= 28 * 24) & (h < YEAR2 - 168) & (h % 2 == 0); print('rows', ok.sum(), 'columns', X.shape[-1], f'{time.time() - t:.0f}s', flush=True)
m = A.treina(X.reshape(-1, X.shape[-1]), r.reshape(-1), ok.reshape(-1), dict(seed=1)); m.save_model(f'{CACHE}/v3like_8784.txt'); json.dump(names, open(f'{CACHE}/v3like_names.json', 'w')); print(f'saved {time.time() - t:.0f}s')
