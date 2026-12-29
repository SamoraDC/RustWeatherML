"""Shared pieces of the audit "a simpler explanation" (CPU only, exploration tier only). Forecasts are kept in absolute C, [station, day of year 2, slot], so raw and filter versions are compared on identical rows."""
import os, sys, json, time
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(H, '..', '..')
for p in (H, os.path.join(ROOT, 's8'), ROOT): sys.path.insert(0, p)
import numpy as np, arnes as A
C, OUT = f'{H}/cache', f'{H}/out'; DAY2 = A.hora(2025, 2, 1) // 24; LIM = (A.hora(2025, 2, 1) - A.EMBARGO) // 24   # first day of year 2; first day not used in training
def meta(tag): m = np.load(f'{C}/meta_{tag}.npz'); return dict(U=m['U'], cell=m['cell'], ey=float(m['ey']), names=[str(n) for n in m['names']], folds=[(m[f'tr{k}'], m[f'te{k}']) for k in range(5)])
def arr(kind, tag, mmap=False): return np.load(f'{C}/{kind}_{tag}.npy', mmap_mode='r' if mmap else None)
_o = {}
def obs2():
    """observation in C [541, 365, 8] and mask, year 2"""
    if not _o: _o['M'] = arr('M', 'filt')[:, DAY2:]; _o['O'] = (arr('Y', 'filt') + arr('B', 'filt'))[:, DAY2:]; _o['cell'] = meta('filt')['cell']; _o['fold'] = np.full(541, -1); [_o['fold'].__setitem__(te, k) for k, (_, te) in enumerate(meta('filt')['folds'])]
    return _o['O'], _o['M'], _o['cell'], _o['fold']
def saved(label, tag, seeds=(1,)):
    """absolute forecast of a saved network s8/p_<var>_<label>_s*.npz (mean of seeds)"""
    v = 'temp' if tag == 'filt' else 'cru_temp'; z = [np.load(f'{ROOT}/s8/p_{v}_{label}_s{s}.npz') for s in seeds]; return arr('B', tag)[:, DAY2:] + np.mean([a['P'][..., 0] for a in z], 0) * float(z[0]['ey'])
def trees_filter(seeds=(1, 2, 3), kind='arvl1'): return arr('B', 'filt')[:, DAY2:] + np.mean([np.load(f'{ROOT}/s8/{kind}_temp_s{s}.npy') for s in seeds], 0)
def cmp(a, b, name='', folds=None, quiet=False, slots=None):
    """a, b = absolute forecasts; paired gain of b over a with the study's own two-way clustered interval (same sums as s8/compara_ma.py)"""
    O, M, cell, fold = obs2(); ok = M & np.isfinite(a) & np.isfinite(b)
    if folds is not None: ok = ok & np.isin(fold, folds)[:, None, None]
    ea, eb = np.abs(O - a), np.abs(O - b); W = 52; f = lambda e: np.where(ok, e, 0.)[:, :W * 7].reshape(len(e), W, -1).sum(2); n = f(np.ones_like(ea)); k = n.sum(1) > 0; r = A.ganho_pool(f(ea)[k], f(eb)[k], np.asarray(cell)[k]); r['mae_a'], r['mae_b'] = [float((f(e)[k].sum(1) / n[k].sum(1)).mean()) for e in (ea, eb)]; r['row_a'], r['row_b'] = float(ea[ok].mean()), float(eb[ok].mean()); r['rows'] = int(ok.sum())
    if not quiet: print(f"{name:58s} MAE {r['mae_a']:.4f} -> {r['mae_b']:.4f}  gain {r['ganho']:+.2f} % [{r['ic'][0]:+.2f}; {r['ic'][1]:+.2f}] better at {100 * r['melhoram']:.0f} % of {r['estacoes']} stations", flush=True)
    return r
def log(**k):
    """results of this audit only (never the study ledger)"""
    with open(f'{H}/results.jsonl', 'a') as f: f.write(json.dumps(dict(when=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **k), default=float) + '\n')
