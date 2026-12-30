"""How large a gain could pure selection produce? All saved temperature forecasts are treated as candidates that are truly EQUAL to the reference (gains centred at zero); the noise is resampled jointly (4-week blocks at the cities; cells x weeks at the pool) and the best candidate is picked each time."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cities as M, common as C, numpy as np
from cities import E, F, y, BR, ALL, H0
rd = lambda *p: np.load(C.path(*p))[:, H0:]; av = lambda L: np.mean(L, 0); out = {}
X = {'agn seen': F['agn seen (trees)'], 'agn unseen': F['agn unseen (trees)']}
mu = rd('base', 'media.npy')
for n in ('agn_bruto_fora', 'agn_bruto_visto', 'agn_fora', 'agn_semdev_fora', 'agn_semdev_visto', 'agn_visto', 'ancora'): X['s2 ' + n] = rd('s2', n + '.npy')
for n in ('fora', 'sem_ambos', 'sem_fisica', 'sem_id', 'sem_vies'): X['s2 ' + n] = mu + rd('s2', n + '.npy')
for n in ('filtro_p23', 'filtro_p618', 'filtro_p618+lead', 'kal_ancora', 'UPC_s1', 'SPC_s1', 'UP_enc'): X['s4 ' + n] = rd('s4', n + '.npy')
X['s4 kal_fora'] = av([rd('s4', f'kal_fora_s{k}.npy') for k in (1, 2)]); X['s4 kal_visto'] = av([rd('s4', f'kal_visto_s{k}.npy') for k in (1, 2, 3)]); X['s4 UP'] = av([rd('s4', f'UP_s{k}.npy') for k in (1, 2, 3)]); X['s5 trees'] = rd('s5', 'arv_temp_s1.npy')
for n in ('l1_v3', 'l1_agn', 'lin_v3', 'rede_fixo_v3', 'rede_real_v3', 'rede_real_agn'): X['l1 ' + n] = av([rd('l1', 'arr', f'{n}_s{k}.npy') for k in (1, 2, 3)])
for n in ('lr025_v3_s1', 'rec6_v3_s1', 'rec12_v3_s1', 'ridge_v3'): X['l1 ' + n] = rd('l1', 'arr', n + '.npy')
MA = {k: F[k] for k in ('raw seen', 'filter-MA seen', 'raw unseen', 'filter-MA unseen x3', 'filter-MA unseen s1', 'filter-MA unseen lead', 'no memory unseen')}; MA['filter-MA unseen, lead factors'] = np.load(C.path('s8', 'enc_temp_base.npz'))['m'][:, H0:]
X.update(MA); X = {k: v for k, v in X.items() if np.isfinite(v[M.ok]).mean() > .999}; ok = M.ok & np.all([np.isfinite(v) for v in X.values()], 0); print(len(X), 'single recipes saved for the 14 cities; common rows', ok.sum(), 'of', M.ok.sum()); M.ok = ok
ref = F['v3 x3']; blends = {f'v3 + {k}': .5 * (ref + v) for k, v in X.items()}; old = av([ref, F['agn seen (trees)'], X['l1 rede_real_v3'], X['l1 rede_real_agn']]); blends['four old models'] = old
E.clear(); E['ref'] = y - ref; E.update({k: y - v for k, v in {**X, **blends}.items()}); keys = [k for k in E if k != 'ref']; single = [k for k in keys if k in X]; bl = [k for k in keys if k in blends]
R_ = {c: [M.gain('ref', k, cs) for k in keys] for c, cs in (('all', ALL), ('Brazil', BR))}; Z = {c: np.array([r['z'] for r in v]) for c, v in R_.items()}; G = {c: np.array([r['gain'] for r in v]) for c, v in R_.items()}; rng = np.random.default_rng(5); blocks = np.arange(52).reshape(13, 4)
print('chance check of the bootstrap: se of raw seen', Z['all'][keys.index('raw seen')].std(ddof=1) / 52 ** .5)
def null(z, sel, reps=20000):
    q = z[sel] - z[sel].mean(1, keepdims=True); bm = q.reshape(len(sel), 13, 4).mean(2) * np.sqrt(13 / 12); w = rng.multinomial(13, np.ones(13) / 13, reps) / 13; return bm @ w.T  # [arm, rep] mean gain under 'no arm is better than the reference'
for c in ('all', 'Brazil'):
    print(f'\n== {c}: gains over v3 x3 (candidates centred at zero, 4-week blocks)')
    for name, sel_k in (('every single recipe saved', single), ('single recipes within 2 % of v3', [k for k in single if abs(G['all'][keys.index(k)]) < 2]), ('versions of the new model', [k for k in single if k in MA]), ('every half-half blend with v3', bl), ('blends within 3 % of v3', [k for k in bl if abs(G['all'][keys.index(k)]) < 3])):
        sel = [keys.index(k) for k in sel_k]; N = null(Z[c], sel); mx = N.max(0); best = max(sel, key=lambda i: G[c][i]); g = G[c][best]; t = {}
        se = N.std(1); o = {n: G[c][keys.index(n)] for n in ('raw seen', 'v3 + raw seen', 'four old models') if n in keys and keys.index(n) in sel}
        print(f"{name:36} K={len(sel):2d}  best-of-K under pure noise: mean {mx.mean():+.2f} %, 95th percentile {np.quantile(mx, .95):+.2f} %, 99.9th {np.quantile(mx, .999):+.2f} % | best observed {g:+.2f} % ({keys[best]}), reality-check p {np.mean(mx >= g):.4f}" + ''.join(f' | {n} {v:+.2f} % p {np.mean(mx >= v):.4f}' for n, v in o.items())); out[f'{c} | {name}'] = dict(K=len(sel), mean=mx.mean(), q95=np.quantile(mx, .95), q999=np.quantile(mx, .999), best=keys[best], gain=g, p=np.mean(mx >= g), others={n: (v, float(np.mean(mx >= v))) for n, v in o.items()})
    o = np.argsort(-G[c]); print('  ranking:', '; '.join(f'{keys[i]} {G[c][i]:+.2f}' for i in o[:14]))
# ---- the pool
m = C.meta(); okp, cell = m['ok'], m['cell']; f = lambda e: C.weekly(np.where(okp, np.abs(e), 0.)); arms = ['ma_s1', 'ma_s2', 'ma_s3', 'ma_long_s1', 'abl_duas', 'abl_grande', 'abl_linear', 'abl_meia90', 'abl_meia270', 'abl_meia540', 'new_sum', 'new_rates', 'new_mae', 'new_phys', 'nomem_s1', 'raw_s1', 'raw_long_s1', 'treel1_s2', 'treel1_s3', 'treel2_s1', 'treel2_s2', 'treel2_s3', 'filter']
W = {a: f(C.load(a)) for a in arms + ['treel1_s1']}; u, i1 = np.unique(cell, return_inverse=True); nc = len(u)
def pool_null(refn, cand, reps=3000):
    A = W[refn]; a = A.sum(1); k = a > 0; T = []
    for b in cand: B = W[b]; R = B.sum(1) / a; gi = 100 * (1 - R); inf = (-100 * (B - R[:, None] * A) / a[:, None] + (gi - gi.mean())[:, None] / 52) / len(a); M_ = np.zeros((nc, 52)); np.add.at(M_, i1, inf); T.append((gi.mean(), M_))
    g = np.array([t[0] for t in T]); Q = np.array([t[1] for t in T]); r = np.empty((len(cand), reps))
    for q in range(reps): wc = np.bincount(rng.integers(0, nc, nc), minlength=nc); wt = np.bincount(rng.integers(0, 13, 13), minlength=13).repeat(4); r[:, q] = np.einsum('kct,c,t->k', Q, wc.astype(float), wt.astype(float), optimize=True)
    return g, r
print('\n== pool (541 held-out stations), cells x 4-week blocks')
for name, refn, cand in (('all arms against the trees on absolute error', 'treel1_s1', [a for a in arms if a != 'filter']), ('variants of the new model against its first version', 'ma_s1', ['ma_s2', 'ma_s3', 'ma_long_s1', 'abl_linear', 'abl_meia90', 'abl_meia270', 'abl_meia540', 'new_sum', 'new_rates', 'new_mae', 'new_phys', 'raw_s1', 'raw_long_s1'])):
    g, r = pool_null(refn, cand); mx = r.max(0); b = int(np.argmax(g)); print(f"{name}: K={len(cand)}  best-of-K under pure noise: mean {mx.mean():+.2f} %, 95th percentile {np.quantile(mx, .95):+.2f} % | best observed {cand[b]} {g[b]:+.2f} %, reality-check p {np.mean(mx >= g[b]):.4f}"); out['pool | ' + name] = dict(K=len(cand), mean=mx.mean(), q95=np.quantile(mx, .95), best=cand[b], gain=g[b], p=np.mean(mx >= g[b]))
C.record('selection', out)
# ---- studentized reality check (every arm divided by its own standard error, so that noisy bad arms do not dominate)
print('\n== studentized: is the best |t| of K larger than chance allows?'); out['studentized'] = {}
for c in ('all', 'Brazil'):
    for name, sel_k in (('43 single recipes', single), ('44 blends', bl), ('all 87', keys)):
        sel = [keys.index(k) for k in sel_k]; N = null(Z[c], sel); se = N.std(1, keepdims=True); mt = (N / se).max(0); t = G[c][sel] / se[:, 0]; r = {k: (round(float(t[sel_k.index(k)]), 2), float(np.mean(mt >= t[sel_k.index(k)]))) for k in ('raw seen', 'filter-MA seen', 'v3 + raw seen', 'four old models') if k in sel_k}; print(f'{c:7}{name:18} 95 % limit of the largest t {np.quantile(mt, .95):.2f}; ' + '; '.join(f'{k}: t {a} adjusted p {b:.4f}' for k, (a, b) in r.items())); out['studentized'][f'{c} {name}'] = r
C.record('selection', out)
