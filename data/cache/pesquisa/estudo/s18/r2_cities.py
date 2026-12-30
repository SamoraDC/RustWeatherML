"""H-R2 and H-R2b (c): memory by likeness of the weather at the 14 cities, days 1 to 3, on the errors of the average of v3 and the new model.
Everything that is learned (likeness, half-life, coefficients of the kernels for errors 24, 48, 72 h old) comes from year 1 of the pool stations farther than 150 km from every city. Scored from June 2025 on."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.argv = [sys.argv[0], 'none']; from r2_analog import *; import numpy as np
import piscina as Q
names = [n for n in WEATHER if 'aifs' not in n]; far = Q.longe(list(range(14)), Q.info())[p['U']]; p1 = pool(1); E, M = errors((1,)); X = columns(names, 1); me, sd = np.nanmean(X, (0, 1, 2)), np.nanstd(X, (0, 1, 2)); std = lambda x: np.nan_to_num(np.clip((x - me) / sd, -5, 5)).astype(np.float32); V = std(X); del X; E, M, V = E[far], M[far], V[far]; print(far.sum(), 'pool stations farther than 150 km from every city', clock(), flush=True)
s, w, g, dz = pairs(E, M, V, 4500000); x = fit(dz, w, g); del dz; r, half = x[2:].astype(np.float32), float(np.exp(x[1])); o = np.argsort(-r); print('likeness learned there: half-life', round(half), 'd, weights', {names[j]: round(float(r[j]**2), 2) for j in o[:12]}, clock(), flush=True)
SV = [names.index(a) for a in SEVEN]; co = {}; u1 = np.where(M > 0, E, np.nan); k1 = (M > 0); k1[:, :120] = False
learnt = lambda E, M, V, lag: [kernel(E, M, V * r, lag, half, 1., 1.5, 150, 0), kernel(E, M, V * r, lag, half, .25, 3., 150, 0)]; fixed = lambda E, M, V, lag: two(E, M, V[..., SV], lag)
for lag in (1, 2, 3):
    F, L = fixed(E, M, V, lag), learnt(E, M, V, lag)
    for k, c in (('fixed', F), ('learned', L), ('both', F + L)): Z = np.stack(c, -1)[k1]; co[k, lag] = np.linalg.lstsq(Z.astype(float), E[k1].astype(float), rcond=None)[0]
print('coefficients', {k: v.round(2).tolist() for k, v in co.items()}, clock(), flush=True); np.savez('s18/likeness.npz', names=names, r=r, half=half, me=me, sd=sd, **{f'{k}_{l}': v for (k, l), v in co.items()}); del V
c = cities(); X, have = inputs_cities(); j = [have.index(n) for n in names]; D = c['days']; Vc = [std(X[:, S0:, l][..., j]).reshape(14, D, 24, -1) for l in range(3)]; del X; late = np.arange(D * 24)[None, :, None] >= 120 * 24; y = c['y'][..., None]
def study(base, tag, arms=('fixed', 'learned', 'both')):
    err = y - base; b0 = np.where(late, abs(err), np.nan); s_ = c['sd']; out = {}
    for shuffle in (False, True):
        P = {k: np.zeros(base.shape, np.float32) for k in arms}
        for l in range(3):
            u = (err / s_)[..., l].reshape(14, D, 24); m = np.isfinite(u).astype(np.float32); u = np.where(m > 0, np.clip(u, -3, 3), 0).astype(np.float32); W = shuffled(Vc[l]) if shuffle else Vc[l]; F, L = fixed(u, m, W, l + 1), learnt(u, m, W, l + 1)
            for k, z in (('fixed', F), ('learned', L), ('both', F + L)):
                if k in arms: P[k][..., l] = (np.stack(z, -1) @ co[k, l + 1]).reshape(14, -1) * s_[..., l]
        for k in arms:
            e1 = np.where(late, abs(err - P[k]), np.nan); r_ = A.ganho_t(b0, e1); b = A.ganho_t(b0, e1, cid=BR); d = [A.ganho_t(b0[..., l:l + 1], e1[..., l:l + 1])['ganho'] for l in range(3)]; n = f"{tag}, {k}{', placebo: shuffled weather' if shuffle else ''}"; show('H-R2 cities, ' + n, r_, f"days {d} Brazil {b['ganho']:+.2f} {b['ic']}"); note('H-R2_cities_' + n, r_, days=d, brazil=[b['ganho'], *b['ic']]); out[k, shuffle] = P[k]
    return out
P = study(c['mix'], 'average with v3'); np.save('s18/likeness_cities.npy', P['both', False]); study(c['new'], 'new model alone', ('both',))
