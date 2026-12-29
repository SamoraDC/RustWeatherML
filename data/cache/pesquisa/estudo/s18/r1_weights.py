"""H-R1: weight of v3 and of the new model, one per lead, from the errors of the earlier blocks only (two-month blocks, the first one is training only)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
c = cities(); y = c['y'][..., None]; ev, en = y - c['v3'], y - c['new']; n = y.shape[1]; B = [(a - S0, b - S0) for a, b in A.blocos()]; wk = np.arange(n) // 168
def fit(a, b, l):
    """weight of v3: regression of the error of the new model on the difference of the errors, weekly sums for the uncertainty, shrunk towards 1/2"""
    x, z = (en - ev)[:, a:b, l], en[:, a:b, l]; ok = np.isfinite(x) & np.isfinite(z); x, z = np.where(ok, x, 0), np.where(ok, z, 0); w = (x * z).sum() / (x * x).sum(); r = x * (z - w * x); g = np.bincount(wk[a:b] - wk[a], r.sum(0)); se = np.sqrt((g**2).sum()) / (x * x).sum(); d = w - .5; return w, se, .5 + d**3 / (d * d + se * se)
P = {k: np.full(en.shape, np.nan) for k in ('weighted', 'copy')}; print('weight of v3 at days 1, 2, 3 (raw, standard error, shrunk) by block')
for a, b in B[1:]:
    q = [fit(0, a - A.EMBARGO, l) for l in range(3)]; print('  ', (a, b), [tuple(round(float(v), 3) for v in x) for x in q])
    for l in range(3): P['weighted'][:, a:b, l] = q[l][2] * c['v3'][:, a:b, l] + (1 - q[l][2]) * c['new'][:, a:b, l]
P['copy'][:, B[1][0]:] = (c['v3'] + 2 * c['new'])[:, B[1][0]:] / 3; late = np.arange(n)[None, :, None] >= B[1][0]; cut = lambda p: np.where(late, abs(y - p), np.nan); half = cut(c['mix'])
best = [min(np.arange(0, 1.001, .02), key=lambda w: np.nanmean(cut(w * c['v3'] + (1 - w) * c['new'])[..., l])) for l in range(3)]; P['best chosen afterwards'] = np.stack([best[l] * c['v3'][..., l] + (1 - best[l]) * c['new'][..., l] for l in range(3)], -1); P['new model alone'] = c['new']; print('best weights chosen afterwards', best)
for k, p in P.items():
    r, b = A.ganho_t(half, cut(p)), A.ganho_t(half, cut(p), cid=BR); d = [A.ganho_t(half[..., l:l + 1], cut(p)[..., l:l + 1])['ganho'] for l in range(3)]; show(f'H-R1 {k}, against half and half', r, f"days {d} Brazil {b['ganho']:+.2f} {b['ic']}"); note(f'H-R1_{k}', r, brazil=str(b['ganho']), days=d)
r = A.ganho_t(cut(c['new']), cut(P['weighted'])); show('H-R1 weighted, against the new model alone', r); note('H-R1_weighted_vs_new', r)
