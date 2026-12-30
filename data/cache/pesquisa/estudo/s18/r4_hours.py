"""H-R4: the first hours after a report, on the errors of the average of v3 and the new model. Code of o1/comum.py, tables fitted on February 2025 up to a week before each block, scored June 2025 to January 2026.
Then two uses of the disagreement of the seven models of this very day: the covariance of their deviations between the hour of the report and the hour ahead, and "which model was right this morning" (ridge on the errors of the last 12 h). Placebo: the deviations of another day of the month."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
sys.path.insert(0, 'o1'); import comum as K; delta = int(sys.argv[1]); c = cities(); D = K.dados(); n = D['obs'].shape[1]; B = np.full((14, n), np.nan, np.float32); B[:, S0:] = c['mix'][..., 0]; D['BASE'] = B[:, :, None, None]; P = K.prepara(D, delta); P['e'] = np.where(np.arange(n)[None] >= S0, P['e'], np.nan).astype(np.float32); P['reg'] = K.regressores(P['e']); K.N0 = S0; BL = [(A.hora(2025, 6, 1), A.hora(2025, 10, 1)), (A.hora(2025, 10, 1), A.hora(2026, 2, 1))]; groups = {'+1..+6': (1, 6), '+7..+12': (7, 12), '+13..+24': (13, 24)}
T = D['T'][:, :, 0].astype(np.float32); dev = T - np.nanmean(T, -1, keepdims=True); usual = np.stack([K.mm(dev[..., m]) for m in range(7)], -1); an = np.nan_to_num(dev - usual); mix2 = lambda x: A.permuta_dias(x, 5)
def today(an):
    """per city and hour: ridge estimate of this day's mixture of the models from the errors of the last 12 h (weights 2^(-age/6 h))"""
    e = P['e']; ok = np.isfinite(e); e0 = np.nan_to_num(e); S = np.zeros((14, n, 7, 7), np.float32); b = np.zeros((14, n, 7), np.float32)
    for g in range(12): w = .5**(g / 6); a = np.nan_to_num(A.atras(an, g)); k = np.nan_to_num(A.atras(ok.astype(np.float32), g)); S += w * (a[..., None] * a[..., None, :]) * k[..., None, None]; b += w * a * (np.nan_to_num(A.atras(e0, g)) * k)[..., None]
    return np.linalg.solve(S + 4 * np.eye(7, dtype=np.float32), b[..., None])[..., 0]
beta = {False: today(an), True: None}; an_p = mix2(an); beta[True] = today(an_p); rows = {}
for a, b in BL:
    tb = K.tabelas(P, a - A.EMBARGO); t0 = np.arange(S0 + 48, a - A.EMBARGO - 24, 3)
    def build(times, cap=None):
        ci, t, h = (x.ravel() for x in np.meshgrid(np.arange(14), times, np.arange(1, 25), indexing='ij')); k = t + h < n; ci, t, h = ci[k], t[k], h[k]; j = P['j'][ci, t]; k = (j >= 0) & np.isfinite(P['e'][ci, t + h]); ci, t, h, j = ci[k], t[k], h[k], j[k]; m = K.memoria(P, tb, ci, t, h); e, v = P['e'][ci, t + h], t + h; X = []
        for A_, be in ((an, beta[False]), (an_p, beta[True])): aj, av = A_[ci, j], A_[ci, v]; X += [P['e'][ci, j] * (aj * av).sum(1) / ((aj**2).sum(1) + 2), (av * be[ci, j]).sum(1)]
        return ci, t, h, e, m, np.stack(X, -1)
    tr = build(t0); te = build(np.arange(a, b - 24, 3)); res = {'none': te[3], 'production': te[3] - te[4]['prod'], 'slope by hour': te[3] - te[4]['raft1'], 'five summaries': te[3] - te[4]['raft5']}; left = tr[3] - tr[4]['raft5']
    for tag, col in (('covariance of the day', [0]), ('who was right', [1]), ('both uses of the models', [0, 1]), ('placebo: both, another day', [2, 3])):
        add = np.zeros(len(te[3]))
        for lo, hi in groups.values(): i, o = (tr[2] >= lo) & (tr[2] <= hi), (te[2] >= lo) & (te[2] <= hi); w = np.linalg.lstsq(tr[5][i][:, col].astype(float), left[i].astype(float), rcond=None)[0]; add[o] = te[5][o][:, col] @ w
        res['five summaries + ' + tag] = res['five summaries'] - add
    for k, r in res.items(): rows.setdefault(k, []).append((te[0], te[1], te[2], abs(r)))
print(f'delay of the report {delta} h; phi of production in the last block', tb['prod'][[0, 1, 2, 5, 11, 23]].round(2), clock())
def arrays(k, lo, hi):
    L = np.full((14, n, 24), np.nan, np.float32); [L.__setitem__((q[0], q[1], q[2] - 1), q[3]) for q in rows[k]]; return L[:, BL[0][0]:, lo - 1:hi]
def test(what, a, b):
    for g, (lo, hi) in groups.items(): x, y = arrays(a, lo, hi), arrays(b, lo, hi); r = A.ganho_t(x, y); q = A.ganho_t(x, y, cid=BR); show(f'H-R4 {what}, {g} h (MAE {np.nanmean(np.nanmean(x, (1, 2))):.3f} -> {np.nanmean(np.nanmean(y, (1, 2))):.3f})', r, f"Brazil {q['ganho']:+.2f} {q['ic']}"); note(f'H-R4_delay{delta}_{what}_{g}', r, brazil=[q['ganho'], *q['ic']])
test('production rule against no update', 'none', 'production'); test('slope by hour against production', 'production', 'slope by hour'); test('five summaries against production', 'production', 'five summaries'); [test(f'+ {t} against five summaries', 'five summaries', 'five summaries + ' + t) for t in ('covariance of the day', 'who was right', 'both uses of the models', 'placebo: both, another day')]
