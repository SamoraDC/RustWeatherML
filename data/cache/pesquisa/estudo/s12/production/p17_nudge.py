"""C4 against what really runs. The live system adds, for the first 24 hours, persistence(k) x (last observation - forecast of that hour) to the trees (src/production/forecast.rs, slopes fitted on out-of-sample errors by pipeline.rs).
Does the gain of the new model and of the blend survive when every arm receives its own nudge? Saved forecasts only. Issue every 3 hours; the first four months of year 2 fit the slopes, the other eight are scored (and the reverse)."""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
LABEL = sys.argv[1] if len(sys.argv) > 1 else 'cru_temp_lead_visto'; print('candidate', LABEL); C = np.load('s5/cid_cru_temp.npz'); y = C['y'][:, YEAR2:].astype(np.float64); a = lambda f: np.asarray(f, np.float64)[:, YEAR2:]
arms = dict(base=a(C['an']), v3=a(np.load('base/v3_visto_s1.npy')), new=a(np.load(f's8/cid_{LABEL}_s1.npz')['m']), unseen=a(np.load('s8/cid_cru_temp_base_s1.npz')['m'])); arms['blend'] = (arms['v3'] + arms['new']) / 2; n = y.shape[1]; print('hours', n, {k: round(float(np.nanmean(np.abs(y[..., None] - v))), 4) for k, v in arms.items()})
def slopes(F, lo, hi):
    e = (y - F[..., 0])[:, lo:hi]; r = []
    for k in range(1, 25): p, q = e[:, :-k], e[:, k:]; ok = np.isfinite(p) & np.isfinite(q); r.append((p[ok] * q[ok]).sum() / (p[ok] ** 2).sum())
    return np.array(r)
def loss(F, rho, nudge=True):
    """[city, issue hour, target 1..72]"""
    e = y - F[..., 0]; L = np.full((14, n, 72), np.nan)
    for k in range(1, 73): f = F[:, k:, (k - 1) // 24]; f = f + rho[k - 1] * np.nan_to_num(e[:, :-k]) if nudge and k <= 24 else f; L[:, :n - k, k - 1] = np.abs(y[:, k:] - f)
    L[:, np.arange(n) % 3 != 0] = np.nan; return L
bins = [(0, 3), (3, 6), (6, 12), (12, 24), (24, 48), (48, 72), (0, 24), (0, 72)]; cut = 2880
S = {k: (slopes(v, 0, cut), slopes(v, cut, n)) for k, v in arms.items()}; print('slopes after 1, 3, 6, 12, 24 h:', {k: v[1][[0, 2, 5, 11, 23]].round(3).tolist() for k, v in S.items()})
res = {}
for nudge in (False, True):
    L = {}
    for k, v in arms.items(): late, early = loss(v, S[k][0], nudge), loss(v, S[k][1], nudge); late[:, :cut] = early[:, :cut]; L[k] = late  # every hour is scored with slopes fitted on the other part
    print(f'\nwith the nudge: {nudge}\n  hours ahead            ' + ''.join(f'{f"{p + 1}-{q}":>9}' for p, q in bins))
    for k in arms: print(f'  MAE {k:8}           ' + ''.join(f'{np.nanmean(L[k][..., p:q]):9.3f}' for p, q in bins))
    for b in ('new', 'blend', 'unseen'):
        G = [A.ganho_t(L['v3'][..., p:q], L[b][..., p:q]) for p, q in bins]; print(f'  {b:7} below v3 by %     ' + ''.join(f'{g["ganho"]:+9.2f}' for g in G) + f'   all: [{G[-1]["ic"][0]:+.2f}; {G[-1]["ic"][1]:+.2f}], day 1: [{G[-2]["ic"][0]:+.2f}; {G[-2]["ic"][1]:+.2f}]'); res[f'{b}_{nudge}'] = [g['ganho'] for g in G]
        G = [A.ganho_t(L['v3'][..., p:q], L[b][..., p:q], cid=range(4)) for p, q in bins]; print(f'  {b:7} Brazil            ' + ''.join(f'{g["ganho"]:+9.2f}' for g in G) + f'   all: [{G[-1]["ic"][0]:+.2f}; {G[-1]["ic"][1]:+.2f}]')
log('nudge', candidate=LABEL, bins=bins, **res)
# age of the network: four-month blocks, trained up to seven days before each
E_ = {k: np.abs(y[..., None] - v) for k, v in arms.items()}; day = np.arange(n) // 24; starts = np.array([0, 2880 // 24, 5808 // 24]); age = day - starts[np.searchsorted(starts, day, side='right') - 1]; print('\ngain by age of the network, days since the last refit')
for lo, hi in ((0, 30), (30, 60), (60, 90), (90, 125)):
    m = (age >= lo) & (age < hi); r = {b: A.ganho_t(np.where(m[None, :, None], E_['v3'], np.nan), np.where(m[None, :, None], E_[b], np.nan)) for b in ('new', 'blend')}; print(f'  {lo:3d}-{hi:3d}: ' + '   '.join(f'{b} {g["ganho"]:+.2f} % [{g["ic"][0]:+.2f}; {g["ic"][1]:+.2f}]' for b, g in r.items()))
w = np.arange(n) // 168; ok = np.isfinite(E_['v3']) & np.isfinite(E_['blend']); g = np.array([100 * (1 - np.where(ok[:, w == q], E_['blend'][:, w == q], 0).sum() / np.where(ok[:, w == q], E_['v3'][:, w == q], 0).sum()) for q in range(52)]); print('blend against v3 week by week: worst', np.sort(g)[:5].round(2), 'share of weeks won', (g > 0).mean().round(2))
for q in (7, 14, 30):
    for c in range(1): x = np.array([[100 * (1 - np.nansum(E_['new'][i, d * 24:(d + q) * 24]) / max(np.nansum(np.where(np.isfinite(E_['new'][i, d * 24:(d + q) * 24]), E_['v3'][i, d * 24:(d + q) * 24], np.nan)), 1e-9)) for d in range(0, 365 - q, q)] for i in range(14)]); x[~np.isfinite(x)] = np.nan; print(f'new against v3 per city and window of {q} days: percentiles 1, 5, 50, 95, 99 of the gain', np.nanpercentile(x, [1, 5, 50, 95, 99]).round(1))
