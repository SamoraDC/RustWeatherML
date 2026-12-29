"""The study scores every hour with forecasts exactly 24 (48, 72) hours old and no delay of publication. A live run at hour t has the newest run of every model, L hours after its start, and uses the archive only for hours already gone.
Emulation with archived ages: 0-5 h, 24-29, 48-53, 72-77 h (and 96-101 h for temperature). A target k hours ahead is served by a run k + (t - start) old, t - start = 6..12 h (mean 9.5: 6 h of delay plus a cycle of 6 h).
  study     lead = ceil(k / 24), the same archive everywhere
  nearest   the archived age closest to k + 9.5 h: no bias on average          older / younger   the next archive above / below: brackets
Hours up to t always come from the archive of the lead (as the network was trained). Station memory: the study's rule (days <= D - lead - 2), the same in all views. Same (issue, target) pairs in every view."""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cities import *
t0 = time.time(); every = int(sys.argv[1]) if len(sys.argv) > 1 else 7; D = load(); S = Models(); y = D['y']; TL = np.load(f'{A.R}/explora_ms/TL.npy', mmap_mode='r'); fields = [k for k in KEYS if k not in ('T', 'obs')]
E = '../dados/explora'; Z0 = {k: np.asarray(np.load(f'{E}/Z_{k}.npy', mmap_mode='r')[:14]) for k in ('T', 'RH', 'U', 'V', 'G', 'PR', 'C', 'P')}; T0 = Z0['T']; tI = T0[..., 2]; rh = np.clip(Z0['RH'][..., 2], 1, 100); g_ = np.log(rh / 100) + 17.625 * tI / (243.04 + tI); dew = 243.04 * g_ / (17.625 - g_)
young = dict(I_dew=dew, I_cloud=Z0['C'][..., 2], I_ws=np.hypot(Z0['U'][..., 2], Z0['V'][..., 2]), I_wd=np.degrees(np.arctan2(-Z0['U'][..., 2], -Z0['V'][..., 2])) % 360, I_gust=Z0['G'][..., 2], I_pres=Z0['PR'][..., 2], G_cloud=Z0['C'][..., 1], P=Z0['P'])  # sun and CAPE of 0-5 h are not in the city archive: the 24 h ones stay
# ages 0..4 (0 = 0-5 h, 1 = 24-29 h, ...)
def aged(k, a): return (T0 if a == 0 else D['T'][:, :, a - 1] if a <= 3 else np.asarray(TL[:, :, 0])) if k == 'T' else (young[k] if a == 0 and k in young else D[k][:, :, min(max(a, 1), 3) - 1, slice(None) if k == 'P' else 0])
AGED = {k: [np.asarray(aged(k, a)) for a in range(5)] for k in ['T'] + fields}; print('fields agree in unit: 0-5 h against day 1, median ratio of wind', float(np.nanmedian(young['I_ws'] / np.maximum(D['I_ws'][:, :, 0, 0], .3))), 'pressure difference', float(np.nanmedian(young['I_pres'] - D['I_pres'][:, :, 0, 0])), f'{time.time() - t0:.0f}s', flush=True)
k = np.arange(1, 73); lead = (k - 1) // 24; VIEW = {'study': None, 'nearest': np.clip(np.round((k + 9.5 - 2.5) / 24), 0, 4).astype(int), 'older': np.clip(np.ceil((k + 7) / 24), 0, 4).astype(int), 'younger': np.clip(np.floor((k + 7) / 24), 0, 4).astype(int)}
B_, PAST = 46 * 24, None; issues = np.concatenate([d * 24 + np.array([0, 9, 15, 21])[i % 4:i % 4 + 1] for i, d in enumerate(range(DAY2 + 3, DAYS - 4, every))]); issues = np.concatenate([issues, issues // 24 * 24 + (issues % 24 + 12) % 24]); issues.sort()
# station memory of every day and lead, from the clean archive
def coefficients(l):
    X, m = S.inputs(D, l); r = (y - m) / S.ey; ok = np.isfinite(r); sh = lambda q: torch.from_numpy(np.ascontiguousarray(q.reshape(14, DAYS, 24, *q.shape[2:]), dtype=np.float32)); f, ph, sg = S.net.trunk(sh(S.standard(X, l))); M = sh(ok.astype(np.float32)); w = torch.exp(S.net.log_kappa) * M / 3 / sg ** 2; pw = ph * w[..., None]; G, c = (pw.mT @ ph).flatten(2), (pw.mT @ ((sh(np.nan_to_num(r)) - f) * M)[..., None])[..., 0]
    e = torch.arange(DAYS); age = torch.arange(DAY2, DAYS)[:, None] - (l + 2) - e[None]; K = torch.where(age >= 0, torch.exp(-torch.exp(S.net.log_slow) * age.clamp(min=0).float()), torch.zeros(())); Q = (K @ G).reshape(14, -1, 32, 32); return torch.cholesky_solve((K @ c)[..., None], torch.linalg.cholesky(Q + torch.eye(32)))[..., 0]
with torch.no_grad(): d = [coefficients(l) for l in range(3)]
print(f'memories {time.time() - t0:.0f}s; {len(issues)} issue times', flush=True); OUTF = {v: {a: np.full((14, len(issues), 72), np.nan, np.float32) for a in ('base', 'v3', 'new')} for v in VIEW}; truth = np.stack([y[:, t + 1:t + 73] for t in issues], 1); sun, sea = SOL(HOURS, A.LAT, A.LON)
with torch.no_grad():
    for i, t in enumerate(issues):
        a, b = (t // 24 - 46) * 24, t + 73; n = b - a; A.sol = lambda m, la, lo: (sun[:, a:a + m], sea[:, a:a + m]); arch = {q: D[q][:, a:b] for q in ['T'] + fields}; yc = y[:, a:b].copy(); yc[:, t + 1 - a:] = np.nan
        for v, ages in VIEW.items():
            W = arch
            if ages is not None:
                W = {}
                for q in ['T'] + fields:
                    x = arch[q].copy(); ahead = np.stack([AGED[q][ages[j]][:, t + 1 + j] for j in range(72)], 1); x[:, t + 1 - a:] = ahead[:, :, None] if q in ('T', 'P') else ahead[:, :, None, None]; W[q] = x
            for l in range(3):
                j = np.arange(24 * l, 24 * l + 24); rows = np.tile(t + 1 + j - a, (14, 1)); X, m = S.inputs(dict(W, y=yc), l, rows); f, ph, _ = S.net.trunk(torch.from_numpy(S.standard(X, l))); day = (t + 1 + j) // 24 - DAY2; OUTF[v]['base'][:, i, j] = m; OUTF[v]['new'][:, i, j] = m + (f + (ph * d[l][:, day]).sum(-1)).numpy() * S.ey
            Q = {('obs' if q == 'y' else q): x for q, x in W.items() if q != 'P'}; Q['obs'] = yc[..., None]; X, _, mu = A.tabela_v3(Q); pick = X[:, t + 1 - a + np.arange(72), lead]; OUTF[v]['v3'][:, i] = mu[:, t + 1 - a + np.arange(72), lead] + S.v3.predict(pick.reshape(-1, pick.shape[-1]), num_threads=2).reshape(14, 72)
        if i % 20 == 0: print(i, f'{time.time() - t0:.0f}s cpu {time.process_time():.0f}s', flush=True)
A.sol = SOL; np.savez_compressed(f'{CACHE}/issue_time.npz', issues=issues, truth=truth, **{f'{v}_{a}': q for v in OUTF for a, q in OUTF[v].items()})
