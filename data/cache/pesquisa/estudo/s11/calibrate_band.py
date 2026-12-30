"""H-I1 (Amendment 24): does one factor per lead, learned from earlier test blocks, bring the 80 % band of the average back to 80 %? usage: calibrate_band.py label seeds
factor(lead, block) = 80 % quantile of |error of the average| / (1.2816 spread) over the honest forecasts of all earlier blocks, 14 cities together. Scored on blocks 2 and 3."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); import arnes as A, numpy as np
label, seeds = sys.argv[1], sys.argv[2].split(','); y = np.load('s5/cid_cru_temp.npz')['y'][..., None]; hour = np.arange(y.shape[1]); v3 = np.load('base/v3_visto.npy'); N = [np.load(f's8/cid_{label}_s{s}.npz') for s in seeds]
sd = np.sqrt(np.mean([q['dp']**2 for q in N], 0)); blend = (v3 + np.mean([q['m'] for q in N], 0)) / 2; half = 1.2816 * sd; ratio = np.abs(y - blend) / half; blocks = A.blocos(meses=4); factor = np.full((1, y.shape[1], 3), np.nan)
for k, (a, b) in enumerate(blocks):
    if k: factor[0, a:b] = f = np.nanquantile(ratio[:, blocks[0][0]:a - A.EMBARGO], .8, axis=(0, 1)); print('block', k + 1, 'factors for days 1-3', f.round(3))
ok = np.isfinite(ratio) & np.isfinite(factor); cover = lambda w, c=slice(None): (100 * np.nanmean(np.where(ok, np.abs(y - blend) <= w, np.nan)[c], (0, 1))).round(1); score = lambda w: np.where(ok, A.intervalo(y, blend - w, blend + w), np.nan)
for name, w in (('as the network says', half), ('with the factor', half * factor)): print(f'{name:20} coverage {cover(w)} Brazil {cover(w, slice(0, 4))} width {np.nanmean(np.where(ok, 2 * w, np.nan), (0, 1)).round(2)} interval score {np.nanmean(score(w), (0, 1)).round(3)}')
g, h = A.ganho_t(score(half), score(half * factor)), A.ganho_t(score(half), score(half * factor), cid=range(4)); print('interval score, with the factor against without:', g['ganho'], g['ic'], '| Brazil', h['ganho'], h['ic']); A.registra(f's11_band_factor_{label}_{sys.argv[2]}', all=str(g), brazil=str(h), before=str(cover(half)), after=str(cover(half * factor)))
for q in (50, 80, 90, 95): z = {50: .6745, 80: 1.2816, 90: 1.6449, 95: 1.96}[q] / 1.2816; print(f'{q} % band covers', cover(half * factor * z))
