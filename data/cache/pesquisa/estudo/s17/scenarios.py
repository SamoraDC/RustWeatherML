"""Where the current average (v3 + new model) stands between v3 and the measured floor, by group of cities and day. Descriptive. usage: scenarios.py seeds
Floor = p1/orc2.py (error budget of v3): slow bias known exactly and infinitely many models of the same generation. Chaos = the part of the squared error that grows with the age of the run."""
import json, os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); import arnes as A, numpy as np
seeds = sys.argv[1].split(','); y = np.load('s5/cid_cru_temp_live.npz')['y'][..., None]; late = (np.arange(y.shape[1]) >= A.hora(2025, 2, 1))[None, :, None]; base = np.load('s5/cid_cru_temp_live.npz')['an']; v3 = np.load('base/v3_visto.npy'); new = np.mean([np.load(f's8/cid_raw_live_s{s}.npz')['m'] for s in seeds], 0); mix = (v3 + new) / 2
e = {k: np.where(late & np.isfinite(v3) & np.isfinite(new), y - a, np.nan) for k, a in dict(models=base, v3=v3, new=new, average=mix).items()}; B = json.load(open('p1/orc2.json'))
for g, c in (('BR', range(4)), ('OUT', range(4, 14)), ('all', range(14))):
    c = list(c); mae = {k: np.nanmean(np.abs(v[c]), 1).mean(0) for k, v in e.items()}; mse = np.nanmean(e['v3'][c]**2, 1).mean(0); near = {t: (100 * np.nanmean(np.where(np.isfinite(e['average'][c]), np.abs(e['average'][c]) <= t, np.nan), 1).mean(0)).round(0) for t in (1, 2)}
    print(g, {k: v.round(3).tolist() for k, v in mae.items()}, 'within 1 C', near[1].tolist(), 'within 2 C', near[2].tolist())
    r = A.ganho_t(np.abs(e['v3']), np.abs(e['average']), cid=c); print('   average against v3', r['ganho'], r['ic'], 'by day', [A.ganho_t(np.abs(e['v3'])[..., [d]], np.abs(e['average'])[..., [d]], cid=c)['ganho'] for d in range(3)])
    if g in B:
        f = B[g]['floors']; left = np.array([f[f'day{d}']['gain_left_pct']['v'] for d in (1, 2, 3)]); floor = mae['v3'] * (1 - left / 100); perfect = mae['v3'] * np.array([f[f'day{d}']['perfect_model_floor']['v'] / f[f'day{d}']['now']['v'] for d in (1, 2, 3)]); chaos = [f[f'day{d}']['synoptic_growth_mse']['v'] for d in (1, 2, 3)]
        print('   floor with the weather models of today', floor.round(3).tolist(), '-> still to take from the average, %', (100 * (1 - floor / mae['average'])).round(1).tolist(), '| perfect weather model', perfect.round(3).tolist(), (100 * (1 - perfect / mae['average'])).round(1).tolist()); print('   squared error of v3', mse.round(2).tolist(), 'share that is growth of chaos, %', (100 * np.array(chaos) / mse).round(0).tolist())
print(B['local_share'] if 'local_share' in B else '')
