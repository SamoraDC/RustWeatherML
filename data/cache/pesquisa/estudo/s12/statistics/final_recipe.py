"""The recipe that is meant for the confirmation (raw inputs + nine plain columns, lead known, cities in training, 1800 steps, exact variance; seed 1, s8/cid_raw_plain_s1.npz): (1) own reproduction from the saved networks with a memory of days <= D-l-2; (2) scored like C4 with own code, against v3, against ordinary second models and against the first RAW version."""
import os, sys, io, contextlib, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, memory_np as N, numpy as np, torch
with contextlib.redirect_stdout(io.StringIO()): import fair_cities as FC; from fair_cities import M
from cities import E, F, y, gain, S, BR, ALL, H0
from scipy import stats
t = time.time(); z = np.load(C.path('s8', 'cid_raw_plain_s1.npz')); saved = z['m']; out = {}
if 'score' not in sys.argv:
    c = np.load(C.path('s5', 'cid_cru_temp_plain.npz')); names = list(c['nomes']); r0 = (c['y'][..., None] - c['an']) / c['esc']; ok = np.isfinite(r0); P = np.full(saved.shape, np.nan); edge = [8784, 11664, 14592, 17544]
    for j, (a, b) in enumerate(zip(edge, edge[1:])):
        e = torch.load(C.path('s11', f'lead_raw_plain_s1_b{j}.pt'), map_location='cpu', weights_only=False); w = {k.replace('out.', 'sai.'): x.numpy().astype(np.float64) for k, x in e['state'].items()}; X = np.nan_to_num(np.clip((c['X'][:, :b][..., [names.index(n) for n in e['names']]] - e['me']) / e['dp'], -5, 5)).astype(np.float64); ey = float(e['ey']); n = b // 24
        for l in range(3): x = X[:, :, l].reshape(14, n, 24, -1); f, ph, sg = N.trunk(w, np.concatenate([x, np.full_like(x[..., :1], (l + 1) / 2)], -1)); Y = np.nan_to_num(r0[:, :b, l] / ey).reshape(14, n, 24); K = ok[:, :b, l].reshape(14, n, 24).astype(float); m = N.memory(f, ph, sg, Y, K, np.exp(w['log_slow']), np.exp(w['log_kappa']), l + 2, step=1 / 3).reshape(14, -1); P[:, a:b, l] = (c['an'][:, :b, l] + c['esc'][:, :b, l] * ey * m)[:, a:b]
        print(f'block {j}: half-life {np.log(2) / np.exp(w["log_slow"]):.0f} d, kappa {np.exp(w["log_kappa"]):.2f}, {time.time() - t:.0f}s', flush=True)
    k = np.isfinite(saved) & np.isfinite(P); k[:, :H0] = False; out['max_difference'] = float(np.abs(saved - P)[k].max()); print('largest difference between own and saved forecast, C:', out['max_difference'], 'rows', int(k.sum()))
v3 = F['v3 x3']; A = {'final': saved[:, H0:], 'v3 + final': .5 * (v3 + saved[:, H0:])}
for k in ('net fixed s1', 'net fixed s2', 'net fixed s3', 'net fixed x3', 'net v3 s1', 'net v3 x3'): A['v3 + ' + k] = .5 * (v3 + F[k])
F.update(A); E.update({k: y - v for k, v in A.items()}); lead = np.zeros(M.ok.shape, int) + np.arange(3); print('rows', int(M.ok.sum()), 'missing in the new file', int((M.ok & ~np.isfinite(E['final'])).sum()))
def row(a, b, **k): r, h = gain(a, b, **k), gain(a, b, BR, **k); sq = {**k, 'loss': np.square, 'power': .5}; r2, h2 = gain(a, b, **sq), gain(a, b, BR, **sq); out[f'{a} -> {b}' + (str(sorted(k)) if k else '')] = {q: [x['gain'], x['lo'], x['hi'], x['p']] for q, x in (('all', r), ('brazil', h), ('rmse', r2), ('rmse_br', h2))}; print(f"{a + ' -> ' + b:38} MAE all {S(r)} Brazil {S(h)} | RMSE all {S(r2)} Brazil {S(h2)}", flush=True); return r, h
print('MAE by day, final:', np.nanmean(np.where(M.ok, np.abs(E['final']), np.nan), (0, 1)).round(4), 'Brazil', np.nanmean(np.where(M.ok[:4], np.abs(E['final'][:4]), np.nan), (0, 1)).round(4)); row('v3 x3', 'final'); [row(f'v3 s{k}', 'final') for k in (1, 2, 3)]; row('raw seen', 'final'); r, h = row('v3 x3', 'v3 + final'); row('v3 + raw', 'v3 + final')
print('-- the part that belongs to the new model'); [row('v3 + ' + k, 'v3 + final') for k in ('net fixed s1', 'net fixed s2', 'net fixed s3', 'net fixed x3', 'net v3 s1', 'net v3 x3')]; row('four old models', 'v3 + final'); row('net fixed x3', 'final'); row('net v3 x3', 'final')
print('-- by day'); [print(f"   day {l + 1}: alone {S(gain('v3 x3', 'final', mask=lead == l))} Brazil {S(gain('v3 x3', 'final', BR, mask=lead == l))} | blend {S(gain('v3 x3', 'v3 + final', mask=lead == l))} Brazil {S(gain('v3 x3', 'v3 + final', BR, mask=lead == l))} | blend against v3 + ordinary network x3 {S(gain('v3 + net v3 x3', 'v3 + final', mask=lead == l))} Brazil {S(gain('v3 + net v3 x3', 'v3 + final', BR, mask=lead == l))}") for l in range(3)]
print('-- 4-week blocks'); print('   alone', S(gain('v3 x3', 'final', days=28)), 'Brazil', S(gain('v3 x3', 'final', BR, days=28)), '| blend', S(gain('v3 x3', 'v3 + final', days=28)), 'Brazil', S(gain('v3 x3', 'v3 + final', BR, days=28)), '| blend against v3 + ordinary x3', S(gain('v3 + net v3 x3', 'v3 + final', days=28)), 'Brazil', S(gain('v3 + net v3 x3', 'v3 + final', BR, days=28)))
mon = np.repeat(C.month_of_day(), 24)[None, :, None] * np.ones(M.ok.shape, int); dry = (mon >= 2) & (mon <= 9); print('-- Feb-Sep: alone', S(gain('v3 x3', 'final', mask=dry)), 'Brazil', S(gain('v3 x3', 'final', BR, mask=dry)), '| Oct-Jan: alone', S(gain('v3 x3', 'final', mask=~dry)), 'Brazil', S(gain('v3 x3', 'final', BR, mask=~dry)))
def city(a, b):
    p = {}
    for c in range(14): q = gain(a, b, np.array([c])); p[c] = (q['gain'], q['lo'], q['hi'], 2 * min(q['p'], 1 - q['p']))
    o = sorted(p, key=lambda c: p[c][3]); run = 0.; holm = {}
    for i, c in enumerate(o): run = max(run, (14 - i) * p[c][3]); holm[c] = run
    print('   ' + '; '.join(f"{C.CITIES[c]} {p[c][0]:+.2f}{'*' if holm[c] < .05 else ''}" for c in range(14))); out[f'cities {a} -> {b}'] = {C.CITIES[c]: [*p[c], holm[c]] for c in p}
print('-- by city (* = significant after Holm over 14, two-sided): alone, blend, blend against v3 + ordinary network x3'); city('v3 x3', 'final'); city('v3 x3', 'v3 + final'); city('v3 + net v3 x3', 'v3 + final')
for nm, a, b in (('blend', 'v3 x3', 'v3 + final'), ('specific part', 'v3 + net v3 x3', 'v3 + final')):
    for w, cs in (('all', ALL), ('Brazil', BR)): x = gain(a, b, cs)['z']; print(f"   weekly sd of the {nm}, {w}: {x.std(ddof=1):.2f}")
C.record('final_recipe', out)
