"""The final recipe again: (1) are the nine plain columns causal? (2) weeks needed in the confirmation, with the noise of this version, for the blend and for the part that an ordinary second model does not give; (3) CRPS and real coverage; (4) best-of-K under pure noise with this version added; (5) placebo: the same blend when arms are relabelled; (6) gain by local hour in Brazil."""
import os, sys, io, contextlib, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE]
import common as C, numpy as np
warnings.simplefilter('ignore')
with contextlib.redirect_stdout(io.StringIO()): import fair_cities as FC; from fair_cities import M
from cities import E, F, y, gain, S, BR, ALL, H0
from scipy import stats
sys.path[:0] = [C.path('s11'), C.path('s8'), C.path()]
import history as H, motor2 as M2, arnes as A
out = {}; rng = np.random.default_rng(3); n = 5000; h0 = 3500; rain = np.load(f'{C.DATA}/explora_ms/P.npy', mmap_mode='r'); same = lambda a, b: ((a == b) | (np.isnan(a) & np.isnan(b))).all()
for l in range(3):
    Z, O = M2.cidades(l); Z = {k: np.array(v[:, :n], np.float64) for k, v in Z.items()}; O = np.array(O[:, :n], np.float64); P = np.asarray(rain[:, :n, l], np.float64); a = H.plain(Z, P, O[..., 2], A.LAT, A.LON, A.ELEV.astype(float), 24 * (l + 1)); Z2 = {k: v.copy() for k, v in Z.items()}; [v.__setitem__((slice(None), slice(h0 + 1, None)), v[:, h0 + 1:] * 1.7 + 3) for v in Z2.values()]; P2 = P.copy(); P2[:, h0 + 1:] = 9.; O2 = O + 5; b = H.plain(Z2, P2, O2[..., 2], A.LAT, A.LON, A.ELEV.astype(float), 24 * (l + 1)); react = int(sum(not same(a[:, h0 + 1:, k], b[:, h0 + 1:, k]) for k in range(9))); print(f'(1) day {l + 1}: plain columns at or before h0 changed by later forecasts or by any observation: {[H.PLAIN[k] for k in range(9) if not same(a[:, :h0 + 1, k], b[:, :h0 + 1, k])] or "none"}; columns that react after h0: {react} of 9')
z = np.load(C.path('s8', 'cid_raw_plain_s1.npz')); fin, sd = z['m'][:, H0:], z['dp'][:, H0:]; v3 = F['v3 x3']; F['final'] = fin; F['v3 + final'] = .5 * (v3 + fin); F['v3 + net v3 x3'] = .5 * (v3 + F['net v3 x3']); F['v3 + net fixed x3'] = .5 * (v3 + F['net fixed x3']); E.update({k: y - F[k] for k in ('final', 'v3 + final', 'v3 + net v3 x3', 'v3 + net fixed x3')})
def lrv(x): e = x - x.mean(); v = (e ** 2).sum(); return max(1., 1 + 2 * sum((1 - k / 5) * (e[k:] * e[:-k]).sum() / v for k in range(1, 5)))
def need(s, d, a, p): return next(k for k in range(3, 600) if stats.nct.sf(stats.t.ppf(1 - a, k - 1), k - 1, d / s * np.sqrt(k)) >= p)
def sim(x, d, k, a, reps=6000): W = len(x); q = -(-k // 4); s = rng.integers(0, W, (reps, q)); u = x[(s[:, :, None] + np.arange(4)) % W].reshape(reps, -1)[:, :k] + d; return float((stats.t.sf(u.mean(1) / (u.std(1, ddof=1) / np.sqrt(k)), k - 1) < a).mean())
print('\n(2) weeks for power 80/90/95 % (noncentral t, sd inflated by autocorrelation) and power at 14 and 33 weeks (blocks of 4 weeks)')
for t, a, b, ds in (('blend against v3', 'v3 x3', 'v3 + final', (2., 1.)), ('blend against v3 + ordinary network x3', 'v3 + net v3 x3', 'v3 + final', (1.7, 1., .5)), ('final alone against v3', 'v3 x3', 'final', (2., 1.))):
    for w, cs in (('14 cities', ALL), ('Brazil', BR)):
        r = gain(a, b, cs); x = r['z'] - r['z'].mean(); s = x.std(ddof=1) * np.sqrt(lrv(x))
        for d in ds: q = {nm: [need(s, d, al, p) for p in (.8, .9, .95)] for nm, al in (('two-sided 5 %', .025), ('Holm of 6', .05 / 6))}; pw = {k: sim(x, d, k, .025) for k in (14, 33)}; out[f'weeks {t} {w} {d}'] = dict(sd=x.std(ddof=1), used=s, **q, power=pw); print(f"   {t:40}{w:10} true gain {d} %: sd {x.std(ddof=1):.2f} (used {s:.2f}) | two-sided 5 %: {'/'.join(map(str, q['two-sided 5 %']))} weeks | Holm of 6: {'/'.join(map(str, q['Holm of 6']))} | power at 14 weeks {pw[14]:.2f}, at 33 weeks {pw[33]:.2f}")
print('\n(3) spread of the final recipe'); u = {'alone': (E['final'], sd), 'blend': (E['v3 + final'], sd)}
for nm, (e, s) in u.items():
    for w, cs in (('14 cities', ALL), ('Brazil', BR)): k = M.ok[cs]; q = np.abs(e[cs] / s[cs]); print(f'   {nm:6}{w:10}', 'coverage of the 50/80/95 % intervals by day', {p: [round(100 * float((q[..., l][k[..., l]] <= v).mean()), 1) for l in range(3)] for p, v in ((50, .6745), (80, 1.2816), (95, 1.96))}, 'CRPS', [round(float(np.mean(C.crps_normal(e[cs][..., l], s[cs][..., l])[k[..., l]])), 4) for l in range(3)])
print('\n(5) relabelling placebo of blend against v3 (weeks x cities, whole weeks): share of |t| over the 5 % limit'); K = M.sums(E['v3 x3'], M.ok), M.sums(E['v3 + final'], M.ok); lim = stats.t.ppf(.975, 51)
for nm, fn in (('city x week', lambda: rng.random((14, 52)) < .5), ('whole weeks', lambda: np.repeat(rng.random((1, 52)) < .5, 14, 0))):
    T, G = [], []
    for _ in range(4000): s = fn(); a, b = np.where(s, K[1], K[0]), np.where(s, K[0], K[1]); R = b.sum(1) / a.sum(1); x = (-100 * (b - R[:, None] * a) / a.sum(1, keepdims=True) * 52).mean(0); T.append(100 * (1 - R).mean() / (x.std(ddof=1) / 52 ** .5)); G.append(100 * (1 - R).mean())
    print(f'   {nm}: {np.mean(np.abs(T) > lim):.3f}, largest |gain| in 4000 draws {np.abs(G).max():.2f} %'); out['placebo ' + nm] = [float(np.mean(np.abs(T) > lim)), float(np.abs(G).max())]
print('\n(6) by local solar hour'); LON = np.array([-46.63, -43.2, -45.88, -47.06, -74.0, -118.24, -.13, 13.4, 10.75, 139.69, 121.47, 106.55, 118.8, 55.27]); loc = np.broadcast_to(((np.arange(y.shape[1])[None] + LON[:, None] / 15) % 24)[..., None], M.ok.shape)
for q in range(0, 24, 4): k = (loc >= q) & (loc < q + 4); print(f"   {q:2}-{q + 4:2} h  alone {S(gain('v3 x3', 'final', mask=k))} Brazil {S(gain('v3 x3', 'final', BR, mask=k))} | blend {S(gain('v3 x3', 'v3 + final', mask=k))} Brazil {S(gain('v3 x3', 'v3 + final', BR, mask=k))}")
g = gain('v3 x3', 'v3 + final', cityclust=True); g2 = gain('v3 x3', 'final', cityclust=True); g3 = gain('v3 + net v3 x3', 'v3 + final', cityclust=True); print(f'\n"any city" (8 groups of cities x weeks): alone {S(g2)}, blend {S(g)}, blend against v3 + ordinary network {S(g3)}'); out['any city'] = [[x['gain'], x['lo'], x['hi']] for x in (g2, g, g3)]
C.record('final_checks', out)
