"""Wind at held-out regions: the same rows for every model. usage: score_wind.py label seeds [label seeds ...]
Primary: mean of |error of u| and |error of v|. Also: length of the error vector, direction error where the observed wind has at least 2 m/s. Every comparison with and without the dead anemometers (Amendment 16)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, '..', 's8'), os.path.join(HERE, '..')]
import arnes as A, ma, numpy as np
a2 = A.hora(2025, 2, 1) // 24; T = np.load('s15/wind_pool.npz'); U = T['U']; flip = np.where(T['south'], -1., 1.)[:, None, None]; f = lambda k: T[k][:, a2:]; n, mean, scale = f('n'), f('mean'), f('scale'); fix = lambda V: V.real + 1j * flip * V.imag; obs = fix(mean + scale * n * f('y')); arms = {'mean of the models': fix(mean)}
for label, seeds in zip(sys.argv[1::2], sys.argv[2::2]): p = np.mean([np.load(f's15/wind_{label}_s{q}.npz')['P'] for q in seeds.split(',')], 0); arms[label] = fix(mean + scale * n * (p[..., 0] + 1j * p[..., 1]))
tab = {}
for v in 'uv':
    d = f'{A.R}/linhas_pool/explora_pool_{v}_p3/'; s, h, an, esc, y = (np.load(d + k + '.npy') for k in ('s', 'h', 'an', 'esc', 'y')); g = lambda x: ma.denso(np.zeros((len(s), 1), np.float32), x, s, h, np.unique(s), 1)[1][:, a2:]; z = np.load(f's8/p_{v}_base_s1.npz'); assert (z['U'] == U).all()
    tab[v] = dict(an=g(an), esc=g(esc), obs=g(an + esc * y), M=z['M'], cel=z['cel'], new=z['P'][..., 0] * float(z['ey']), trees=np.load(f's8/arvl1_{v}_s1.npy'))
get = lambda k: (tab['u']['an'] + tab['u']['esc'] * tab['u'][k]) + 1j * (tab['v']['an'] + tab['v']['esc'] * tab['v'][k]); arms['filter'] = tab['u']['an'] + 1j * tab['v']['an']; arms['trees'] = get('trees'); arms['scalar new model'] = get('new')
ok = f('M') & tab['u']['M'] & tab['v']['M']; gap = np.abs(obs - (tab['u']['obs'] + 1j * tab['v']['obs']))[ok]; print(f'rows {ok.sum()}, largest difference between the two sources of observed wind {gap.max():.4f} m/s')
for a in arms.values(): ok = ok & np.isfinite(a.real) & np.isfinite(a.imag)
J = json.load(open(f'{A.R}/explora_pool/pool.json')); ws = np.load(f'{A.R}/explora_pool/obs.npy', mmap_mode='r')[..., 2]; share = np.stack([np.nanmean(np.where(np.isfinite(p), p == 0, np.nan), 1) for p in (np.asarray(ws[:, :a2 * 24]), np.asarray(ws[:, a2 * 24:]))], 1); alive = ~(np.nanmax(share, 1) > .5)[U]; cel = tab['u']['cel']
L = {k: (np.abs(obs.real - a.real) + np.abs(obs.imag - a.imag)) / 2 for k, a in arms.items()}; vec = {k: np.abs(obs - a) for k, a in arms.items()}; ang = lambda z: np.degrees(np.arctan2(z.imag, z.real)); windy = ok & (np.abs(obs) >= 2); turn = {k: np.abs((ang(a) - ang(obs) + 180) % 360 - 180) for k, a in arms.items()}
for k in arms: print(f"{k:20} |u|,|v| error {L[k][ok].mean():.4f} m/s, vector {vec[k][ok].mean():.4f} m/s, direction (>= 2 m/s) {turn[k][windy].mean():.2f} degrees")
def test(a, b, loss, mask, what):
    W = ok.shape[1] // 7
    for name, q in (('all stations', np.ones(len(U), bool)), ('dead sensors out', alive)):
        g = lambda e: np.where(mask, e, 0.)[:, :W * 7].reshape(len(e), W, -1).sum(2)[q]; r = A.ganho_pool(g(loss[a]), g(loss[b]), cel[q]); print(f"{what:10} {a} -> {b} ({name}): {r['ganho']:+.2f}% {r['ic']} p={r['p']:.2g} better at {100 * r['melhoram']:.0f}% of {r['estacoes']}"); A.registra(f's15_wind_{what}_{a}_to_{b}_{name}', **r)
for label in sys.argv[1::2]:
    for rival in ('trees', 'scalar new model', *[q for q in sys.argv[1::2] if q != label and label == sys.argv[1]]): test(rival, label, L, ok, 'u and v'); test(rival, label, turn, windy, 'direction')
