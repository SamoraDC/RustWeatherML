"""Check 4 (last). Year 1, regions never seen.
A  Known positive: the nine plain and the eight light history columns gave +0.41 % and +0.30 % when the raw network was trained with them. How much of that does the linear add-on of check 2 see in the error of the network WITHOUT them?
B  Non-linear ceiling: boosted trees on the leftover error, with regime columns only and with regime + candidate columns.
C  Memory of the last hours. The live job adds the newest measured error times a factor that depends on the hours elapsed only. Should the factor depend on the state of the surface layer (calm night, sunrise, wind, cloud)? And yesterday's error at the same hour: does it return only when the weather is alike?
D  Is the forecast spread right in every state of the surface layer?
DRY=1: the errors are replaced by artificial ones (test of the program, not a look at the data)."""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import common as C, fields, numpy as np, lightgbm as lgb, torch, warnings; warnings.simplefilter('ignore')
A, F1 = C.A, fields.F; t0 = time.time(); DRY = os.environ.get('DRY') == '1'; PARTS, TREES = os.environ.get('PARTS', 'ABCD'), int(os.environ.get('TREES', 60)); rng = np.random.default_rng(3); stamp = lambda: f'{time.time() - t0:.0f}s, processor {time.process_time():.0f}s'
r, sd, M, e, H, U, F, cell = C.leftovers('plain'); n = len(U); ix = np.arange(n); fmt = lambda q: f"{q['ganho']:+.3f} [{q['ic'][0]:+.3f};{q['ic'][1]:+.3f}] better at {100 * q['melhoram']:.0f}%"
def artificial(M, step):
    """noise with a memory of about three hours"""
    z = rng.normal(size=(len(M), M[0].size)).astype(np.float32); a = np.exp(-step / 3.); [z.__setitem__((slice(None), t), a * z[:, t - 1] + np.sqrt(1 - a * a) * z[:, t]) for t in range(1, z.shape[1])]; return np.where(M, z.reshape(M.shape), 0).astype(np.float32)
if DRY: r = artificial(M, 3)
# ---------- A
def table_columns(name, a, b):
    d = f'{C.R}/linhas_pool/{name}/'; h, s = np.load(d + 'h.npy'), np.load(d + 's.npy'); i = np.flatnonzero(h < C.N1); X = np.asarray(np.load(d + 'X.npy', mmap_mode='r')[i][:, a:b]); m = np.full(int(U.max()) + 1, -1); m[U] = ix; o = np.full((n, C.ND, 8, b - a), np.nan, np.float32); o[m[s[i]], h[i] // 24, (h[i] % 24) // 3] = X; return o
f = f'{C.HERE}/leftovers_rawbase.npz'
if not os.path.exists(f):
    Z, Y, M0, ey, _, U0, H0 = C.table('cru_temp_p3'); assert (U0 == U).all() and (H0 == H).all(); m, s = np.zeros_like(Y), np.ones_like(Y); new = dict(ltx='log_slow', lka='log_kappa', sai='out')
    for k in range(5):
        st = {'.'.join([new.get(a.split('.')[0], a.split('.')[0])] + a.split('.')[1:]): b.numpy() for a, b in torch.load(f'{C.EST}/s8/m_cru_temp_base_s1_k{k}.pt', map_location='cpu', weights_only=False)['est'].items()}
        for i in np.array_split(F[k][1], 4): m[i], s[i] = C.forward(st, Z[i], Y[i], M0[i])
    np.savez(f, r=((Y - m) * ey * M0).astype(np.float32), sd=(s * ey).astype(np.float32)); del Z, Y, m, s
z = np.load(f); r0, sd0 = z['r'], z['sd']; r0 = artificial(M, 3) if DRY else r0; ok = M.copy(); ok[:, :28] = False
plain, light = table_columns('cru_temp_plain_p3', 50, 59), table_columns('cru_temp_light_p3', 50, 58); cut = lambda a: [a[..., k] for k in range(a.shape[-1])]
if not DRY: print(f'A  MAE without history columns {np.abs(r0)[ok].mean():.4f}, network with the plain ones {np.abs(r)[ok].mean():.4f}; network gain on this year {fmt(A.ganho_pool(C.weeks(np.abs(r0), M), C.weeks(np.abs(r), M), cell))}  ({stamp()})', flush=True)
if 'A' in PARTS: C.say('A nine plain columns, linear', C.addon(cut(plain), r0, sd0, M, F, cell)); C.say('A eight light columns, linear', C.addon(cut(light), r0, sd0, M, F, cell))
# ---------- B
D = fields.load(U, ('T', 'S', 'N', 'P', 'u', 'RH')); at = lambda x: C.at(x, ix, H); se = D['se']; RH = np.nanmean(D['RHm'], -1); regime = np.stack([at(x) for x in (se, np.roll(se, 3, 1), D['S'], D['N'], D['W'], D['P'], D['T'], RH)], -1)
z = np.load(f'{C.HERE}/columns2.npz'); fresh = np.concatenate([z[k] for k in z.files if 'light' not in k], -1); print(f'B  {fresh.shape[-1]} candidate columns ({stamp()})', flush=True)
def trees(cols, y, s):
    X = np.concatenate(cols, -1).reshape(-1, sum(c.shape[-1] for c in cols)); p = np.zeros(y.size, np.float32); w = (1 / s**2).ravel(); yy = y.ravel()
    for k, (tr, te) in enumerate(F):
        q = np.zeros((n, 1, 1), bool); q[tr] = True; i = np.flatnonzero((M & q).ravel()); i = np.sort(np.random.default_rng(k).choice(i, len(i) // 4, replace=False)); b = lgb.train(dict(objective='regression', learning_rate=.08, num_leaves=31, min_data_in_leaf=1500, lambda_l2=50., max_bin=63, feature_fraction=.7, num_threads=2, verbosity=-1, seed=1), lgb.Dataset(X[i], yy[i], weight=w[i]), TREES); q[:] = False; q[te] = True; j = np.flatnonzero((M & q).ravel()); p[j] = b.predict(X[j], num_threads=2)
    return p.reshape(y.shape)
W = lambda y, p=0.: C.weeks(np.abs(y - p), M)
for label, y, s, extra in () if 'B' not in PARTS else (('known: nine plain columns, error of the network without them', r0, sd0, plain), ('new: all candidates, error of the network with the plain ones', r, sd, fresh)):
    a, b = W(y, trees([regime], y, s)), W(y, trees([regime, extra], y, s)); print(f'B  {label}: regime only {fmt(A.ganho_pool(W(y), a, cell))} | regime + columns {fmt(A.ganho_pool(W(y), b, cell))} | columns over regime {fmt(A.ganho_pool(a, b, cell))}  ({stamp()})', flush=True)
del plain, light, fresh, regime
# ---------- C
def carry(y, s, good, lag, states, folds, cells):
    """slope of the error now on the error `lag` rows ago = sum c_j state_j, c from the other regions. y, good [n,T]; returns gain of the constant slope, gain of the state-dependent one over it, constant slope"""
    old = np.zeros_like(y); old[:, lag:] = y[:, :-lag]; both = good.copy(); both[:, :lag] = False; both[:, lag:] &= good[:, :-lag]; w = both / s**2; p1, p2 = np.zeros_like(y), np.zeros_like(y); X = np.stack([old * g for g in states], -1).astype(np.float32); K = X.shape[-1]; XtX = np.stack([(x * v[:, None]).T @ x for x, v in zip(X, w)]).astype(float); Xty = np.stack([(x * v[:, None]).T @ t for x, v, t in zip(X, w, y)]).astype(float); one = (w * old * old).sum(1), (w * old * y).sum(1); cs = []
    for tr, te in folds: c0 = one[1][tr].sum() / one[0][tr].sum(); c = np.linalg.solve(XtX[tr].sum(0) + 30 * np.eye(K), Xty[tr].sum(0)); p1[te] = c0 * old[te]; p2[te] = X[te] @ c.astype(np.float32); cs.append(c0)
    m = both.reshape(len(y), C.ND, -1); v = lambda p: C.weeks(np.abs(y - p).reshape(m.shape), m); return A.ganho_pool(v(0.), v(p1), cells), A.ganho_pool(v(p1), v(p2), cells), np.mean(cs), old, both
def path(x, hours, H): c = np.concatenate([np.zeros((len(x), 1)), np.cumsum(x, 1, dtype=float)], 1); i = np.arange(len(x))[:, None]; b = H + 1; return ((c[i, b] - c[i, np.maximum(b - hours, 0)]) / hours).astype(np.float32)
def study(y, s, good, H, D, night, folds, cells, lags, step):
    for lag in lags:
        k = lag * step; nt = path(night, k + 1, H); now = np.take_along_axis(night, H, 1) > 0; w, c, p = path(D['W'], k, H), path(D['N'], k, H), path(D['P'], k, H); q = dict(night=nt > .999, day=nt < .001); q['sunrise'] = ~q['night'] & ~q['day'] & ~now; q['sunset'] = ~q['night'] & ~q['day'] & now; g = [q[a].astype(np.float32) for a in q]; u, v = (w - 3) / 3, 2 * c - 1; g += [u, v, g[0] * u, g[0] * v, (p > .3).astype(np.float32)]
        a, b, slope, old, both = carry(y, s, good, lag, g, folds, cells); sl = lambda m: f'{(old * y)[both & m].sum() / (old**2)[both & m].sum():.2f} ({100 * (both & m).sum() / both.sum():.0f} %)'
        print(f"C  {k:2} h: one factor {slope:.2f}, gain {fmt(a)} | state-dependent over it {fmt(b)}\n      factor: night calm clear {sl(q['night'] & (w < 2) & (c < .3))}, night windy {sl(q['night'] & (w >= 3))}, night cloudy calm {sl(q['night'] & (w < 2) & (c >= .7))}, over sunrise {sl(q['sunrise'])}, day clear {sl(q['day'] & (c < .3))}, day cloudy {sl(q['day'] & (c >= .7))}, over sunset {sl(q['sunset'])}, rain {sl(p > .3)}", flush=True)
night = (se < 0).astype(np.float32); y, s, good, Hf = (x.reshape(n, -1) for x in (r, sd, ok, H)); ('C' in PARTS) and study(y, s, good, Hf, D, night, F, cell, (1, 2, 3, 4), 3)
# yesterday, same hour
i = ix[:, None]; now = lambda x: x[i, Hf]; ago = lambda x: x[i, np.maximum(Hf - 24, 0)]; nn = now(night); alike = ((now(D['W']) < 2) & (ago(D['W']) < 2) & (now(D['N']) < .3) & (ago(D['N']) < .3)); sunny = (nn == 0) & (now(D['N']) < .3) & (ago(D['N']) < .3); wet = path(D['P'], 24, Hf) * 24 > 5
g = [np.ones_like(y), nn, nn * alike, sunny.astype(np.float32), np.abs(now(D['N']) - ago(D['N'])), np.abs(now(D['W']) - ago(D['W'])) / 3, wet.astype(np.float32), np.abs(now(D['T']) - ago(D['T'])) / 5]
a, b, slope, old, both = carry(y, s, good, 8, g, F, cell); sl = lambda m: f'{(old * y)[both & m].sum() / (old**2)[both & m].sum():.3f} ({100 * (both & m).sum() / both.sum():.0f} %)'
print(f"C  yesterday, same hour: one factor {slope:.3f}, gain {fmt(a)} | state-dependent over it {fmt(b)}\n      factor: both nights calm and clear {sl((nn > 0) & alike)}, other nights {sl((nn > 0) & ~alike)}, both days sunny {sl(sunny)}, other days {sl((nn == 0) & ~sunny)}, more than 5 mm in between {sl(wet)}, change of 24 h above 5 C {sl(np.abs(now(D['T']) - ago(D['T'])) > 5)}   ({stamp()})", flush=True)
# ---------- D  is the spread right in every state of the surface layer, and could the candidate columns set it better?
from scipy.special import erf
def crps(y, s): z = y / s; return s * (z * erf(z / np.sqrt(2)) + 2 * np.exp(-z * z / 2) / np.sqrt(2 * np.pi) - 1 / np.sqrt(np.pi))
rr = artificial(M, 3) * sd if DRY else r; zz = rr / sd; T_, Td_ = at(D['T']), at(RH); S_, W_, N_, P_, sun_ = (at(x) for x in (D['S'], D['W'], D['N'], D['P'], se)); nt = sun_ < 0; rain24 = at(np.concatenate([np.zeros((n, 1)), np.cumsum(D['P'], 1, dtype=float)], 1)[:, 1:] - np.concatenate([np.zeros((n, 24)), np.cumsum(D['P'], 1, dtype=float)], 1)[:, :C.N1])
for name, q in (('all', np.ones_like(M)), ('night clear calm', nt & (N_ < .3) & (W_ < 2)), ('night near saturation, calm', nt & (Td_ > 95) & (W_ < 2)), ('night windy', nt & (W_ >= 4)), ('day clear', ~nt & (N_ < .3)), ('day after 5 mm or more in 24 h, sun', (S_ > 300) & (rain24 > 5)), ('rain falling', P_ > .3), ('3 h after sunrise', ~nt & (at(np.roll(se, 3, 1)) < 0)), ('3 h after sunset', nt & (at(np.roll(se, 3, 1)) > 0))): m = ok & q; print(f"D  {name:36} {100 * m.sum() / ok.sum():5.1f} % of rows, 80 % interval covers {100 * (np.abs(zz[m]) < 1.2816).mean():.1f} %, spread of the error over the forecast spread {np.sqrt((zz[m]**2).mean()):.2f}", flush=True)
regime = np.stack([sun_, at(np.roll(se, 3, 1)), S_, N_, W_, P_, T_, Td_], -1); z = np.load(f'{C.HERE}/columns2.npz'); fresh = np.concatenate([z[k] for k in z.files if 'light' not in k], -1); V = lambda p: C.weeks(crps(rr, sd * np.sqrt(np.clip(p, .3, 3))), M); target = np.minimum(zz**2, 12.).astype(np.float32); one = np.ones_like(sd); a, b = trees([regime], target, one), trees([regime, fresh], target, one)
print(f'D  spread set again by trees, CRPS: regime only {fmt(A.ganho_pool(V(one), V(a), cell))} | regime + candidates {fmt(A.ganho_pool(V(one), V(b), cell))} | candidates over regime {fmt(A.ganho_pool(V(a), V(b), cell))}  ({stamp()})', flush=True)
# hourly at the 37 points
import json
J = json.load(open(f'{C.R}/explora/pontos.json')); lat, lon = np.array(J['lat'], float), np.array(J['lon'], float); g7 = lambda k: np.asarray(np.load(f'{C.R}/explora/{k}.npy', mmap_mode='r')[:, :C.N1], np.float32); z = np.load(f'{C.HERE}/points37.npz'); r3, s3, m3 = z['r'], z['sd'], z['M'].copy(); m3[:, :28] = False; r3 = artificial(m3, 1) if DRY else r3
c = np.clip(np.nan_to_num(np.nanmean(np.clip(g7('Z_C')[..., 1:3], 0, 100), -1), nan=50.) / 100, 0, 1); D3 = dict(N=c, W=np.nan_to_num(np.hypot(g7('Z_U')[..., 2], g7('Z_V')[..., 2]), nan=3.), P=np.nan_to_num(np.nanmean(np.clip(g7('Z_P')[..., :6], 0, 60), -1))); n3 = (F1.sun(C.N1, lat, lon) < 0).astype(np.float32)
ce = (np.floor((lat + 90) / 8).astype(int) * 100 + np.floor((lon + 180) / 8).astype(int)); ce[(lat < -22) & (lat > -24.5) & (lon > -48) & (lon < -42)] = 1; u, inv = np.unique(ce, return_inverse=True); F3 = [(np.flatnonzero(inv % 6 != k), np.flatnonzero(inv % 6 == k)) for k in range(6)]; H3 = np.broadcast_to(np.arange(C.N1)[None], (37, C.N1))
print('C  hourly, 37 points'); ('C' in PARTS) and study(r3.reshape(37, -1), s3.reshape(37, -1), m3.reshape(37, -1), H3, D3, n3, F3, ce, (1, 2, 3, 4, 6, 9), 1); print(f'total {stamp()}')
