"""(d) the fair two-stage rival, filter table: network trained WITHOUT memory (saved, frozen); directions = constant + 54 standardised inputs [+ 32 principal components of its last hidden layer]; full prior covariance of the
station coefficients by EM on CROSS-FITTED residuals of the training stations (year 1); noise scale and half-life on the same stations. usage: s06_fair_two_stage.py lin|hid folds"""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib import *; import ridge as Rg; from net import Net
mode, which = sys.argv[1], [int(c) for c in sys.argv[2]]; m = meta('filt'); ey = m['ey']; Z = arr('Z', 'filt', True); z = np.load(f'{OUT}/net_nomem_oof.npz'); f, s = z['f'], z['s']; M = arr('M', 'filt'); r = np.where(M, arr('Y', 'filt') / ey - f, np.nan); W0 = np.where(M, 1 / s ** 2, 0).astype(np.float32); R = np.nan_to_num(r).astype(np.float32); B = arr('B', 'filt')[:, DAY2:]; t = time.time()
two = B + np.load(f'{ROOT}/s8/abl_temp_duas_s1.npz')['duas'][..., 0] * ey; ma_ = saved('base', 'filt'); nomem = saved('sem_aprendiz', 'filt'); path = f'{OUT}/d_two_stage_{mode}.npz'; old = np.load(path) if os.path.exists(path) else None; U = old['U'] if old is not None else np.full(r.shape, np.nan, np.float32); V = old['V'] if old is not None else U.copy()
for k in which:
    tr, te = m['folds'][k]; net = Net('filt', 'sem_aprendiz', k)
    if mode == 'hid':
        a = net.body(np.asarray(Z[tr[::9]][:, 20:LIM:7]))[0].reshape(-1, 64); mu = a.mean(0); w, Q = np.linalg.eigh(np.cov((a - mu).T)); Q = Q[:, ::-1][:, :32] / np.sqrt(w[::-1][:32]) ; print('  hidden layer: share of variance in 32 components', round(float(w[::-1][:32].sum() / w.sum()), 4))
    def F(j, days=None):
        x = np.asarray(Z[j][:, :days] if days else Z[j]); L = [np.ones((*x.shape[:3], 1), np.float32), x]
        if mode == 'hid': L.append(((net.body(x)[0] - mu) @ Q).astype(np.float32))
        return np.concatenate(L, -1)
    G, c, n, rr = Rg.stats(lambda j: F(tr[j], LIM), R[tr][:, :LIM], W0[tr][:, :LIM], 14, LIM, chunk=34); sub = tr[::5]; q0 = M[sub][:, 60:LIM].sum((1, 2)); best = None; S0 = None; print(f'  fold {k} sums {time.time() - t:.0f}s', flush=True)
    for ka in (.2, .1, .05):
        S0 = Rg.eb(G, c, ka, it=40 if S0 is None else 25, S0=S0); T = np.linalg.cholesky(S0 + 1e-9 * np.eye(len(S0))).astype(np.float32)
        for h in (90., 200., 400.):
            P = Rg.online(lambda j: F(sub[j], LIM) @ T, R[sub][:, :LIM], ka * W0[sub][:, :LIM], np.ones(len(T)), h, start=60, chunk=34); v = float(np.mean(np.where(M[sub][:, 60:LIM], np.abs(r[sub][:, 60:LIM] - P[:, 60:]), 0).sum((1, 2)) / q0))
            if best is None or v < best[0]: best = (v, ka, h, T)
        print(f'   kappa {ka}: best so far {best[:3]} {time.time() - t:.0f}s', flush=True)
    v, ka, h, T = best; u, lv = Rg.online(lambda j: F(te[j]) @ T, R[te], ka * W0[te], np.ones(len(T)), h, lev=True, chunk=34); U[te] = u; V[te] = lv; np.savez(path, U=U, V=V); new = B + (f + U)[:, DAY2:] * ey
    for n_, a, b in (('no-memory net -> fair two-stage', nomem, new), ('published two-stage -> fair two-stage', two, new), ('fair two-stage -> MA (end to end)', new, ma_)): log(script='s06', mode=mode, fold=k, name=n_, kappa=ka, half=h, **cmp(a, b, f'  fold {k} {mode}: {n_}', folds=[k]))
done = [k for k, (tr, te) in enumerate(m['folds']) if np.isfinite(U[te[0], 400:]).any()]; new = B + (f + U)[:, DAY2:] * ey; print('folds done', done)
for n_, a, b in (('no-memory net -> fair two-stage', nomem, new), ('published two-stage -> fair two-stage', two, new), ('fair two-stage -> MA (end to end)', new, ma_), ('trees L1 (3) -> fair two-stage', trees_filter(), new)): log(script='s06', mode=mode, folds=done, name=n_, **cmp(a, b, f'{mode} all done folds: {n_}', folds=done))
