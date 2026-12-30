"""The second part of production that the study's replica of v3 lacks: one small tree model per city on what the teacher still gets wrong (src/training/hourly.rs, same parameters). Trained on year 1, scored on year 2. How much of the blend's gain do they take?"""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cities import *
t = time.time(); D = load(); S = Models.__new__(Models); teacher = lgb.Booster(model_file=f'{CACHE}/v3like_8784.txt'); y = D['y']; W = {('obs' if k == 'y' else k): (v[:, :YEAR2, None] if k == 'y' else v[:, :YEAR2]) for k, v in D.items() if k != 'P'}
X, names, mu = A.tabela_v3(W); h = np.arange(YEAR2)[None, :, None]; r = y[:, :YEAR2, None] - mu; ok = np.isfinite(r) & (h >= 28 * 24) & (h < YEAR2 - 168) & (h % 2 == 0); X2, _, mu2 = Models.table_v3(S, D); print(f'tables {time.time() - t:.0f}s', flush=True)
P = mu2 + teacher.predict(X2.reshape(-1, X2.shape[-1]), num_threads=2).reshape(mu2.shape); add = np.zeros_like(P); par = dict(objective='regression', learning_rate=.02, num_leaves=15, min_data_in_leaf=150, lambda_l2=50., bagging_fraction=.7, bagging_freq=1, feature_fraction=.7, verbosity=-1, num_threads=2, seed=1, deterministic=True, force_row_wise=True)
for c in range(14):  # every 2nd hour, so half the leaf size of the live trainer
    x, k = X[c][ok[c]], ok[c]; rest = r[c][k] - teacher.predict(x, num_threads=2); m = lgb.train(par, lgb.Dataset(x, rest), 150); add[c] = m.predict(X2[c].reshape(-1, X2.shape[-1]), num_threads=2).reshape(P[c].shape)
q = P + add; y2 = y[:, YEAR2:, None]; e = lambda f: np.abs(y2 - f); g = A.ganho_t(e(P), e(q)); per = np.array(g['por']); print(f'students against the teacher alone, year 2: {g["ganho"]:+.2f} % {g["ic"]} per city {per.round(1).tolist()}')
first = np.array(A.ganho_t(e(P)[:, :2880], e(q)[:, :2880])['por']) > 0; q2 = P + add * first[:, None, None]; g2 = A.ganho_t(e(P)[:, 2880:], e(q2)[:, 2880:]); print(f'only where they helped in the first four months ({int(first.sum())} cities), scored on the other eight: {g2["ganho"]:+.2f} % {g2["ic"]}'); log('students', all=g['ganho'], ic=g['ic'], active=g2['ganho'], ic2=g2['ic'])
f = f'{CACHE}/city_clean.npz'
if os.path.exists(f):
    new = np.load(f)['new']
    for lab, v in (('teacher', P), ('teacher + students', q)): g = A.ganho_t(e(v), e((v + new) / 2)); print(f'blend with {lab} against it: {g["ganho"]:+.2f} % {g["ic"]}')
np.save(f'{CACHE}/v3_students.npy', q.astype(np.float32)); print(f'{time.time() - t:.0f}s cpu {time.process_time():.0f}s')
