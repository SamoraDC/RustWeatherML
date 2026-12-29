"""C6. (A) the saved negative controls rescored with own code; (B) what can the 'random sign per station-day' control detect? Planted leaks: memory that ends on day D-1 or on day D instead of D-2, and the answer itself among the inputs; (C) the same planted leaks on the real target, to see how much they would inflate the score."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, memory_np as N, numpy as np
m = C.meta(); ok, cell = m['ok'], m['cell']; out = {}; z = np.load(C.path('s8', 'controles_temp_s1.npz')); ey = float(np.load(C.path('s8', 'p_temp_base_s1.npz'))['ey']); filt, sem, ma = C.load('filter'), C.load('nomem_s1'), C.load('ma_s1')
def rec(n, r): out[n] = {k: v for k, v in r.items() if k not in ('gi', 'keep')}; print(f'{n:78} {C.show(r)}')
print('(A) saved controls, own code'); rec('no memory -> memory of ANOTHER held-out station', C.paired_pool(sem, filt - z['outra'] * ey, ok, cell)); rec('no memory -> memory frozen at the end of year 1', C.paired_pool(sem, filt - z['congelada'] * ey, ok, cell)); rec('frozen memory -> live memory', C.paired_pool(filt - z['congelada'] * ey, ma, ok, cell))
Ye, Me = z['Ye'], z['Me'] > 0; rec('REGISTERED control (c): target shuffled between days of a month, zero -> model', C.paired_pool(Ye * ey, (Ye - z['embaralha']) * ey, Me, cell))
# is (c) a true null? a plain running mean of the shuffled target (days <= D-2, same slot) also 'gains', because the monthly mean survives the shuffle
q = np.zeros(Ye.shape); s = np.zeros((541, 8)); n = np.zeros((541, 8)); g = .5 ** (1 / 20)
for d in range(365):
    if d >= 2: s = g * s + np.where(Me[:, d - 2], Ye[:, d - 2], 0); n = g * n + Me[:, d - 2]
    q[:, d] = (s + 0) / (n + 12)
warm = Me.copy(); warm[:, :28] = False; rec('   same data, a plain shrunk running mean instead of the model', C.paired_pool(Ye * ey, (Ye - q) * ey, warm, cell))
print('\n(B, C) planted leaks, 120 random held-out stations, own memory code with the saved directions'); T = np.load(C.CACHE + '/trunk_filter.npz'); rng = np.random.default_rng(4); i = np.sort(rng.choice(541, 120, replace=False)); Y, M, f, sg, phi, fold = (T[k][i] if k != 'fold' else T[k][i] for k in ('Y', 'M', 'f', 'sg', 'phi', 'fold')); rate, kappa = T['rate'][fold].mean(), T['kappa'][fold].mean(); Y, f, sg = (a.astype(np.float64) for a in (Y, f, sg)); okm = M[:, 366:] > 0
def pair(ea, eb): return C.paired_pool(ea[:, 366:] * ey, eb[:, 366:] * ey, okm, cell[i])
sign = np.random.default_rng(101).choice([-1., 1.], (120, 731, 1)); Ys = Y * sign; zero = np.zeros_like(Y); t = time.time(); base = N.memory(f, phi, sg, Y, M, rate, kappa, 2)
for delay, name in ((2, 'days <= D-2 (the rule)'), (1, 'days <= D-1 (LEAK of one day)'), (0, 'days <= D (LEAK of the answer)')):
    best = min(((np.abs(Ys - p)[:, 60:359][M[:, 60:359] > 0].mean(), c, p) for c in (.003, .01, .03, .1, .3, 1.) for p in [N.memory(zero, phi, sg, Ys, M, rate, kappa * c, delay)]), key=lambda x: x[0]); rec(f'random signs, memory {name}, zero -> memory (strength x{best[1]} chosen on year 1)', pair(Ys, Ys - best[2])); real = base if delay == 2 else N.memory(f, phi, sg, Y, M, rate, kappa, delay); rec(f'real target,  memory {name}, gain over the rule', pair(Y - base, Y - real)) if delay != 2 else None; print(f'   {time.time() - t:.0f}s', flush=True)
import lightgbm as lgb
print('\n(B) the answer itself among the inputs (trees, 60,000 rows of year 1 -> 60,000 rows of year 2)'); r1, r2 = (np.argwhere(M[:, a:b] > 0) + [0, a, 0] for a, b in ((14, 359), (366, 731))); r1, r2 = (r[rng.choice(len(r), 60000, replace=False)] for r in (r1, r2)); X = lambda r, leak: np.column_stack([phi[r[:, 0], r[:, 1], r[:, 2]][:, :12]] + ([Y[r[:, 0], r[:, 1], r[:, 2]]] if leak else []))
for leak in (False, True):
    for nm, target in (('real target', Y), ('random signs', Ys)): a, b = (target[r[:, 0], r[:, 1], r[:, 2]] for r in (r1, r2)); h = lgb.train(dict(objective='regression_l1', num_leaves=31, learning_rate=.1, min_data_in_leaf=200, verbosity=-1, num_threads=2, seed=1), lgb.Dataset(X(r1, leak), a), 150); g_ = 100 * (1 - np.abs(b - h.predict(X(r2, leak), num_threads=2)).mean() / np.abs(b).mean()); out[f'inputs leak={leak} {nm}'] = g_; print(f"   inputs {'WITH the answer' if leak else 'without leak   '}  {nm:13} gain over zero {g_:+.2f} %")
C.record('control_power', out)
