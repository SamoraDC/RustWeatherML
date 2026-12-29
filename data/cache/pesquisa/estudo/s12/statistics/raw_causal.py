"""Direct test of the inputs of the RAW version (the sign control cannot see them): destroy every observation newer than h0 - L and every forecast valid after h0; no input of any row at or before h0 may change. Then plant a leak (L shortened by 1 h) to prove that the test can fail."""
import os, sys, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', '..', 's8'), os.path.join(HERE, '..', '..')]; warnings.simplefilter('ignore')
import numpy as np, crua, motor2 as M2, piscina as Q, arnes as A
J = Q.info(); rng = np.random.default_rng(0); n = 6000; ix = np.sort(rng.choice(np.flatnonzero(J['usa']), 5, replace=False)); res = []
def check(name, Z, O, la, lo, L, h0, shift=0):
    X, N, m, e, y = crua.atributos_crus('temp', Z, la, lo, O, L - shift); O2 = O.copy(); O2[:, h0 - L + 1:] = np.where(np.isfinite(O2[:, h0 - L + 1:]), O2[:, h0 - L + 1:] + rng.normal(9, 4, O2[:, h0 - L + 1:].shape), 3.); X2, _, m2, *_ = crua.atributos_crus('temp', Z, la, lo, O2, L - shift); same = lambda a, b: (a == b) | (np.isnan(a) & np.isnan(b)); bad = [N[k] for k in range(len(N)) if not same(X[:, :h0 + 1, k], X2[:, :h0 + 1, k]).all()]; moved = [N[k] for k in range(len(N)) if not same(X[:, h0 + 1:, k], X2[:, h0 + 1:, k]).all()]
    Z3 = {k: np.array(v, np.float32) for k, v in Z.items()}
    for k in Z3: Z3[k][:, h0 + 1:] = Z3[k][:, h0 + 1:] * 1.3 + 2
    X3, _, m3, *_ = crua.atributos_crus('temp', Z3, la, lo, O, L - shift); bad3 = [N[k] for k in range(len(N)) if not same(X[:, :h0 + 1, k], X3[:, :h0 + 1, k]).all()]; ok = same(m[:, :h0 + 1], m2[:, :h0 + 1]).all() and same(m[:, :h0 + 1], m3[:, :h0 + 1]).all(); print(f'{name:44} L={L} h0={h0}: inputs changed by future observations {bad or "none"} | by later forecasts {bad3 or "none"} | base unchanged {ok} | inputs that do react after h0: {len(moved)}'); res.append((name, L, h0, bad, bad3, bool(ok)))
Z, O = M2.camada('explora_pool', ix); Z = {k: np.array(v[:, :n]) for k, v in Z.items()}; O = O[:, :n]; la, lo = J['lat'][ix], J['lon'][ix]
for h0 in (3001, 4507, 5210): check('pool, 5 random stations', Z, O, la, lo, 24, h0)
check('pool, PLANTED one-hour leak', Z, O, la, lo, 24, 4507, shift=1)
for l in range(3):
    Zc, Oc = M2.cidades(l); Zc = {k: np.array(v[:, :n]) for k, v in Zc.items()}; Oc = np.array(Oc[:, :n]); [check(f'14 cities, day {l + 1}', Zc, Oc, A.LAT, A.LON, 24 * (l + 1), h0) for h0 in (3001, 4999)]
# the table on disk against a fresh build, same stations
import json; d = f'{A.R}/linhas_pool/cru_temp_p3/'; s, h, y = (np.load(d + k + '.npy') for k in ('s', 'h', 'y')); XT = np.load(d + 'X.npy', mmap_mode='r'); Z, O = M2.camada('explora_pool', ix); X, N, m, e, yy = crua.atributos_crus('temp', Z, la, lo, O, 24); g = 0
for j, u in enumerate(ix): r = np.flatnonzero(s == u); a, b = np.asarray(XT[r]), X[j, h[r]]; g = max(g, np.nanmax(np.abs(np.where(np.isnan(a) & np.isnan(b), 0, a - b)))); assert (np.isnan(a) == np.isnan(b)).all()
print('table on disk against a fresh build of 5 stations, largest difference', g); allnan = [N[k] for k in range(len(N)) if not np.isfinite(np.asarray(XT[::997, k])).any()]; print('input columns that are empty in the whole pool table:', allnan)
sys.path.insert(0, HERE); import common as C; C.record('raw_causal', dict(checks=res, table_difference=g, empty_columns=allnan))
