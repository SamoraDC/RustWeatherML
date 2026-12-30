"""Loaders shared by the information map (Amendment 28). Saved forecasts only, nothing is trained here.
cities(): errors of the average of v3 and the new model (three seeds), 14 cities, Feb 2025 to Jan 2026, [city, hour, lead]
pool(year): final errors of the network with its memory at 541 stations of regions it never saw, forecasts 0-6 h old, one hour in three, [station, day, slot]; year 1 = Feb 2024 to Jan 2025, year 2 = Feb 2025 to Jan 2026"""
import glob, json, os, sys, time, warnings
sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); os.environ['NUMBA_CACHE_DIR'] = HERE + '/cache'; os.chdir(os.path.join(HERE, '..')); sys.path[:0] = [os.path.join(HERE, '..'), HERE]
import arnes as A, numpy as np
warnings.simplefilter('ignore'); T0 = time.time(); S0 = A.hora(2025, 2, 1); BR = list(range(4)); clock = lambda: f'{time.time() - T0:.0f}s'
def cities(seeds=(1, 2, 3)):
    C = np.load('s5/cid_cru_temp_live.npz'); y, an = C['y'][:, S0:], C['an'][:, S0:]; N = [np.load(f's8/cid_raw_live_s{s}.npz') for s in seeds]; v3 = np.load('base/v3_visto.npy')[:, S0:]; new = np.mean([q['m'][:, S0:] for q in N], 0); sd = np.sqrt(np.mean([q['dp'][:, S0:]**2 for q in N], 0)); return dict(y=y, an=an, v3=v3, new=new, sd=sd, mix=(v3 + new) / 2, days=y.shape[1] // 24)
def inputs_cities(): C = np.load('s5/cid_cru_temp_live.npz'); return C['X'], [str(n) for n in C['nomes']]
def pool(year):
    if year == 1: I = np.load('s14/filtering/innov.npz'); M = I['M']; e = np.where(M, I['R'] - np.nan_to_num(I['m']), np.nan) * float(I['ey']); s = I['SG'] * np.sqrt(1 + I['v']) * float(I['ey']); return dict(e=e.astype(np.float32), s=np.where(M, s, np.nan).astype(np.float32), U=I['U'], cell=I['cell'], first=0, days=e.shape[1])
    L = np.load(sorted(glob.glob('s8/p_cru_temp_*.npz'))[0]); N = np.load('s11/pool_cru_temp_plain_s1.npz'); ey = float(N['ey']); assert np.array_equal(L['U'], N['U']); M = L['M'].astype(bool) & np.isfinite(L['Y']); e = np.where(M, L['Y'] - N['P'][..., 0] * ey, np.nan); return dict(e=e.astype(np.float32), s=np.where(M, N['P'][..., 1] * ey, np.nan).astype(np.float32), raw=np.where(M, L['Y'], np.nan).astype(np.float32), U=N['U'], cell=N['cel'], first=366, days=e.shape[1])
def phase(n): return np.arange(n) % 20 % 3   # UTC hour of slot q of station i = 3 q + phase
def folds(cell, k=5, seed=3): u, i = np.unique(cell, return_inverse=True); return np.random.default_rng(seed).permutation(len(u))[i] % k
def month(first, days): import datetime as dt; return np.array([(dt.date(2024, 2, 1) + dt.timedelta(days=int(first + d))).month for d in range(days)])
def weekly(x, keep): W = x.shape[1] // 7; return np.where(keep, np.nan_to_num(x), 0.)[:, :W * 7].reshape(len(x), W, -1).sum(2)
def gain_pool(before, after, cell, keep=None):
    """paired gain of two loss arrays [station, day, slot]"""
    k = np.isfinite(before) & np.isfinite(after); k = k if keep is None else k & keep; return A.ganho_pool(weekly(before, k), weekly(after, k), cell)
def crps(e, s): return A.crps_normal(e, 0 * e, s)
def show(name, r, extra=''): print(f"{name:86} {r['ganho']:+.3f} % [{r['ic'][0]:+.3f}; {r['ic'][1]:+.3f}] p={r['p']:.1g} {extra} | {clock()}", flush=True)
def note(name, r, **k): A.registra('s18_' + name, **{q: v for q, v in r.items() if q != 'por'}, **k)
def columns(names, year):
    """inputs of the network at the pool, [station, day, slot, column]"""
    d = f'{A.R}/linhas_pool/cru_temp_p3/'; have = json.load(open(d + 'nomes.json')); s, h = np.load(d + 's.npy'), np.load(d + 'h.npy'); U = np.unique(s); at = np.full(U.max() + 1, -1); at[U] = np.arange(len(U)); lo, n = (0, 366) if year == 1 else (366, 365); r = np.flatnonzero((h >= lo * 24) & (h < (lo + n) * 24)); X = np.load(d + 'X.npy', mmap_mode='r'); j = [have.index(q) for q in names]; out = np.full((len(U), n, 8, len(j)), np.nan, np.float32)
    for q in np.array_split(r, 40): out[at[s[q]], h[q] // 24 - lo, h[q] % 24 // 3] = np.asarray(X[q[0]:q[-1] + 1])[q - q[0]][:, j]
    return out
ALL = json.load(open(f'{A.R}/linhas_pool/cru_temp_p3/nomes.json'))
