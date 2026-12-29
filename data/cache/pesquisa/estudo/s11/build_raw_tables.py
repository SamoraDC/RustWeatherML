"""Raw-input tables with history columns appended, for the pool and for the 14 cities. usage: build_raw_tables.py light|plain"""
import json, os, sys, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import arnes as A, history as H, motor2 as M2, numpy as np
warnings.simplefilter('ignore'); kind = sys.argv[1]; make, names = getattr(H, kind), getattr(H, kind.upper()); t0 = time.time()
src, dst = f'{A.R}/linhas_pool/cru_temp_p3/', f'{A.R}/linhas_pool/cru_temp_{kind}_p3/'; os.makedirs(dst, exist_ok=True)
J = json.load(open(f'{A.R}/explora_pool/pool.json')); lat, lon, elev = (np.array(J[k], float) for k in ('lat', 'lon', 'elev'))
s, h = np.load(src + 's.npy'), np.load(src + 'h.npy'); X = np.load(src + 'X.npy', mmap_mode='r'); E = np.full((len(s), len(names)), np.nan, np.float32); order = np.argsort(s, kind='stable'); start = np.searchsorted(s[order], np.arange(len(lat) + 1))
for ix in np.array_split(np.unique(s), 16):
    Z, O = M2.camada('explora_pool', ix); P = np.asarray(np.load(f'{A.R}/explora_pool/Z_P.npy', mmap_mode='r')[ix]); C = make(Z, P, O[..., 2].astype(np.float64), lat[ix], lon[ix], elev[ix], 24)
    for j, q in enumerate(ix): r = order[start[q]:start[q + 1]]; E[r] = C[j, h[r]]
print(f'pool {time.time() - t0:.0f}s', flush=True)
out = np.lib.format.open_memmap(dst + 'X.npy', 'w+', np.float32, (len(s), X.shape[1] + len(names)))
for a in range(0, len(s), 200000): out[a:a + 200000] = np.concatenate([X[a:a + 200000], E[a:a + 200000]], 1)
out.flush(); json.dump(json.load(open(src + 'nomes.json')) + names, open(dst + 'nomes.json', 'w'))
for k in ('y', 's', 'h', 'an', 'esc'):
    if not os.path.exists(dst + k + '.npy'): os.symlink(os.path.abspath(src + k + '.npy'), dst + k + '.npy')
z = dict(np.load('s5/cid_cru_temp.npz')); rain = np.load(f'{A.R}/explora_ms/P.npy'); extra = []
for l in range(3): Z, O = M2.cidades(l); extra.append(make(Z, rain[:, :, l], O[..., 2].astype(np.float64), A.LAT, A.LON, A.ELEV.astype(float), 24 * (l + 1)))
C = np.stack(extra, 2); z['X'] = np.concatenate([z['X'], C], -1); z['nomes'] = np.array(list(z['nomes']) + names); np.savez(f's5/cid_cru_temp_{kind}.npz', **z)
print(f'cities {time.time() - t0:.0f}s; missing %, percentiles 1, 50, 99 in the pool | at the cities, day 1 and day 3')
for i, n in enumerate(names): q = lambda x: f'{100 * np.isnan(x).mean():4.1f} {np.nanpercentile(x, [1, 50, 99]).round(2)}'; print(f'  {n:13} {q(E[::7, i])} | {q(C[:, 720:, 0, i])} {q(C[:, 720:, 2, i])}')
