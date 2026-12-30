"""Pool table with the nine physical columns appended (Amendment 14). usage: build_table.py [placebo]    writes dados/linhas_pool/explora_pool_temp_phys[_placebo]_p3"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import arnes as A, physics as F, numpy as np
placebo = len(sys.argv) > 1 and sys.argv[1] == 'placebo'; t0 = time.time(); src = f'{A.R}/linhas_pool/explora_pool_temp_p3/'; dst = f"{A.R}/linhas_pool/explora_pool_temp_phys{'_placebo' if placebo else ''}_p3/"; os.makedirs(dst, exist_ok=True)
J = json.load(open(f'{A.R}/explora_pool/pool.json')); lat, lon, elev = (np.array(J[k], float) for k in ('lat', 'lon', 'elev'))
MODELS = ['ecmwf_ifs025', 'ncep_gfs013', 'dwd_icon', 'cmc_gem_gdps', 'jma_gsm', 'meteofrance_arpege_world025', 'ecmwf_aifs025_single']
cell = np.nanmean([[np.nan if c is None or c[3] is None or c[3] < -900 else c[3] for c in json.load(open(f'{A.R}/celulas_pool/{m}.json'))['cel']] for m in MODELS], 0); cell = np.where(np.isfinite(cell), cell, elev)
s, h = np.load(src + 's.npy'), np.load(src + 'h.npy'); names = json.load(open(src + 'nomes.json')); X = np.load(src + 'X.npy', mmap_mode='r'); E = np.empty((len(s), len(F.NAMES)), np.float32); order = np.argsort(s, kind='stable'); start = np.searchsorted(s[order], np.arange(len(lat) + 1))
def fields(ix):
    g = lambda k: np.asarray(np.load(f'{A.R}/explora_pool/{k}.npy', mmap_mode='r')[ix], np.float64); mean = lambda a: np.nanmean(a, -1); U, V = g('Z_U'), g('Z_V')
    return dict(T=mean(g('Z_T')), RH=mean(np.clip(g('Z_RH')[..., :6], 1, 100)), U=mean(np.hypot(U, V)), V=None, cloud=mean(np.clip(g('Z_C')[..., :6], 0, 100)) / 100, rain=mean(np.clip(g('Z_P')[..., :6], 0, 60)), S=g('Z_SR')[..., 0], u=U[..., 2], v=V[..., 2], wind_seen=np.asarray(np.load(f'{A.R}/explora_pool/obs.npy', mmap_mode='r')[ix][..., 2], np.float64), lat=lat[ix], lon=lon[ix], elev=elev[ix], cell=cell[ix])
import warnings; warnings.simplefilter('ignore'); rng = np.random.default_rng(0)
for ix in np.array_split(np.arange(len(lat)), 16):
    C = F.columns(**fields(ix))
    if placebo:  # whole days shuffled inside blocks of 30 days, station by station
        nd = C.shape[1] // 24; D = C.reshape(len(ix), nd, 24, -1).copy()
        for j in range(len(ix)):
            p = np.concatenate([a + rng.permutation(min(30, nd - a)) for a in range(0, nd, 30)]); D[j] = D[j][p]
        C = D.reshape(C.shape)
    for j, q in enumerate(ix): r = order[start[q]:start[q + 1]]; E[r] = C[j, h[r]]
    print(f'{ix[-1] + 1} stations {time.time() - t0:.0f}s', flush=True)
out = np.lib.format.open_memmap(dst + 'X.npy', 'w+', np.float32, (len(s), X.shape[1] + E.shape[1])); [out.__setitem__(slice(a, a + 200000), np.concatenate([X[a:a + 200000], E[a:a + 200000]], 1)) for a in range(0, len(s), 200000)]; out.flush(); json.dump(names + F.NAMES, open(dst + 'nomes.json', 'w'))
for k in ('y', 's', 'h', 'an', 'esc', 'dp'):
    if not os.path.exists(dst + k + '.npy'): os.symlink(os.path.abspath(src + k + '.npy'), dst + k + '.npy')
print('columns: missing %, 1st, 50th and 99th percentile'); [print(f'  {n:10} {100 * np.isnan(E[:, i]).mean():5.1f} {np.nanpercentile(E[::7, i], [1, 50, 99]).round(3)}') for i, n in enumerate(F.NAMES)]
