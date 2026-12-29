"""Are the saved pool forecasts what the model definition gives, with a memory that ends on day D-2? RAW and filter version, all 541 stations, seed 1."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, memory_np as N, numpy as np
v = sys.argv[1]; t = time.time(); Z, Y, M, ey, U, names = N.table(v); fo = N.folds(U); print(v, Z.shape, f'ey {ey:.6f}', len(names), f'{time.time() - t:.0f}s', flush=True); tag = 'cru_temp' if v == 'raw' else 'temp'; P = np.load(C.path('s8', f'p_{tag}_base_s1.npz'))['P']; ok = C.meta()['ok']; keep = {k: np.zeros(Y.shape, np.float32) for k in ('f', 'sg')}; PH = np.zeros((*Y.shape, 32), np.float32); par = {}
for k in range(5):
    i = np.flatnonzero(fo == k); w = N.weights(f'm_{tag}_base_s1_k{k}.pt'); f, ph, sg = N.trunk(w, Z[i].astype(np.float64)); rate, kappa = np.exp(w['ltx']), np.exp(w['lka']); m, s = N.memory(f, ph, sg, Y[i], M[i], rate, kappa, spread=True); q = ok[i]; d = np.abs(m[:, C.DAY2:] - P[i][..., 0])[q]; ds = np.abs(s[:, C.DAY2:] - P[i][..., 1])[q]; keep['f'][i], keep['sg'][i], PH[i] = f, sg, ph; par[k] = (float(rate), float(kappa)); print(f'fold {k}: {len(i)} stations, half-life {np.log(2) / rate:.0f} d, kappa {kappa:.3f} | largest difference to the saved mean {d.max() * ey:.5f} C, spread {ds.max() * ey:.5f} C, {time.time() - t:.0f}s', flush=True)
np.savez(f'{C.CACHE}/trunk_{v}.npz', phi=PH, Y=Y, M=M, fold=fo, ey=ey, rate=[par[k][0] for k in range(5)], kappa=[par[k][1] for k in range(5)], **keep)
