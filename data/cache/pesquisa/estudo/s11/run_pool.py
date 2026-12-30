"""Train and forecast at held-out regions. usage: run_pool.py var seed label [key=value ...]    writes s11/pool_{var}_{label}_s{seed}.npz (year 2) and the five networks"""
import ast, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 's8'))
import dados_ma as D, apprentice_net as N, numpy as np, torch
var, seed, label = sys.argv[1], int(sys.argv[2]), sys.argv[3]
kw = {a.split('=')[0]: ast.literal_eval(a.split('=')[1]) for a in sys.argv[4:]}
table = kw.pop('table', None)
t0 = time.time(); Z, Y, M, U, ey, names, _, _ = D.carrega(var, table); folds, cell = D.folds(U); dev = torch.device('cuda')
Z, Y, M = (torch.from_numpy(a).to(dev) for a in (Z, Y, M)); a2, L = D.A0 // 24, D.LIM; P = np.full((*Y.shape, 2), np.nan, np.float32); print(f'data {time.time() - t0:.0f}s', tuple(Z.shape), flush=True)
for k in range(5):
    t = time.time(); tr, te = (torch.from_numpy(i).to(dev) for i in folds[k]); net = N.train(Z[tr][:, :L], Y[tr][:, :L], M[tr][:, :L], seed=seed, **kw)
    with torch.no_grad():
        for i in te.split(24): m, s = net(Z[i], Y[i], M[i]); P[i.cpu().numpy()] = torch.stack([m, s], -1).cpu().numpy()
    q = M[te][:, a2:] > 0; y = Y[te][:, a2:][q]; p = torch.from_numpy(P[folds[k][1]][:, a2:]).to(dev)[q]; e = (y - p[:, 0]).abs(); rate, slow = net.rates(); half = (math.log(2) / (rate + slow)).sort().values.tolist()
    print(f"{var} s{seed} {label} region {k}: filter {y.abs().mean() * ey:.4f} new {e.mean() * ey:.4f} CRPS {N.crps(p[:, 0], p[:, 1], y).mean() * ey:.4f} cover80 {100 * (e < 1.2816 * p[:, 1]).float().mean():.1f} kappa {net.log_kappa.exp().item():.2f} half-lives {[round(h) for h in half[::max(1, len(half) // 8)]]} | {sum(v.numel() for v in net.parameters())} numbers {time.time() - t:.0f}s", flush=True)
    torch.save(dict(state=net.state_dict(), kw=kw), f's11/net_{var}_{label}_s{seed}_k{k}.pt')
np.savez_compressed(f's11/pool_{var}_{label}_s{seed}.npz', P=P[:, a2:], U=U, cel=cell, ey=ey); print(f'total {time.time() - t0:.0f}s, card memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
