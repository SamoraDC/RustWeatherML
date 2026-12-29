"""Train the wind model and forecast at held-out regions. usage: run_wind.py seed label [form="'free'"] [key=value ...]     writes s15/wind_{label}_s{seed}.npz: mean and spread along and across the flow, year 2"""
import ast, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', 's8'), os.path.join(HERE, '..')]
import dados_ma as D, numpy as np, torch, wind_net as W
seed, label = int(sys.argv[1]), sys.argv[2]; kw = {a.split('=')[0]: ast.literal_eval(a.split('=')[1]) for a in sys.argv[3:]}; t0 = time.time(); T = np.load('s15/wind_pool.npz'); M, U = T['M'], T['U']; X = T['X']; L, a2 = D.LIM, D.A0 // 24; dev = torch.device('cuda')
old = X[:, :L][M[:, :L]][::9]; me, dp = np.nanmean(old, 0), np.nanstd(old, 0) + 1e-6; X = np.nan_to_num(np.clip((X - me) / dp, -5, 5), copy=False).astype(np.float32); pair = lambda c: np.stack([c.real, c.imag], -1).astype(np.float32)
y = np.where(M, T['y'], 0); ey = float(np.sqrt((np.abs(y[:, :L][M[:, :L]])**2).mean() / 2)); Z, n, Y, m = (torch.from_numpy(a).to(dev) for a in (X, pair(T['n']), pair(y) / ey, M.astype(np.float32))); folds, cell = D.folds(U); P = np.full((*M.shape, 4), np.nan, np.float32); print(f'data {time.time() - t0:.0f}s', tuple(Z.shape), 'scale', round(ey, 3), flush=True)
for k in range(5):
    t = time.time(); tr, te = (torch.from_numpy(i).to(dev) for i in folds[k]); net = W.train(Z[tr][:, :L], n[tr][:, :L], Y[tr][:, :L], m[tr][:, :L], seed=seed, **kw)
    with torch.no_grad():
        for i in te.split(16): P[i.cpu().numpy()] = torch.cat(net(Z[i], n[i], Y[i], m[i]), -1).cpu().numpy() * ey
    q = M[folds[k][1]][:, a2:]; p = P[folds[k][1]][:, a2:][q]; o = pair(y)[folds[k][1]][:, a2:][q]; e = np.abs(o - p[:, :2]); print(f"wind s{seed} {label} region {k}: along {np.abs(o[:, 0]).mean():.4f} -> {e[:, 0].mean():.4f} across {np.abs(o[:, 1]).mean():.4f} -> {e[:, 1].mean():.4f} cover80 {100 * (e < 1.2816 * p[:, 2:]).mean(0)} kappa {net.log_kappa.exp().item():.2f} half-life {math.log(2) / net.log_slow.exp().item():.0f} d | {sum(v.numel() for v in net.parameters())} numbers {time.time() - t:.0f}s", flush=True)
    torch.save(dict(state=net.state_dict(), kw=kw, me=me, dp=dp, ey=ey), f's15/net_{label}_s{seed}_k{k}.pt')
np.savez_compressed(f's15/wind_{label}_s{seed}.npz', P=P[:, a2:], U=U, cel=cell); print(f'total {time.time() - t0:.0f}s, card memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
