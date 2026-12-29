"""E2 (Amendment 32): the network of raw_live trained through both memories. usage: joint_training.py seeds notebook(1|0) [steps]
Writes s19/joint_n{notebook}_s{seed}.npz (m, dp of the 14 cities, test blocks only) and the networks."""
import os, sys, math, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, '..', d) for d in ('s11', 's8', '')]
import numpy as np, numba as nb, torch, lead_cities as LC, apprentice_net as N, dados_ma as D
from espera import Espera as Doze
A, Q = D.A, D.Q; nb.set_num_threads(int(os.environ.get('FIOS', 2))); torch.set_num_threads(2); dev = torch.device('cuda'); t0 = time.time(); TOP = 64
G = np.load('s18/gp.npz'); gp_names = [str(n) for n in G['names']]
@nb.njit(fastmath=True, parallel=True)
def recipe(V, M, lag, half, a2, t2, window, top):
    """for every row the past days of the same slot that are most alike and their weights in the Gaussian-process answer; lag 0 = empty"""
    S, D_, H, P = V.shape; who = np.zeros((S, D_, H, top), np.uint8); wgt = np.zeros((S, D_, H, top), np.float32)
    for s in nb.prange(S):
        W = np.zeros(window); id_ = np.zeros(window, np.int64); C = np.zeros((top, top)); x = np.zeros(top)
        for d in range(D_):
            for q in range(H):
                n = 0
                for k in range(max(0, d - window + 1), d - lag + 1):
                    if M[s, k, q] <= 0: continue
                    z = 0.
                    for j in range(P): z += (V[s, k, q, j] - V[s, d, q, j])**2
                    W[n] = .5**((d - k) / half) * np.exp(-.5 * z); id_[n] = k; n += 1
                if n < 3: continue
                o = np.argsort(-W[:n])[:top]; m = len(o)
                for i in range(m):
                    for j in range(i + 1):
                        z = 0.
                        for l in range(P): z += (V[s, id_[o[i]], q, l] - V[s, id_[o[j]], q, l])**2
                        v = a2 * np.exp(-.5 * z) * .5**(abs(id_[o[i]] - id_[o[j]]) / half) + (t2 if i == j else 0.)
                        for l in range(j): v -= C[i, l] * C[j, l]
                        C[i, j] = np.sqrt(v) if i == j else v / C[j, j]
                for i in range(m):
                    v = a2 * W[o[i]]
                    for l in range(i): v -= C[i, l] * x[l]
                    x[i] = v / C[i, i]
                for i in range(m - 1, -1, -1):
                    v = x[i]
                    for l in range(i + 1, m): v -= C[l, i] * x[l]
                    x[i] = v / C[i, i]
                for i in range(m): who[s, d, q, i] = d - id_[o[i]]; wgt[s, d, q, i] = x[i]
    return who, wgt
class Both(N.MasterApprentice):
    """station memory in closed form, then the notebook: past errors of the most alike hours"""
    def __init__(s, k, **kw): super().__init__(k, **kw); s.log_trust = torch.nn.Parameter(torch.tensor(math.log(1.2)))
    def forward(s, Z, Y, M, first=None, delay=2, weight=1., who=None, wgt=None):
        m, sp = super().forward(Z, Y, M, first, delay, weight)
        if who is None: return m, sp
        q = sp.detach(); u = torch.clamp((Y - m) / q, -3, 3) * M
        if first is not None: u = u * (torch.arange(Z.shape[1], device=Z.device)[None] >= first[:, None])[..., None]
        day = (torch.arange(Z.shape[1], device=Z.device)[None, :, None, None] - who.long()).clamp(min=0); b = torch.arange(len(Z), device=Z.device)[:, None, None, None]; h = torch.arange(Z.shape[2], device=Z.device)[None, None, :, None]
        return m + torch.exp(s.log_trust) * q * (wgt.float() * u[b, day, h] * (who > 0)).sum(-1), sp
def train(sources, k, notebook, steps, lr=2e-3, seed=0):
    """same order of random numbers as lead_cities.train"""
    torch.manual_seed(seed); gen = torch.Generator(device=dev).manual_seed(seed); net, avg = (Both(k, per_direction=False).to(dev) for _ in range(2)); avg.load_state_dict(net.state_dict()); avg.eval(); special = ('log_slow', 'log_kappa', 'log_trust'); groups = [[q for n, q in net.named_parameters() if (n in special) == s] for s in (False, True)]; opt = torch.optim.AdamW([dict(params=groups[0], weight_decay=1e-2), dict(params=groups[1], weight_decay=0.)], lr); doze = Doze(dev); pick = lambda high, n: torch.randint(0, high, (n,), generator=gen, device=dev)
    for it in range(steps):
        a = lr * min(1, (it + 1) / 50) * .5 * (1 + math.cos(math.pi * it / steps)); loss = rows = 0.
        for q in opt.param_groups: q['lr'] = a
        opt.zero_grad()
        for f in sources:
            n, D_ = f['batch'], f['Y'].shape[-2]; i = pick(f['Z'].shape[0], n); first = pick(int(D_ * .8), n) * (torch.rand(n, generator=gen, device=dev) < .5); at = (i, pick(f['Z'].shape[1], n)) if f['Z'].dim() == 5 else (i,); z, y, m, who, wgt = (f[c][at] for c in 'ZYMIW')
            mean, spread = net(LC.with_lead(z, f['lead']), y, m, first, f['delay'], 1., who if notebook else None, wgt); keep = m * (torch.arange(D_, device=dev)[None] >= first[:, None])[..., None]; loss = loss + (N.crps(mean, spread, y) * keep).sum(); rows = rows + keep.sum()
        (loss / rows).backward(); torch.nn.utils.clip_grad_norm_([q for q in net.parameters() if q.grad is not None], 1.); opt.step()
        with torch.no_grad(): torch._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 1 - min(.995, (1 + it) / (10 + it)))
        doze()
    return avg
if __name__ == '__main__':
    seeds, notebook = [int(s) for s in sys.argv[1].split(',')], int(sys.argv[2]); steps = int(sys.argv[3]) if len(sys.argv) > 3 else 1800
    Z, Y, M, U, ey, names, (me, dp), _ = D.carrega('cru_temp', 'cru_temp_plain_p3'); far = Q.longe(list(range(14)), Q.info())[U]; i = np.flatnonzero(far); Z, Y, M = Z[i], Y[i], M[i]; J = [names.index(n) for n in gp_names]; r = G['r']; half, a2, t2 = float(G['half']), float(G['a2']), float(G['tot'] - G['a2'])
    likeness = lambda z: (np.clip((z[..., J] * dp[J] + me[J] - G['me']) / G['sd'], -5, 5) * r).astype(np.float32)
    def notes(z, m, lag): w, x = recipe(likeness(z), m, lag, half, a2, t2, 150, TOP); return w, x.astype(np.float16)
    kept = 's19/pool_notes.npz'
    if not os.path.exists(kept): np.savez(kept, **dict(zip(('who', 'wgt'), notes(Z, M, 1))))
    kept = np.load(kept); who, wgt = kept['who'], kept['wgt']; print('pool notebook', who.shape, f'{time.time() - t0:.0f}s', flush=True); pool = [torch.from_numpy(a).to(dev) for a in (Z, Y, M, who, wgt)]; del Z, Y, M, who, wgt
    X, rr, ok, C = LC.table('s5/cid_cru_temp_live.npz', names, me, dp, ey); k = X.shape[-1] + 1; an, esc, y = C['an'], C['esc'], C['y']; nd = X.shape[1] // 24; cities, whole = [], []
    for l in range(3):
        zh, rh, mh = X[:, :, l].reshape(14, nd, 24, -1), rr[:, :, l].reshape(14, nd, 24), ok[:, :, l].reshape(14, nd, 24); wh, xh = notes(zh, mh, l + 1); full = [torch.from_numpy(a).to(dev) for a in (zh, rh, mh, wh, xh)]; whole.append(full); cities.append([torch.stack([a[:, :, p::3] for p in range(3)], 1) for a in full])
    print(f'{len(i)} pool stations, {k} inputs, card {torch.cuda.memory_allocated() / 1e9:.1f} GB, {time.time() - t0:.0f}s', flush=True); BL = A.blocos(meses=4)
    for seed in seeds:
        P = np.full((*an.shape, 2), np.nan, np.float32)
        for block, (a, b) in enumerate(BL):
            L = (a - A.EMBARGO) // 24; src = [dict(zip('ZYMIW', (q[:, :L] for q in pool)), batch=48, delay=2, lead=0.)] + [dict(zip('ZYMIW', (q[:, :, :L] for q in cities[l])), batch=4, delay=l + 2, lead=(l + 1) / 2) for l in range(3)]; net = train(src, k, notebook, steps, seed=seed)
            with torch.no_grad():
                for l in range(3):
                    z, t, m, w, x = (q[:, :b // 24] for q in whole[l]); q = net(LC.with_lead(z, (l + 1) / 2), t, m, None, l + 2, 1 / 3, w if notebook else None, x)
                    for c, v in enumerate(q): P[:, a:b, l, c] = v.reshape(14, -1)[:, a:b].cpu().numpy()
            torch.save(dict(state=net.state_dict(), me=me, dp=dp, ey=ey, names=names), f's19/joint_n{notebook}_s{seed}_b{block}.pt'); print(f'seed {seed} block {block} {time.time() - t0:.0f}s kappa {net.log_kappa.exp().item():.2f} half-life {math.log(2) / net.log_slow.exp().item():.0f} d trust {net.log_trust.exp().item():.2f}', flush=True)
        F = an + esc * ey * P[..., 0]; np.savez_compressed(f's19/joint_n{notebook}_s{seed}.npz', m=F.astype(np.float32), dp=(esc * ey * P[..., 1]).astype(np.float32)); print(seed, 'MAE', np.nanmean(abs(y[..., None] - F), (0, 1)).round(4), 'Brazil', np.nanmean(abs(y[:4, :, None] - F[:4]), (0, 1)).round(4), f'card {torch.cuda.max_memory_allocated() / 1e9:.1f} GB', flush=True)
