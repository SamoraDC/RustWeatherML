"""H-L1: a teacher that sees the future. usage: run_teacher.py seed label     writes s11/pool_cru_temp_{label}_s{seed}.npz (read by s11/compare_pool.py) and prints how good the teacher is

Teacher   the same network with what only becomes known at the target hour: observed cloud, wind speed, gust, dew point (against the forecast temperature, never against the observed one), pressure change and rain. It never exists in production.
Student   the production inputs only. Its mean learns half from the observation and half from the teacher's answer; its spread learns from the observation alone.
Why it could work: the teacher's answer has less noise than the observation. Why it may not: with more than a million rows noise is already averaged out, and a teacher that sees everything only repeats the observation.
Same table, regions, seed and steps as the run it is compared with (cru_temp, label plain)."""
import json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, '..', 's11'), os.path.join(HERE, '..', 's8'), os.path.join(HERE, '..')]
import apprentice_net as N, dados_ma as D, numpy as np, torch
from espera import Espera as Doze
A = D.A; seed, label = int(sys.argv[1]), sys.argv[2]; SHARE = 0.5; dev = torch.device('cuda')


def train(Z, Y, M, soft=None, steps=600, batch=48, lr=2e-3, seed=0):
    torch.manual_seed(seed); gen = torch.Generator(device=dev).manual_seed(seed); net, avg = (N.MasterApprentice(Z.shape[-1], per_direction=False).to(dev) for _ in range(2)); avg.load_state_dict(net.state_dict()); avg.eval(); special = ('log_slow', 'log_kappa')
    groups = [[q for n, q in net.named_parameters() if (n in special) == t] for t in (False, True)]; opt = torch.optim.AdamW([dict(params=groups[0], weight_decay=1e-2), dict(params=groups[1], weight_decay=0.0)], lr); D_ = Z.shape[1]; day = torch.arange(D_, device=dev); doze = Doze(dev)
    for it in range(steps):
        a = lr * min(1, (it + 1) / 50) * 0.5 * (1 + math.cos(math.pi * it / steps))
        for q in opt.param_groups: q['lr'] = a
        i = torch.randint(0, Z.shape[0], (batch,), generator=gen, device=dev); first = torch.randint(0, int(D_ * 0.8), (batch,), generator=gen, device=dev) * (torch.rand(batch, generator=gen, device=dev) < 0.5)
        m, s = net(Z[i], Y[i], M[i], first); keep = M[i] * (day[None] >= first[:, None])[..., None]; e = N.crps(m, s, Y[i])
        if soft is not None: e = (1 - SHARE) * e + SHARE * N.crps(m, s.detach(), soft[i])
        opt.zero_grad(); ((e * keep).sum() / keep.sum()).backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        with torch.no_grad(): torch._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 1 - min(0.995, (1 + it) / (10 + it)))
        doze()
    return avg


def predict(net, Z, Y, M):
    with torch.no_grad(): return torch.cat([torch.stack(net(Z[i], Y[i], M[i]), -1) for i in torch.arange(len(Z), device=dev).split(24)])


t0 = time.time(); Z, Y, M, U, ey, names, _, (y, s, h) = D.carrega('cru_temp', 'cru_temp_plain_p3'); base = np.load(f'{A.R}/linhas_pool/cru_temp_p3/an.npy'); O = np.load(f'{A.R}/explora_pool/obs.npy', mmap_mode='r'); o = {k: np.asarray(O[..., i])[s, h] for k, i in (('cloud', 9), ('ws', 2), ('gust', 4), ('dew', 1), ('rain', 6), ('pres', 5))}; p24 = np.where(h >= 24, np.asarray(O[..., 5])[s, np.maximum(h - 24, 0)], np.nan)
S = np.stack([o['cloud'], np.log1p(o['ws']), np.log1p(o['gust']), (o['dew'] - base) / 5, o['rain'], (o['pres'] - p24) / 5], -1).astype(np.float32); S = np.concatenate([np.nan_to_num(np.clip(S, -5, 5)), np.isfinite(S).astype(np.float32)], -1); at = np.full(int(s.max()) + 1, -1); at[U] = np.arange(len(U)); F = np.zeros((*Y.shape, S.shape[1]), np.float32); F[at[s], h // 24, h % 24 // 3] = S
folds, cell = D.folds(U); Z, Y, M, F = (torch.from_numpy(a).to(dev) for a in (Z, Y, M, F)); a2, L = D.A0 // 24, D.LIM; P = np.full((*Y.shape, 2), np.nan, np.float32); print(f'data {time.time() - t0:.0f}s', flush=True)
for k in range(5):
    t = time.time(); tr, te = (torch.from_numpy(i).to(dev) for i in folds[k]); X = torch.cat([Z, F], -1); a, b, c = X[tr][:, :L], Y[tr][:, :L], M[tr][:, :L]; teacher = train(a, b, c, seed=seed); soft = predict(teacher, a, b, c)[..., 0]
    seen = predict(teacher, X[te], Y[te], M[te])[:, a2:, :, 0]; del X; student = train(a[..., :Z.shape[-1]], b, c, soft, seed=seed); p = predict(student, Z[te], Y[te], M[te]); P[folds[k][1]] = p.cpu().numpy(); q = M[te][:, a2:] > 0; e = lambda x: ((Y[te][:, a2:] - x).abs()[q].mean() * ey).item()
    print(f'region {k}: teacher (sees the future) {e(seen):.4f} student {e(p[:, a2:, :, 0]):.4f} {time.time() - t:.0f}s', flush=True)
np.savez_compressed(f's11/pool_cru_temp_{label}_s{seed}.npz', P=P[:, a2:], U=U, cel=cell, ey=ey); print(f'total {time.time() - t0:.0f}s, card memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
