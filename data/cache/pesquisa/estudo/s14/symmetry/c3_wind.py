"""Check 3. Wind vector: does symmetry help at stations never seen? Year 1, one held-out region, two small networks of the same size trained on the processor with the same batches.
First a look without any network: complex gain c = sum(Wo conj(Wm)) / sum |Wm|^2 of each station (scale |c|, turning arg c), by hemisphere and by night or day.
apart  as plain, but u and v learn from their own errors only (8 directions each): the design in use today
plain  inputs, error and station directions in compass coordinates (east, north), one shared memory for both components
symm   scalar inputs measured along and across the forecast wind (across = sign of the hemisphere); correction = sum over vectors x_k of (alpha_k + i s beta_k) x_k; station memory of three kinds:
       fixed vector (breeze, drainage), complex gain (shelter and turning), conjugate gain (channelling). Turning the compass or mirroring the Earth changes nothing by construction."""
import time; t0 = time.time()
from base14 import *
import agn, ma2, math
torch.set_grad_enabled(True); steps = int(sys.argv[1]) if len(sys.argv) > 1 else 300; region = int(sys.argv[2]) if len(sys.argv) > 2 else 0; few = len(sys.argv) > 3; BATCH = 12
J = Q.info(); U = np.flatnonzero(J['usa']); g = lambda k, ix: np.asarray(np.load(f'{A.R}/explora_pool/{k}.npy', mmap_mode='r')[ix, :A0]); O = g('obs', U); calm = np.nanmean(np.where(np.isfinite(O[..., 2]), O[..., 2] == 0, np.nan), 1); have = np.isfinite(O[..., 2] + O[..., 3]).mean(1); keep = (calm < .5) & (have > .3); U, O = U[keep], O[keep]
if few: U, O = U[::12], O[::12]
fo, cell, _ = folds(U); lat, lon = J['lat'][U], J['lon'][U]; sgn = np.where(lat < 0, -1., 1.); ang = np.radians(O[..., 3]); Wo = np.where(O[..., 2] == 0, 0, O[..., 2] * (-np.sin(ang) - 1j * np.cos(ang))).astype(np.complex64); so, es = A.sol(A0, lat, lon)
D = A0 // 24; H = (np.arange(D)[None, :, None] * 24 + np.arange(8)[None, None] * 3 + (np.arange(len(U)) % 3)[:, None, None]).reshape(len(U), -1); sel = lambda x: np.take_along_axis(x, H.reshape(*H.shape, *[1] * (x.ndim - 2)), 1).reshape(len(U), D, 8, *x.shape[2:])
u, v = g('Z_U', U), g('Z_V', U); u[~np.isfinite(v)] = np.nan; v[~np.isfinite(u)] = np.nan; W = (np.nanmean(u, -1) + 1j * np.nanmean(v, -1)).astype(np.complex64); dev = np.nan_to_num(sel(u) + 1j * sel(v) - sel(W)[..., None]).astype(np.complex64); del u, v; spread = np.sqrt((np.abs(dev)**2).mean(-1))
esc = (.7 + .2 * np.nan_to_num(np.abs(W))).astype(np.float32); E = ((Wo - W) / esc).astype(np.complex64); sun = g('Z_SR', U)[..., 0]; cloud = np.clip(g('Z_C', U)[..., 2], 0, 100) / 100; night = sun < 5; clearN = night & (cloud < .4)
print(f'{len(U)} stations {time.time() - t0:.0f}s'); print('complex gain observed/forecast, median over stations: scale, turning in degrees (positive = observed wind turned to the left, anticlockwise)')
for nome, q in (('south', lat < 0), ('north', lat >= 0), ('south beyond 23.5', lat < -23.5), ('north beyond 23.5', lat > 23.5)):
    for hn, a in (('day', ~night), ('night', night), ('clear night', clearN)):
        k = a[q] & np.isfinite(Wo[q]) & np.isfinite(W[q]) & (np.abs(W[q]) > 1.5); c = np.where(k, Wo[q] * np.conj(W[q]), 0).sum(1) / np.maximum(np.where(k, np.abs(W[q])**2, 0).sum(1), 1e-6); c = c[k.sum(1) > 100]; t = np.degrees(np.angle(c)); print(f'  {nome:18} {hn:11} scale {np.median(np.abs(c)):.2f} turning {np.median(t):+.1f} (standard error {t.std() / np.sqrt(max(len(t), 1)):.1f}, spread between stations {t.std():.0f}) n={len(c)}')
half = [np.where(np.isfinite(Wo) & np.isfinite(W) & (np.abs(W) > 1.5) & h_, Wo * np.conj(W), 0).sum(1) / np.maximum(np.where(np.isfinite(Wo) & np.isfinite(W) & (np.abs(W) > 1.5) & h_, np.abs(W)**2, 0).sum(1), 1) for h_ in ((np.arange(A0) < A0 // 2)[None], (np.arange(A0) >= A0 // 2)[None])]; k = (np.abs(half[0]) > .02) & (np.abs(half[1]) > .02); t = [np.degrees(np.angle(x[k])) for x in half]; print(f'permanence of a station: first against second half of the year, correlation of ln scale {np.corrcoef(np.log(np.abs(half[0][k])), np.log(np.abs(half[1][k])))[0, 1]:.2f}, median change of turning {np.median(np.abs((t[0] - t[1] + 180) % 360 - 180)):.1f} degrees; percentiles 5 10 25 50 75 90 95 of turning: inmet {np.percentile(t[1][np.array(J["rede"])[U][k] == "inmet"], [5, 10, 25, 50, 75, 90, 95]).round(0)}, airports {np.percentile(t[1][np.array(J["rede"])[U][k] != "inmet"], [5, 10, 25, 50, 75, 90, 95]).round(0)}')
def memv(e):  # past errors of a vector: same hour and all hours (3 and 40 days), last day
    def f(x): a = [agn.memoria(y, 24, 3.) for y in x]; b = [agn.memoria(y, 24, 40.) for y in x]; return [np.stack([i[0] for i in a]), np.stack([i[2] for i in a]), np.stack([i[0] for i in b]), np.stack([i[2] for i in b]), np.nan_to_num(A.media_nan([A.atras(x, 24 + j) for j in range(24)], 8))]
    return [p + 1j * q for p, q in zip(f(e.real.astype(np.float32)), f(e.imag.astype(np.float32)))]
back = A.media_nan([A.atras(W.real.astype(np.float32), 24 * j) for j in range(1, 15)], 3) + 1j * A.media_nan([A.atras(W.imag.astype(np.float32), 24 * j) for j in range(1, 15)], 3); es1 = sel(esc)[..., None]; vec = np.nan_to_num(np.concatenate([sel(W)[..., None] / es1, dev / es1, np.stack([sel(x.astype(np.complex64)) for x in memv(E)], -1), sel((W - back).astype(np.complex64))[..., None] / es1], -1)).astype(np.complex64)
w = 2 * np.pi / 24; T = np.nanmean(g('Z_T', U), -1); sca = np.nan_to_num(np.stack([np.abs(W) / 4 - 1, cloud * 2 - 1, sun / 300 - .7, np.cos(so * w), np.sin(so * w), np.cos(2 * so * w), np.sin(2 * so * w), np.cos(es * 2 * np.pi), np.sin(es * 2 * np.pi), (g('Z_G', U)[..., 2] / (np.abs(W) + 1) - 2), (T - 20) / 10, (T - A.atras(T, 24)) / 4, (T - A.atras(T, 3)) / 3], -1)).astype(np.float32)
sca = np.concatenate([np.clip(sel(sca), -4, 4), (spread / es1[..., 0] * 2 - 1)[..., None]], -1); e, esc_ = sel(E), es1[..., 0]; ok = np.isfinite(e) & (H.reshape(len(U), D, 8) >= 14 * 24); e = np.where(ok, e, 0); s_ = sgn[:, None, None, None].astype(np.float32)
hat = np.conj(vec[..., :1]) / np.sqrt(np.abs(vec[..., :1])**2 + .15**2); inv = vec * hat; X = {'plain': np.concatenate([vec.real, vec.imag, sca], -1), 'symm': np.concatenate([inv.real, inv.imag * s_, sca], -1)}; X = {k: torch.from_numpy(np.clip(x, -5, 5).astype(np.float32)) for k, x in X.items()}; X['apart'] = X['plain']; VR, VI, SG = (torch.from_numpy(np.ascontiguousarray(a).astype(np.float32)) for a in (vec.real, vec.imag, np.broadcast_to(s_, vec.shape[:3] + (1,))))
Yt = torch.from_numpy(np.concatenate([e.real, e.imag], 2).astype(np.float32)); Mt = torch.from_numpy(np.concatenate([ok, ok], 2).astype(np.float32)); K = vec.shape[-1]; print(f'inputs ready {time.time() - t0:.0f}s', flush=True)
class Net_(torch.nn.Module):
    def __init__(s, kind, k, h=48, p=16):
        super().__init__(); L = torch.nn.Linear; s.kind, s.p = kind, p; out = 1 + (2 * K + p // 2 if kind == 'symm' else 2 + 2 * p); s.a, s.b, s.c, s.l = L(k, h), L(h, h), L(h, out), L(k, out)
        with torch.no_grad(): s.c.weight.mul_(.1); s.c.bias.zero_(); s.l.weight.mul_(.1); s.l.bias.zero_()
        s.l.weight.data[:1] = 0; s.ltx = torch.nn.Parameter(torch.tensor(math.log(math.log(2) / 160))); s.lka = torch.nn.Parameter(torch.tensor(math.log(.3)))
        s.l.bias.data[-(p // 2):] = .1 if kind == 'symm' else 0.
        if kind != 'symm': s.l.bias.data[3] = .2; s.l.bias.data[3 + p + (1 if kind == 'plain' else p // 2)] = .2  # two directions start as the fixed vector, as in the symmetric network
    def forward(s, z, vr, vi, sg, y, m, first):
        F = torch.nn.functional; h = F.silu(s.a(z)); h = h + F.silu(s.b(h)); o = s.c(h) + s.l(z); sig = F.softplus(o[..., 0] + .5413) + .05; p = s.p
        if s.kind != 'symm':
            fu, fv, pu, pv = o[..., 1], o[..., 2], o[..., 3:3 + p], o[..., 3 + p:]
            if s.kind == 'apart': n = p // 2; none = torch.zeros_like(pu[..., :n]); pu, pv = torch.cat([pu[..., :n], none], -1), torch.cat([none, pv[..., n:]], -1)
        else:
            al, be, q = o[..., 1:1 + K], o[..., 1 + K:1 + 2 * K] * sg, o[..., 1 + 2 * K:]; fu, fv = (al * vr - be * vi).sum(-1), (al * vi + be * vr).sum(-1); n = p // 2; wr, wi = vr[..., :1], vi[..., :1]; a, b, c = q[..., :3], q[..., 3:6], q[..., 6:8]; zero = torch.zeros_like(a)
            # station numbers (d1, d2) per kind: fixed vector (1, i); gain (W, iW); conjugate gain (W*, iW*)
            pu = torch.cat([a, zero, b * wr, -b * wi, c * wr, c * wi], -1); pv = torch.cat([zero, a, b * wi, b * wr, -c * wi, c * wr], -1)
        f, ph, sig = torch.cat([fu, fv], 2), torch.cat([pu, pv], 2), torch.cat([sig, sig], 2); ww = torch.exp(s.lka) * m / sig**2; alive = torch.ones_like(m[..., 0]) if first is None else (torch.arange(z.shape[1])[None] >= first[:, None]).float(); mm, vv = ma2.Memoria.apply(ph, ww, (y - f) * m, s.ltx, alive, 2, None); return f + mm, sig * torch.sqrt(1 + vv)
J_, tr, te = Q.info(), [], np.flatnonzero(fo == region); near = np.zeros(len(U), bool)
for i in te: near |= Q.km(lat[i], lon[i], lat, lon) < 150
tr = np.flatnonzero((fo != region) & ~near); R = {}
for kind in ('apart', 'plain', 'symm'):
    torch.manual_seed(0); gen = torch.Generator().manual_seed(0); net = Net_(kind, X[kind].shape[-1]); avg = {k: q.detach().clone() for k, q in net.state_dict().items()}; opt = torch.optim.AdamW([q for q in net.parameters()], 3e-3, weight_decay=1e-2); L = 350; x = X[kind]
    for it in range(steps):
        for q in opt.param_groups: q['lr'] = 3e-3 * min(1, (it + 1) / 30) * .5 * (1 + math.cos(math.pi * it / steps))
        i = torch.from_numpy(tr)[torch.randint(0, len(tr), (BATCH,), generator=gen)]; first = torch.randint(0, 280, (BATCH,), generator=gen) * (torch.rand(BATCH, generator=gen) < .5); a = slice(0, L); m, sg_ = net(x[i][:, a], VR[i][:, a], VI[i][:, a], SG[i][:, a], Yt[i][:, a], Mt[i][:, a], first); kp = Mt[i][:, a] * (torch.arange(L)[None] >= first[:, None])[..., None]; loss = (ma2.crps(m, sg_, Yt[i][:, a]) * kp).sum() / kp.sum(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        d = min(.98, (1 + it) / (10 + it)); [avg[k].lerp_(q.detach(), 1 - d) for k, q in net.state_dict().items()]
    net.load_state_dict(avg)
    with torch.no_grad(): R[kind] = torch.cat([net(x[i], VR[i], VI[i], SG[i], Yt[i], Mt[i], None)[0] for i in torch.from_numpy(te).split(24)]).numpy()
    print(f'{kind} {sum(q.numel() for q in net.parameters())} numbers, last loss {loss.item():.4f}, {time.time() - t0:.0f}s', flush=True)
y, m = Yt.numpy()[te], Mt.numpy()[te] > 0; es2 = np.concatenate([esc_[te]] * 2, 2); err = {'raw mean': np.abs(y) * es2, **{k: np.abs(y - q) * es2 for k, q in R.items()}}
for a, b in (('raw mean', 'apart'), ('apart', 'plain'), ('plain', 'symm'), ('apart', 'symm')):
    for nome, sl in (('u and v', slice(None)), ('u', slice(0, 8)), ('v', slice(8, 16))): print(line(f'{a} -> {b}: {nome}', score(err[a][..., sl], err[b][..., sl], m[..., sl], cell[te], 45)))
    for nome, q in (('south', lat[te] < 0), ('north', lat[te] >= 0)): print(line(f'{a} -> {b}: {nome}', score(err[a][q], err[b][q], m[q], cell[te][q], 45)))
    print(line(f'{a} -> {b}: first 45 days', score(err[a][:, :45], err[b][:, :45], m[:, :45], cell[te], 14)))
z = lambda p: (p[..., :8] + 1j * p[..., 8:]) * esc_[te]; wm = sel(W)[te]; ob = sel(Wo)[te]; far = (np.abs(ob) >= 2) & ok[te]; dirr = lambda p: np.abs(np.degrees(np.angle((wm + z(p)) * np.conj(ob)))); dd = {k: dirr(p) for k, p in {'raw mean': 0 * R['symm'], **R}.items()}; print('direction error, degrees, observed wind >= 2 m/s:', {k: round(float(x[:, 45:][far[:, 45:]].mean()), 2) for k, x in dd.items()}); print(line('direction apart -> symm', score(dd['apart'], dd['symm'], far, cell[te], 45))); print(line('direction plain -> symm', score(dd['plain'], dd['symm'], far, cell[te], 45)), f'total {time.time() - t0:.0f}s')
