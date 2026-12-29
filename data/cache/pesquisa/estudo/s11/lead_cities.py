"""Raw-input master-apprentice that knows the lead, for the 14 cities at days 1-3. Clean rewrite of s8/lead_ma.py: exact variance, optional extra stations (H-M19), optional extra columns.

usage: lead_cities.py seed label [steps=1800] [extra=True] [columns="'light'"] [unseen=True] [tier="'explore'"] [memory="'day1'"]
memory='day1' (H-M20): the apprentice learns from the day-1 forecasts only and serves every lead; goes with columns='issue' (s11/issue_view.py)
tier   explore    three test blocks of four months, Feb 2025 to Jan 2026
       rehearsal  the code path of the confirmation on open data: inputs from confirm/rehearsal_inputs.npz, test blocks Jun-Sep 2025 and Oct 2025-Jan 2026
       confirm    Feb to 21 Sep 2026, only with the frozen recipe (confirm/recipe.json) and only once
  vault      22 Sep to 22 Dec 2026, only after the confirmation passed, and only once
Writes s8/cid_{label}_s{seed}.npz (m, dp; confirm/ for the other tiers) and the networks s11/lead_{label}_s{seed}_b{block}.pt
Rows of one training step (every row weighs the same):
  pool    48 stations far from every city, 0-6 h forecasts, lead input 0,       memory two days late
  cities   4 of the 14 at each of days 1, 2, 3,             lead input .5/1/1.5, memory 2, 3, 4 days late, 3-hourly rows with a random phase
  extra    8 of the 71 stations with archived day 1-3 forecasts at each lead: they have half as many days as the cities, so both sources bring the same number of rows
unseen=True: the city and its group are out of training (the test of a new city).
pool=False (H-M22): only the 14 cities, 8 of them at each lead.
warm='raw_plain' (H-M23): continues the network that this label had for the previous block; use with pool=False, fewer steps and a lower lr. The first block has no previous network and stays empty.
columns='live' (H-M24): the weather before the target hour is read as it is known when the forecast is issued; errors and memory still belong to each lead.
"""
import ast, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', 's8'), os.path.join(HERE, '..')]
import apprentice_net as N, numpy as np, torch
from espera import Espera as Doze


def with_lead(z, lead): return torch.cat([z, torch.full_like(z[..., :1], lead)], -1)


def answer(net, z, y, m, lead, delay, first=None, weight=1.0, lesson=None):
    """Mean and spread of the rows z. The memory learns from the same rows or, with a lesson (Z, Y, M of the day-1 forecasts), only from those."""
    if lesson is None: return net(with_lead(z, lead), y, m, first, delay=delay, weight=weight)
    z1, y1, m1 = lesson; n = z1.shape[2]; share = torch.cat([torch.full((n,), float(weight)), torch.zeros(z.shape[2])]).to(z.device, z.dtype)
    mean, spread = net(torch.cat([with_lead(z1, 0.5), with_lead(z, lead)], 2), torch.cat([y1, y], 2), torch.cat([m1, m], 2), first, delay=delay, weight=share); return mean[:, :, n:], spread[:, :, n:]


def train(sources, k, steps=1800, lr=2e-3, seed=0, start=None, **kw):
    """sources: list of dict(Z, Y, M [sequence, (phase,) day, slot, ...], batch, delay, lead, and optionally lesson = (Z, Y, M) of the same shape)"""
    dev = sources[0]['Z'].device; torch.manual_seed(seed); gen = torch.Generator(device=dev).manual_seed(seed); net, avg = (N.MasterApprentice(k, per_direction=False, **kw).to(dev) for _ in range(2)); net.load_state_dict(start or net.state_dict()); avg.load_state_dict(net.state_dict()); avg.eval()
    special = ('log_slow', 'log_kappa'); groups = [[q for n, q in net.named_parameters() if (n in special) == s] for s in (False, True)]; opt = torch.optim.AdamW([dict(params=groups[0], weight_decay=1e-2), dict(params=groups[1], weight_decay=0.0)], lr); doze = Doze(dev)
    pick = lambda high, n: torch.randint(0, high, (n,), generator=gen, device=dev)
    for it in range(steps):
        a = lr * min(1, (it + 1) / 50) * 0.5 * (1 + math.cos(math.pi * it / steps)); loss, rows = 0.0, 0.0
        for q in opt.param_groups: q['lr'] = a
        opt.zero_grad()
        for f in sources:
            n, D = f['batch'], f['Y'].shape[-2]; i = pick(f['Z'].shape[0], n); first = pick(int(D * 0.8), n) * (torch.rand(n, generator=gen, device=dev) < 0.5); at = (i, pick(f['Z'].shape[1], n)) if f['Z'].dim() == 5 else (i,); z, y, m = (f[c][at] for c in 'ZYM')
            mean, spread = answer(net, z, y, m, f['lead'], f['delay'], first, lesson=[q[at] for q in f['lesson']] if 'lesson' in f else None); keep = m * (torch.arange(D, device=dev)[None] >= first[:, None])[..., None]; loss = loss + (N.crps(mean, spread, y) * keep).sum(); rows = rows + keep.sum()
        (loss / rows).backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        with torch.no_grad(): torch._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 1 - min(0.995, (1 + it) / (10 + it)))
        doze()
    return avg


def table(path, names, me, dp, ey):
    """[sequence, hour, lead] arrays in the units of the network"""
    C = np.load(path); have = list(C['nomes']); X = np.nan_to_num(np.clip((C['X'][..., [have.index(n) for n in names]] - me) / dp, -5, 5)).astype(np.float32); r = (C['y'][..., None] - C['an']) / C['esc'] / ey; ok = np.isfinite(r)
    return X, np.nan_to_num(r).astype(np.float32), ok.astype(np.float32), C


def phases(a, l):
    """[sequence, hour, lead, ...] -> [sequence, phase, day, 8, ...] of lead l"""
    n = a.shape[1] // 24; return np.stack([a[:, p::3, l] for p in range(3)], 1).reshape(a.shape[0], 3, n, 8, *a.shape[3:])


if __name__ == '__main__':
    import dados_ma as D
    A, Q = D.A, D.Q; seed, label = int(sys.argv[1]), sys.argv[2]; kw = {a.split('=')[0]: ast.literal_eval(a.split('=')[1]) for a in sys.argv[3:]}; use_pool, warm, extra, columns, unseen, tier, day1 = kw.pop('pool', True), kw.pop('warm', None), kw.pop('extra', False), kw.pop('columns', ''), kw.pop('unseen', False), kw.pop('tier', 'explore'), kw.pop('memory', 'same') == 'day1'; BLOCKS = {'explore': A.blocos(meses=4), 'rehearsal': A.blocos((2025, 6, 1), (2026, 2, 1), 4), 'confirm': A.blocos((2026, 2, 1), (2026, 9, 22), 4), 'vault': [(A.hora(2026, 9, 22), A.hora(2026, 12, 23))]}[tier]; tail = f'_{columns}' if columns else ''; t0 = time.time(); dev = torch.device('cuda')
    Z, Y, M, U, ey, names, (me, dp), _ = D.carrega('cru_temp', f'cru_temp{"_plain" if columns in ("issue", "live") else tail}_p3'); J = Q.info(); far = Q.longe(list(range(14)), J); i = np.flatnonzero(far[U]); pool = [torch.from_numpy(a[i]).to(dev) for a in (Z, Y, M)] if use_pool else []; del Z, Y, M
    X, r, ok, C = table(f's5/cid_cru_temp{tail}.npz' if tier == 'explore' else f'confirm/{tier}_inputs{tail}.npz', names, me, dp, ey); card = lambda a, l: torch.from_numpy(phases(a, l)).to(dev); cities = [[card(a, l) for a in (X, r, ok)] for l in range(3)]; more = []
    if extra: Xe, re, oke, E = table(f's5/extra_cru_temp{tail}.npz', names, me, dp, ey); keep = far[E['station']]; more = [[card(a[keep], l) for a in (Xe, re, oke)] for l in range(3)]
    k = X.shape[-1] + 1; an, esc, y = C['an'], C['esc'], C['y']; P = np.full((*an.shape, 2), np.nan, np.float32); print(f'{len(i) if use_pool else 0} pool stations, {int(keep.sum()) if extra else 0} extra, {k} inputs, data {time.time() - t0:.0f}s, card {torch.cuda.memory_allocated() / 1e9:.1f} GB', flush=True)
    for block, (a, b) in enumerate(BLOCKS):
        L = (a - A.EMBARGO) // 24; start = None
        if warm and not block: continue
        if warm: start = torch.load(f'{HERE}/lead_{warm}_s{seed}_b{block - 1}.pt', map_location=dev, weights_only=False)['state']
        for test, out in (Q.FORA if unseen else [(list(range(14)), set())]):
            d = torch.tensor([c for c in range(14) if c not in out], device=dev); src = [dict(zip('ZYM', (q[:, :L] for q in pool)), batch=48, delay=2, lead=0.0)] if use_pool else []
            for l in range(3): src.append(dict(zip('ZYM', (q[d][:, :, :L] for q in cities[l])), batch=4 if use_pool else 8, delay=l + 2, lead=(l + 1) / 2))
            for l in range(3 if extra else 0): src.append(dict(zip('ZYM', (q[:, :, :L] for q in more[l])), batch=8, delay=l + 2, lead=(l + 1) / 2))
            if day1:  # leads 2 and 3 learn from the day-1 rows of the same station and phase
                for f in src:
                    if f['delay'] > 2: f['lesson'] = tuple(q[d][:, :, :L] for q in cities[0]) if f['batch'] == (4 if use_pool else 8) else tuple(q[:, :, :L] for q in more[0])
            net = train(src, k, seed=seed, start=start, **kw)
            with torch.no_grad():
                whole = lambda l: [torch.from_numpy(q[test][:, :b, l].reshape(len(test), b // 24, 24, *q.shape[3:])).to(dev) for q in (X, r, ok)]
                for l in range(3):
                    mean, spread = answer(net, *whole(l), (l + 1) / 2, l + 2, weight=1 / 3, lesson=whole(0) if day1 and l else None)
                    for c, v in enumerate((mean, spread)): P[np.array(test), a:b, l, c] = v.reshape(len(test), -1)[:, a:b].cpu().numpy()
            torch.save(dict(state=net.state_dict(), kw=kw, me=me, dp=dp, ey=ey, names=names), f'{"s11/lead" if tier == "explore" else "confirm/net_" + tier}_{label}_s{seed}_b{block}{"_g" + str(test[0]) if unseen else ""}.pt')
        print(label, seed, (a, b), f'{time.time() - t0:.0f}s kappa {net.log_kappa.exp().item():.2f} half-life {math.log(2) / net.log_slow.exp().item():.0f} d', flush=True)
    F = an + esc * ey * P[..., 0]; np.savez_compressed(f'{"s8/cid" if tier == "explore" else "confirm/" + tier}_{label}_s{seed}.npz', m=F.astype(np.float32), dp=(esc * ey * P[..., 1]).astype(np.float32)); v = np.isfinite(F); mae = lambda z, c=slice(None): np.nanmean(np.where(v[c], np.abs(y[c][:, :, None] - z[c]), np.nan), (0, 1)).round(4)
    print(label, seed, 'MAE days 1-3: plain mean', mae(an), 'new', mae(F), '| Brazil', mae(F, slice(0, 4)), f'| {time.time() - t0:.0f}s, card {torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
