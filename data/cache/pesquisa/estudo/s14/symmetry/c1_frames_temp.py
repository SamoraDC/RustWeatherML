"""Check 1. Does the temperature network know which way the wind blows in the wrong frame? Year 1, stations of held-out regions, saved raw-input networks (1800 steps), no training.
mirror      v -> -v (and its 14-day deviation) for the whole life of the station
turn        the compass turned by 90, 180, 270 degrees, constant in time
average     mean of the forecasts over the 8 frames (rotations x mirror): the network made exactly symmetric after training
no wind dir u, v and their deviations replaced by the training mean
scramble    the direction of every day turned by a random angle (speed kept): what direction is worth to this network
Writes resid_y1.npz (residual, spread, mask, hours) for the next checks."""
import time; t0 = time.time()
from base14 import *
small = len(sys.argv) > 1
Z, Y, M, H, U, ey, N, me, dp = table('cru_temp_p3'); f, cell, J = folds(U); lat = J['lat'][U]; print(f'{Z.shape} {time.time() - t0:.0f}s', flush=True)
iu, iv, du, dv = (N.index(k) for k in ('u', 'v', 'dev_u', 'dev_v')); wind = [iu, iv, du, dv]; m_, d_ = me[wind], dp[wind]
def frame(z, c, s, mirror):
    """rotate (u, v) and (dev_u, dev_v) by the angle of cos c, sin s; c, s may be arrays [station, day, 1]"""
    z = z.copy(); x = z[..., wind] * d_ + m_; x[..., [1, 3]] *= mirror; r = np.stack([c * x[..., 0] - s * x[..., 1], s * x[..., 0] + c * x[..., 1], c * x[..., 2] - s * x[..., 3], s * x[..., 2] + c * x[..., 3]], -1); z[..., wind] = np.clip((r - m_) / d_, -5, 5); return z
V = {f'turn {90 * k} mirror {q:+d}': (float(np.round(np.cos(np.pi / 2 * k))), float(np.round(np.sin(np.pi / 2 * k))), q) for q in (1, -1) for k in range(4)}
P = {k: np.zeros(Y.shape, np.float32) for k in (*V, 'no wind dir', 'scramble')}; S = np.zeros(Y.shape, np.float32); rng = np.random.default_rng(0)
for k in range(5):
    te = np.flatnonzero(f == k); te = te[:6] if small else te; net = Net(f'{STUDY}/s8/m_cru_temp_longo_s1_k{k}.pt'); T = lambda a: torch.from_numpy(a[te]); z0 = Z[te]
    for name in P:
        if name == 'no wind dir': z = z0.copy(); z[..., wind] = 0
        elif name == 'scramble': a = rng.uniform(0, 2 * np.pi, (len(te), DAYS, 1)); z = frame(z0, np.cos(a), np.sin(a), 1)
        else: z = frame(z0, *V[name])
        r = net(torch.from_numpy(z.astype(np.float32)), T(Y), T(M), spread=name == 'turn 0 mirror +1')
        if isinstance(r, tuple): r, q = r; S[te] = q.numpy()
        P[name][te] = r.numpy()
    print(f'region {k} {time.time() - t0:.0f}s', flush=True)
if small: sys.exit()
o = P['turn 0 mirror +1']; e = lambda p: np.abs(Y - p) * ey; mir = P['turn 0 mirror -1']; avg = np.mean([P[k] for k in V], 0); rot = np.mean([P[k] for k in V if '+1' in k], 0)
G = {'all': np.ones(len(U), bool), 'south': lat < 0, 'north': lat >= 0, 'north beyond 23.5': lat > 23.5, 'south beyond 23.5': lat < -23.5}
for g, q in G.items():
    print(f'--- {g}')
    for n, p in (('mirror', mir), ('turn 180', P['turn 180 mirror +1']), ('average of 4 turns', rot), ('average of 8 frames', avg), ('average with the mirror only', (o + mir) / 2), ('no wind dir', P['no wind dir']), ('scramble', P['scramble'])): print(line(n, score(e(o)[q], e(p)[q], M[q], cell[q])))
print('mean absolute change of the forecast when the frame changes (C):', {n: round(float((np.abs(p - o) * M).sum() / M.sum() * ey), 3) for n, p in (('mirror', mir), ('turn 180', P['turn 180 mirror +1']), ('scramble', P['scramble']))})
np.savez(f'{HERE}/resid_y1.npz', r=(Y - o) * ey * M, sd=S * ey, M=M.astype(bool), H=H, U=U, cell=cell, fold=f, ey=ey, p=o * ey); print(f'total {time.time() - t0:.0f}s')
