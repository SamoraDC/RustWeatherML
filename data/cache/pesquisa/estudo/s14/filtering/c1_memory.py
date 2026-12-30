"""Ceiling check 1 (read-only): what can a better station memory still give?
Frozen networks of the raw recipe (s8/m_cru_temp_longo_s1_k*.pt), each used only at the stations of its held-out region, days before 2025-02-01.
Only the closed-form memory changes: robust weights, correlated hours inside a day, day-block Student t, shared-correction amplitude, half-life, and a
two-sided smoother that also sees later days (not usable in practice: it is the ceiling of any better filter). Positive = better than the memory as trained.
usage: c1_memory.py [n stations for a dry run]"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); os.environ['NUMBA_CACHE_DIR'] = HERE + '/cache'
sys.path[:0] = [os.path.join(HERE, '..', '..'), os.path.join(HERE, '..', '..', 's8')]
import numpy as np, numba as nb, torch
import arnes as A, piscina as Q
torch.set_num_threads(int(os.environ.get('FIOS', '2'))); t0 = time.time()
DRY = int(sys.argv[1]) if len(sys.argv) > 1 else 0
ND = A.hora(2025, 2, 1) // 24; LIM = (A.hora(2025, 2, 1) - A.EMBARGO) // 24
d = f'{A.R}/linhas_pool/cru_temp_p3/'; y, s, h = (np.load(d + k + '.npy') for k in ('y', 's', 'h')); X = np.load(d + 'X.npy', mmap_mode='r')
tr = h < LIM * 24; am = np.asarray(X[np.flatnonzero(tr)[::9]])
import warnings; warnings.simplefilter('ignore'); me, dp = np.nanmean(am, 0), np.nanstd(am, 0) + 1e-6; ey = float(y[tr].std()); U = np.unique(s); del am
J = Q.info(); cel = np.floor((J['lat'] + 90) / 8).astype(int) * 100 + np.floor((J['lon'] + 180) / 8).astype(int); u_, inv = np.unique(cel, return_inverse=True); fold = (np.random.default_rng(20261225).permutation(len(u_)) % 5)[inv][U]; cell = cel[U]
if DRY: keep = np.arange(0, len(U), len(U) // DRY)[:DRY]
else: keep = np.arange(len(U))
pos = np.full(int(s.max()) + 1, -1); pos[U[keep]] = np.arange(len(keep)); row = np.flatnonzero((h < ND * 24) & (pos[s] >= 0)); a, dd, q = pos[s[row]], h[row] // 24, (h[row] % 24) // 3
NS = len(keep); p = 32; PH = np.zeros((NS, ND, 8, p + 1), np.float32); FF, SG, R, M = (np.zeros((NS, ND, 8), np.float32) for _ in range(4)); SG[:] = 1
Zr = np.nan_to_num(np.clip((np.asarray(X[row[0]:row[-1] + 1])[row - row[0]] - me) / dp, -5, 5)).astype(np.float32); yr = (y[row] / ey).astype(np.float32); print(f'rows {len(row)} loaded {time.time() - t0:.0f}s (cpu {time.process_time():.0f})', flush=True)
gam, kap = np.zeros(NS), np.zeros(NS)
for k in range(5):
    e = torch.load(f's8/m_cru_temp_longo_s1_k{k}.pt', map_location='cpu')['est']; st = np.flatnonzero(fold[keep] == k); gam[st] = np.exp(-np.exp(e['ltx'].item())); kap[st] = np.exp(e['lka'].item()); i = np.flatnonzero(fold[keep][a] == k)
    with torch.no_grad():
        for j in np.array_split(i, max(1, len(i) // 60000)):
            z = torch.from_numpy(Zr[j]); w = torch.nn.functional.silu(z @ e['c1.weight'].T + e['c1.bias']); w = w + torch.nn.functional.silu(w @ e['c2.weight'].T + e['c2.bias']); o = w @ e['sai.weight'].T + e['sai.bias']; l = z @ e['lin.weight'].T + e['lin.bias']
            f = (o[:, 0] + l[:, 0]).numpy(); ix = (a[j], dd[j], q[j]); FF[ix] = f; PH[ix[0], ix[1], ix[2], :p] = (o[:, 2:] + l[:, 1:]).numpy(); SG[ix] = (torch.nn.functional.softplus(o[:, 1] + .5413) + .05).numpy(); R[ix] = yr[j] - f; M[ix] = 1
del Zr; print(f'network outputs {time.time() - t0:.0f}s (cpu {time.process_time():.0f}), half-life {np.log(2) / -np.log(gam[0]):.0f} d, kappa {kap[0]:.2f}, unit {ey:.3f} C', flush=True)

@nb.njit(fastmath=True, cache=True)
def memory(F, R, SG, M, gam, kap, nuh, nud, RR, gls, delay, two):
    """nuh, nud: degrees of freedom of the hour and day weights (0 = off); RR[8,8] correlation inside a day; two = also uses later days (ceiling only)"""
    S, D, H, p = F.shape; out = np.full((S, D, H), np.nan, np.float32); var = np.zeros((S, D, H), np.float32); lam = np.ones((S, D), np.float32)
    for s in range(S):
        g = gam[s]; k = kap[s]; A_ = np.zeros((p, p)); b = np.zeros(p); L = np.zeros((p, p)); c = np.zeros(p); G = np.zeros((D, p, p)); C = np.zeros((D, p)); X = np.zeros((H, p)); r = np.zeros(H); u = np.zeros(H); LR = np.zeros((H, H)); ii = np.zeros(H, np.int64)
        BA = np.zeros((D + 1, p, p)) if two else np.zeros((1, p, p)); BB = np.zeros((D + 1, p)) if two else np.zeros((1, p))
        if two:
            for t in range(D):
                for h in range(H):
                    if M[s, t, h] > 0:
                        w = k / SG[s, t, h]**2
                        for i in range(p):
                            C[t, i] += w * F[s, t, h, i] * R[s, t, h]
                            for j in range(i + 1): G[t, i, j] += w * F[s, t, h, i] * F[s, t, h, j]
            for t in range(D - 1, -1, -1):
                for i in range(p):
                    BB[t, i] = g * BB[t + 1, i] + (C[t + delay, i] if t + delay < D else 0.)
                    for j in range(i + 1): BA[t, i, j] = g * BA[t + 1, i, j] + (G[t + delay, i, j] if t + delay < D else 0.)
        for t in range(D):
            for i in range(p):
                b[i] = g * b[i] + (C[t - delay, i] if t >= delay else 0.)
                for j in range(i + 1): A_[i, j] = g * A_[i, j] + (G[t - delay, i, j] if t >= delay else 0.)
            for i in range(p):
                for j in range(i + 1):
                    x = A_[i, j] + (BA[t, i, j] if two else 0.) + (1. if i == j else 0.)
                    for q in range(j): x -= L[i, q] * L[j, q]
                    L[i, j] = np.sqrt(x) if i == j else x / L[j, j]
            for i in range(p):
                x = b[i] + (BB[t, i] if two else 0.)
                for q in range(i): x -= L[i, q] * c[q]
                c[i] = x / L[i, i]
            n = 0
            for h in range(H):
                if M[s, t, h] <= 0: continue
                m = 0.; v = 0.
                for i in range(p):
                    x = F[s, t, h, i]
                    for q in range(i): x -= L[i, q] * X[n, q]
                    X[n, i] = x / L[i, i]; m += X[n, i] * c[i]; v += X[n, i]**2
                out[s, t, h] = m; var[s, t, h] = v; u[n] = (R[s, t, h] - m) / np.sqrt(SG[s, t, h]**2 + v); ii[n] = h; n += 1
            if two or n == 0: continue
            for a in range(n):
                h = ii[a]; w = np.sqrt(k * ((nuh + 1) / (nuh + u[a]**2) if nuh > 0 else 1.)) / SG[s, t, h]; r[a] = w * R[s, t, h]
                for i in range(p): X[a, i] = w * F[s, t, h, i]
            z2 = 0.
            if gls:
                for a in range(n):
                    for e in range(a + 1):
                        x = RR[ii[a], ii[e]]
                        for q in range(e): x -= LR[a, q] * LR[e, q]
                        LR[a, e] = np.sqrt(x) if a == e else x / LR[e, e]
                for a in range(n):
                    x = u[a]; y_ = r[a]
                    for q in range(a): x -= LR[a, q] * u[q]; y_ -= LR[a, q] * r[q]
                    u[a] = x / LR[a, a]; r[a] = y_ / LR[a, a]
                    for i in range(p):
                        x = X[a, i]
                        for q in range(a): x -= LR[a, q] * X[q, i]
                        X[a, i] = x / LR[a, a]
            for a in range(n): z2 += u[a]**2
            wd = (nud + n) / (nud + z2) if nud > 0 else 1.; lam[s, t] = wd
            for a in range(n):
                for i in range(p):
                    C[t, i] += wd * X[a, i] * r[a]
                    for j in range(i + 1): G[t, i, j] += wd * X[a, i] * X[a, j]
    return out, var, lam

def crps(m, sd, y): return A.crps_normal(y, m, sd)
D0 = 120; W = (ND - D0) // 7; ok = M[:, D0:D0 + 7 * W] > 0; f = lambda e: np.where(ok, e, 0.)[:, :7 * W].reshape(NS, W, -1).sum(2)
def losses(R_, m, v): e = R_ - m; return np.abs(e)[:, D0:D0 + 7 * W], crps(0 * e, SG * np.sqrt(1 + v), e)[:, D0:D0 + 7 * W]
I8 = np.eye(8); run = lambda K=1., F=PH[..., :p], R_=R, nuh=0., nud=0., RR=I8, gls=False, two=False, g=None: memory(F, R_, SG, M, gam if g is None else np.full(NS, .5**(1 / g)), kap * K, nuh, nud, RR, gls, 2, two)
m0, v0, _ = run(); print(f'first pass {time.time() - t0:.0f}s (cpu {time.process_time():.0f})', flush=True); L0 = losses(R, m0, v0); U0 = np.where(M > 0, (R - m0) / np.sqrt(SG**2 + v0), np.nan)
print(f'days {D0}..{D0 + 7 * W}: MAE without memory {np.abs(R)[:, D0:D0 + 7 * W][ok].mean() * ey:.4f}, as trained {L0[0][ok].mean() * ey:.4f} C; share of the variance due to an uncertain station vector {np.mean((v0 / (SG**2 + v0))[:, D0:D0 + 7 * W][ok]):.3f}')
# correlation inside a day of the standardised errors, by distance in steps of 3 h
C8 = np.array([[np.nanmean(U0[:, 60:, i] * U0[:, 60:, j]) for j in range(8)] for i in range(8)]); sd = np.sqrt(np.diag(C8)); C8 /= sd[:, None] * sd[None]; rho = np.array([np.mean([C8[i, i + k] for i in range(8 - k)]) for k in range(8)]); TOE = np.array([[rho[abs(i - j)] for j in range(8)] for i in range(8)]); print('error correlation at 0, 3, .. 21 h inside a day', rho.round(3), 'smallest eigenvalue', np.linalg.eigvalsh(TOE)[0].round(3))
def show(name, m, v, R_=R, base=None):
    la, lc = base or L0; e, c = losses(R_, m, v); g = A.ganho_pool(f(la), f(e), cell[keep]); gc = A.ganho_pool(f(lc), f(c), cell[keep]); print(f"{name:58s} MAE {g['ganho']:+.3f} % [{g['ic'][0]:+.3f}; {g['ic'][1]:+.3f}] better at {100 * g['melhoram']:.0f} % | CRPS {gc['ganho']:+.3f} % | {time.time() - t0:.0f}s (cpu {time.process_time():.0f})", flush=True)
PH[..., p] = 0
for K in (.5, 2.): show(f'weight of the memory x{K}', *run(K)[:2])
show('CEILING two-sided smoother (sees later days)', *run(two=True)[:2])
H = {hl: run(g=hl)[:2] for hl in (18, 165)}
for hl in H: show(f'half-life {hl} d', *H[hl])
show('mean of the three memories (18, 55, 165 d)', (m0 + H[18][0] + H[165][0]) / 3, (v0 + H[18][1] + H[165][1]) / 3)
# hedge: every station-day weighs the three memories by their errors of the last weeks (days <= D-2)
E3 = np.stack([np.where(M > 0, np.abs(R - x), 0).sum(2) for x in (H[18][0], m0, H[165][0])], -1); acc = np.zeros((NS, 3)); wt = np.full((NS, ND, 3), 1 / 3)
for t in range(2, ND): acc = acc * .5**(1 / 30) + E3[:, t - 2]; z = -acc * .3; z -= z.max(1, keepdims=True); wt[:, t] = np.exp(z) / np.exp(z).sum(1, keepdims=True)
show('three memories weighed by recent errors', *(sum(wt[:, :, None, i] * np.nan_to_num(x[j]) for i, x in enumerate((H[18], (m0, v0), H[165]))) for j in (0, 1)))
rob = {}
for nu in (2., 4., 8.):
    for K in (1., 2.): rob[nu, K] = run(K, nuh=nu)[:2]; show(f'hour weights, Student t with {nu:.0f} degrees, x{K}', *rob[nu, K])
show('whitened hours inside a day (GLS), x2', *run(2., RR=TOE, gls=True)[:2])
show('day-block Student t with 4 degrees, whitened, x2', *run(2., RR=TOE, gls=True, nud=4.)[:2])
for c in (.2, .5):
    F1 = PH.copy(); F1[..., p] = c * FF; show(f'station amplitude of the shared correction, prior sd {c}', *run(F=F1)[:2]); del F1
# sensor faults that a live feed can bring: 1 % of station-days wrong by 6 C all day, scored on the clean reports
rng = np.random.default_rng(1); bad = rng.random((NS, ND)) < .01; Rb = R.copy(); Rb[bad] += rng.choice([-1., 1.], bad.sum())[:, None].astype(np.float32) * (6 / ey)
mb, vb, _ = run(R_=Rb); show('1 % of days wrong by 6 C, memory as trained: loss', mb, vb); mr, vr, _ = run(2., R_=Rb, nuh=4.); show('  same faults, hour weights t 4 x2, against the clean memory', mr, vr)
if not DRY: np.savez(HERE + '/innov.npz', m=m0, v=v0, mt=rob[4., 2.][0], vt=rob[4., 2.][1], R=R, SG=SG, M=M.astype(bool), F=FF, U=U, cell=cell, ey=ey, rho=rho, fold=fold)
print(f'total {time.time() - t0:.0f}s (cpu {time.process_time():.0f})')
