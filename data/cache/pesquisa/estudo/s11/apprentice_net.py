"""Master-apprentice network with one memory length per direction and the exact predictive variance (Amendment 13).

Model.   y = f(z) + phi(z)'d_s(t) + sigma(z) e,   d_s(t) ~ N(0, I), coefficient i decorrelates as rho_i^days
Memory.  S_D = R o S_{D-1} + G_{D-delay},   b_D = r o b_{D-1} + c_{D-delay},   r_i = g rho_i,   R_ij = g rho_i rho_j
         G_e = sum_h w phi phi',   c_e = sum_h w (y - f) phi,   w = kappa / sigma^2
Answer.  d = (I + S)^-1 b,   mean = f + phi'd,   share = phi'(I + S)^-1 phi
Spread.  'product': sigma sqrt(1 + share) (first version)      'sum': sqrt(sigma^2 + share) (what the theorem supports)
rho = 1 for every direction gives back the first version.

The gradient of the whole memory is written by hand. With g = dL/dmean and t = dL/dshare per hour:
    l_D = sum_h g_h U_h,   U_h = (I + S)^-1 phi_h,   Q_D = -(l d' + d l')/2 - sum_h t_h U_h U_h'
    adjoint of the memory: Qb_D = Q_D + R o Qb_{D+1},   lb_D = l_D + r o lb_{D+1}
"""
import math
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 's8'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fast_memory import Memory as CommonMemory  # same numbers, less than half of the work, when all directions share one half-life
from espera import Espera as Doze  # sleeps while the card works: same results, less processor heat


def pairs(p, device):
    return torch.triu_indices(p, p, device=device)


class Memory(torch.autograd.Function):
    @staticmethod
    def forward(ctx, phi, w, r, rate, slow, alive, delay):
        """phi[b,d,h,p]; w, r[b,d,h]; rate[p] >= 0 (1/day, one per direction); slow >= 0 (1/day, common); alive[b,d]"""
        B, D, H, p = phi.shape
        w = w * alive[..., None]
        pw = phi * w[..., None]
        G = pw.mT @ phi
        c = (pw.mT @ r[..., None])[..., 0]
        i, j = pairs(p, phi.device)
        day = torch.arange(D, device=phi.device, dtype=phi.dtype)
        lag = day[:, None] - delay - day[None]
        ok = lag >= 0
        lag = lag.clamp(min=0)
        KS = torch.exp(-(slow + rate[i] + rate[j])[:, None, None] * lag) * ok  # [pair, D, D]
        Kb = torch.exp(-(slow + rate)[:, None, None] * lag) * ok  # [p, D, D]
        Gp = G[:, :, i, j].permute(2, 1, 0)  # [pair, D, B]
        Sp = torch.bmm(KS, Gp).permute(2, 1, 0)  # [B, D, pair]
        b = torch.bmm(Kb, c.permute(2, 1, 0)).permute(2, 1, 0)  # [B, D, p]
        S = torch.zeros(B, D, p, p, dtype=phi.dtype, device=phi.device)
        S[:, :, i, j] = Sp
        S[:, :, j, i] = Sp
        L = torch.linalg.cholesky_ex(S + torch.eye(p, dtype=phi.dtype, device=phi.device)).L
        X = torch.linalg.solve_triangular(L, torch.cat([b[..., None], phi.mT], -1), upper=False)
        X = torch.linalg.solve_triangular(L.mT, X, upper=True)
        d, U = X[..., 0], X[..., 1:].mT
        ctx.save_for_backward(phi, w, r, Gp, c, KS, Kb, lag, d, U)
        ctx.alive = alive
        return (phi @ d[..., None])[..., 0], (phi * U).sum(-1)

    @staticmethod
    def backward(ctx, g, t):
        phi, w, r, Gp, c, KS, Kb, lag, d, U = ctx.saved_tensors
        B, D, H, p = phi.shape
        i, j = pairs(p, phi.device)
        l = (U.mT @ g[..., None])[..., 0]
        ld = l[..., None] * d[..., None, :]
        Q = -(ld + ld.mT) / 2 - (t[..., None] * U).mT @ U
        Qp = Q[:, :, i, j].permute(2, 1, 0)  # [pair, D, B]
        lp = l.permute(2, 1, 0)  # [p, D, B]
        Qb = torch.bmm(KS.mT, Qp).permute(2, 1, 0)
        lb = torch.bmm(Kb.mT, lp).permute(2, 1, 0)
        A = torch.zeros(B, D, p, p, dtype=phi.dtype, device=phi.device)
        A[:, :, i, j] = Qb
        A[:, :, j, i] = Qb
        pA = phi @ A
        pc = (phi @ lb[..., None])[..., 0]
        dphi = g[..., None] * d[..., None, :] + 2 * t[..., None] * U + 2 * w[..., None] * pA + (w * r)[..., None] * lb[..., None, :]
        dw = ((pA * phi).sum(-1) + r * pc) * ctx.alive[..., None]
        # d/d(rate): every pair (i, j) with i < j counts twice in S
        twice = torch.where(i == j, 1.0, 2.0).to(phi.dtype)
        gS = -twice * (torch.bmm(KS * lag, Gp) * Qp).sum((1, 2))  # dL/d(slow + rate_i + rate_j)
        gb = -(torch.bmm(Kb * lag, c.permute(2, 1, 0)) * lp).sum((1, 2))  # dL/d(slow + rate_i)
        drate = gb.clone().index_add_(0, i, gS).index_add_(0, j, gS)
        return dphi, dw, w * pc, drate, gS.sum() + gb.sum(), None, None


class MasterApprentice(nn.Module):
    def __init__(s, k, H=64, p=32, half=270.0, kappa=0.3, drop=0.1, spread='sum', per_direction=True):
        super().__init__()
        s.p, s.spread, s.per_direction = p, spread, per_direction
        s.c1, s.c2, s.out = nn.Linear(k, H), nn.Linear(H, H), nn.Linear(H, 2 + p)
        s.lin, s.drop = nn.Linear(k, 1 + p), nn.Dropout(drop)
        with torch.no_grad():
            s.out.weight.mul_(0.1); s.out.bias.zero_(); s.lin.weight.mul_(0.1); s.lin.weight[0].zero_(); s.lin.bias.zero_()
            if p: s.lin.bias[1] = 0.2
        s.log_kappa = nn.Parameter(torch.tensor(math.log(kappa)))
        s.log_slow = nn.Parameter(torch.tensor(math.log(math.log(2) / half)))
        # half-lives of the directions spread between 5 and 1000 days at the start
        start = torch.logspace(math.log10(5), 3, p) if p else torch.zeros(0)
        s.log_rate = nn.Parameter(torch.log(math.log(2) / start)) if per_direction else None

    def rates(s):
        r = torch.exp(s.log_rate) if s.per_direction else torch.zeros(s.p, device=s.log_kappa.device, dtype=s.log_kappa.dtype)
        return r, torch.exp(s.log_slow)

    def trunk(s, z):
        h = nn.functional.silu(s.c1(z)); h = h + nn.functional.silu(s.c2(s.drop(h)))
        o, l = s.out(s.drop(h)), s.lin(z)
        return o[..., 0] + l[..., 0], o[..., 2:] + l[..., 1:], nn.functional.softplus(o[..., 1] + 0.5413) + 0.05

    def forward(s, Z, Y, M, first=None, delay=2, weight=1.0):
        """Z[b,day,hour,k]; Y, M[b,day,hour]; first[b] = first day with observations. On day D the memory holds days first..D-delay."""
        f, phi, sg = s.trunk(Z)
        w = torch.exp(s.log_kappa) * M * weight / sg**2
        alive = torch.ones_like(M[..., 0]) if first is None else (torch.arange(Z.shape[1], device=Z.device)[None] >= first[:, None]).to(Z.dtype)
        rate, slow = s.rates()
        if s.per_direction: m, v = Memory.apply(phi, w, (Y - f) * M, rate, slow, alive, delay)
        else: m, v = CommonMemory.apply(phi, w, (Y - f) * M, slow, alive, delay)
        return f + m, torch.sqrt(sg**2 + v) if s.spread == 'sum' else sg * torch.sqrt(1 + v)


def crps(m, s, y):
    z = (y - m) / s
    return s * (z * torch.erf(z / math.sqrt(2)) + 2 * torch.exp(-z * z / 2) / math.sqrt(2 * math.pi) - 1 / math.sqrt(math.pi))


def train(Z, Y, M, steps=600, batch=48, lr=2e-3, seed=0, loss='crps', **kw):
    """Z, Y, M on the card: training stations x training days only. Same schedule and random numbers as s8/ma2.py."""
    torch.manual_seed(seed)
    dev = Z.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    net = MasterApprentice(Z.shape[-1], **kw).to(dev); avg = MasterApprentice(Z.shape[-1], **kw).to(dev)
    avg.load_state_dict(net.state_dict()); avg.eval()
    special = ('log_rate', 'log_slow', 'log_kappa')
    opt = torch.optim.AdamW([dict(params=[q for n, q in net.named_parameters() if n not in special], weight_decay=1e-2),
                             dict(params=[q for n, q in net.named_parameters() if n in special], weight_decay=0.0)], lr)
    D = Z.shape[1]; day = torch.arange(D, device=dev); doze = Doze(dev)
    for it in range(steps):
        a = lr * min(1, (it + 1) / 50) * 0.5 * (1 + math.cos(math.pi * it / steps))
        for q in opt.param_groups: q['lr'] = a
        i = torch.randint(0, Z.shape[0], (batch,), generator=gen, device=dev)
        first = torch.randint(0, int(D * 0.8), (batch,), generator=gen, device=dev) * (torch.rand(batch, generator=gen, device=dev) < 0.5)
        m, sc = net(Z[i], Y[i], M[i], first)
        keep = M[i] * (day[None] >= first[:, None])[..., None]
        e = crps(m, sc, Y[i]) if loss == 'crps' else (m - Y[i]).abs() + 0.2 * crps(m, sc, Y[i])
        opt.zero_grad(); ((e * keep).sum() / keep.sum()).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        with torch.no_grad(): torch._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 1 - min(0.995, (1 + it) / (10 + it)))
        doze()
    return avg
