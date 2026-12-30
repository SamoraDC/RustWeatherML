"""Wind correction derived from symmetry (H-W4). The wind is one complex number V = u + i v; n = V_f / |V_f| is the direction of the mean forecast.

Axioms.  A1 the shared part does not know where north is      A2 a southern station seen in the mirror of the equator (v -> -v) is a northern one
         A3 a place answers the flow by a real-linear map plus a drift; every real-linear map of the plane is V -> a V + b conj(V)      A4 the answer depends on the weather only through scalars s
Model.   (V_o - V_f) / scale = n [f1(s) + i f2(s)] + sum a_i psi_i(s) n + sum b_j chi_j(s) conj(n) + sum c_k omega_k(s) + noise
         a: sheltering or speed-up and turning      b: channelling along an axis      c: local breeze        a, b, c complex, one set per place, solved in closed form from its own past
Working frame.  Everything is multiplied by conj(n): the first row is along the flow, the second across it. A complex coefficient p + i q on the feature Fr + i Fi gives the rows [Fr, -Fi] and [Fi, Fr],
         so one hour teaches through two rows and the memory is the same function that serves temperature (s11/apprentice_net.py, hand-written gradient).
form='free' drops the symmetry: free real directions for each row, and the network is told the compass direction. It is the control for the axioms.
"""
import math, os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 's11')]
import torch, torch.nn as nn
from apprentice_net import CommonMemory as Memory, crps
from espera import Espera as Doze


class Wind(nn.Module):
    def __init__(s, k, H=64, turn=8, axis=4, drift=4, half=270.0, kappa=0.3, drop=0.1, form='symmetric'):
        super().__init__(); s.form, s.q = form, (turn, axis, drift); s.p = 2 * (turn + axis + drift); k = k if form == 'symmetric' else k + 2; out = 4 + (turn + axis + drift if form == 'symmetric' else 2 * s.p)
        s.c1, s.c2, s.out, s.lin, s.drop = nn.Linear(k, H), nn.Linear(H, H), nn.Linear(H, out), nn.Linear(k, out), nn.Dropout(drop)
        with torch.no_grad():
            s.out.weight.mul_(0.1); s.out.bias.zero_(); s.lin.weight.mul_(0.1); s.lin.weight[2:4].zero_(); s.lin.bias.zero_()
            for i in ((4, 4 + turn, 4 + turn + axis) if form == 'symmetric' else (4,)): s.lin.bias[i] = 0.2
        s.log_kappa = nn.Parameter(torch.tensor(math.log(kappa))); s.log_slow = nn.Parameter(torch.tensor(math.log(math.log(2) / half)))

    def trunk(s, z, n):
        """z[..., k] scalars; n[..., 2] = (cos, sin) of the forecast direction -> shared correction [..., 2], directions [..., 2, p], noise scale [..., 2], all in the frame of the flow"""
        if s.form == 'free': z = torch.cat([z, n], -1)
        h = nn.functional.silu(s.c1(z)); h = h + nn.functional.silu(s.c2(s.drop(h))); o = s.out(s.drop(h)) + s.lin(z); f, sg, g = o[..., :2], nn.functional.softplus(o[..., 2:4] + 0.5413) + 0.05, o[..., 4:]
        if s.form == 'free': return f, g.reshape(*g.shape[:-1], 2, s.p), sg
        a, b, c = g.split(s.q, -1); x, y = n[..., :1], n[..., 1:]; re = torch.cat([a, b * (x * x - y * y), c * x], -1); im = torch.cat([torch.zeros_like(a), -2 * b * x * y, -c * y], -1)  # psi, chi conj(n)^2, omega conj(n)
        return f, torch.stack([torch.cat([re, -im], -1), torch.cat([im, re], -1)], -2), sg

    def forward(s, Z, n, Y, M, first=None, delay=2, weight=1.0):
        """Z[b, day, hour, k], n and Y[b, day, hour, 2] in the frame of the flow, M[b, day, hour]. Returns mean and spread [b, day, hour, 2]"""
        f, phi, sg = s.trunk(Z, n); B, D, H = M.shape; flat = lambda x: x.transpose(2, 3).reshape(B, D, 2 * H, *x.shape[4:]); m = M[..., None].expand(-1, -1, -1, 2)
        w = torch.exp(s.log_kappa) * m * weight / sg**2; alive = torch.ones(B, D, device=Z.device, dtype=Z.dtype) if first is None else (torch.arange(D, device=Z.device)[None] >= first[:, None]).to(Z.dtype)
        c, v = Memory.apply(flat(phi), flat(w), flat((Y - f) * m), torch.exp(s.log_slow), alive, delay); back = lambda x: x.reshape(B, D, 2, H).transpose(2, 3)
        return f + back(c), torch.sqrt(sg**2 + back(v))


def train(Z, n, Y, M, steps=600, batch=48, lr=2e-3, seed=0, **kw):
    torch.manual_seed(seed); dev = Z.device; gen = torch.Generator(device=dev).manual_seed(seed); net, avg = (Wind(Z.shape[-1], **kw).to(dev) for _ in range(2)); avg.load_state_dict(net.state_dict()); avg.eval()
    special = ('log_slow', 'log_kappa'); groups = [[q for a, q in net.named_parameters() if (a in special) == t] for t in (False, True)]; opt = torch.optim.AdamW([dict(params=groups[0], weight_decay=1e-2), dict(params=groups[1], weight_decay=0.0)], lr); D = Z.shape[1]; day = torch.arange(D, device=dev); doze = Doze(dev)
    for it in range(steps):
        a = lr * min(1, (it + 1) / 50) * 0.5 * (1 + math.cos(math.pi * it / steps))
        for q in opt.param_groups: q['lr'] = a
        i = torch.randint(0, Z.shape[0], (batch,), generator=gen, device=dev); first = torch.randint(0, int(D * 0.8), (batch,), generator=gen, device=dev) * (torch.rand(batch, generator=gen, device=dev) < 0.5)
        m, sc = net(Z[i], n[i], Y[i], M[i], first); keep = (M[i] * (day[None] >= first[:, None])[..., None])[..., None]; opt.zero_grad(); ((crps(m, sc, Y[i]) * keep).sum() / (2 * keep.sum())).backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        with torch.no_grad(): torch._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 1 - min(0.995, (1 + it) / (10 + it)))
        doze()
    return avg
