"""Checks before any run: gradient by hand = finite differences; old model = special case; batch formula = day-by-day recursion; no look-ahead."""
import os, sys, math, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 's8'))
import apprentice_net as N, ma2
torch.manual_seed(0); torch.set_default_dtype(torch.float64); torch.set_num_threads(2)
phi = torch.randn(2, 7, 3, 4, requires_grad=True); w = (torch.rand(2, 7, 3) + .1).requires_grad_(); r = torch.randn(2, 7, 3, requires_grad=True)
rate = torch.tensor([.01, .1, .3, 1.], requires_grad=True); slow = torch.tensor(.05, requires_grad=True); alive = torch.ones(2, 7); alive[1, :2] = 0
assert torch.autograd.gradcheck(lambda a, b, c, d, e: N.Memory.apply(a, b, c, d, e, alive, 2), (phi, w, r, rate, slow), eps=1e-6, atol=1e-7); print('gradient by hand = finite differences: ok')
assert torch.autograd.gradcheck(lambda a, b, c, e: N.CommonMemory.apply(a, b, c, e, alive, 2), (phi, w, r, slow), eps=1e-6, atol=1e-7); print('the same for the one-half-life memory: ok')
Z, Y, M = torch.randn(4, 40, 8, 7), torch.randn(4, 40, 8), (torch.rand(4, 40, 8) < .9).double(); first = torch.tensor([0, 5, 20, 0])
old = ma2.MA(7, H=16, p=6).eval(); new = N.MasterApprentice(7, H=16, p=6, spread='product', per_direction=False).eval()
new.load_state_dict({**{k.replace('sai', 'out'): v for k, v in old.state_dict().items() if k not in ('ltx', 'lka')}, 'log_slow': old.ltx.detach(), 'log_kappa': old.lka.detach()})
a, b = old(Z, Y, M, first), new(Z, Y, M, first); assert all(torch.allclose(x, y, atol=1e-12) for x, y in zip(a, b)); print('one memory length + product spread = the first version: ok')
net = N.MasterApprentice(7, H=16, p=6).eval()
with torch.no_grad():
    m, s = net(Z, Y, M, first); f, ph, sg = net.trunk(Z); rt, sl = net.rates(); g, rho = torch.exp(-sl), torch.exp(-rt); worst = 0
    for x in range(4):
        S, c = torch.zeros(6, 6), torch.zeros(6)
        for D in range(40):
            S, c = g * rho[:, None] * S * rho[None], g * rho * c
            e = D - 2
            if e >= first[x]:
                q = torch.exp(net.log_kappa) * M[x, e] / sg[x, e]**2; S = S + (ph[x, e] * q[:, None]).T @ ph[x, e]; c = c + ph[x, e].T @ (q * (Y[x, e] - f[x, e]))
            A = torch.linalg.inv(torch.eye(6) + S); u = f[x, D] + ph[x, D] @ A @ c; v = torch.sqrt(sg[x, D]**2 + ((ph[x, D] @ A) * ph[x, D]).sum(-1)); worst = max(worst, (u - m[x, D]).abs().max().item(), (v - s[x, D]).abs().max().item())
    assert worst < 1e-10; print(f'batch formula = daily recursion with two small updates: ok ({worst:.1e})')
    Y2, M2 = Y.clone(), M.clone(); Y2[:, 24:] += 100; M2[:, 24:] = 1; m2, s2 = net(Z, Y2, M2, first); assert torch.equal(m[:, :26], m2[:, :26]) and torch.equal(s[:, :26], s2[:, :26]) and not torch.allclose(m[:, 26:], m2[:, 26:]); print('changing observations from day 24 on changes nothing before day 26: ok')
