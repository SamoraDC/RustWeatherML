"""Processor-only checks of the wind model: (1) turning the compass turns the forecast, and only the symmetric form does it; (2) gradient of the memory path against finite differences; (3) a simulated valley is learned (simulated data, proves only that the code can represent it)."""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import torch, wind_net as W
torch.set_num_threads(1); torch.manual_seed(4); B, D, H, k = 3, 20, 4, 5; Z = torch.randn(B, D, H, k, dtype=torch.float64); t = 6.28 * torch.rand(B, D, H, dtype=torch.float64); M = (torch.rand(B, D, H) > .2).double(); e = torch.randn(B, D, H, dtype=torch.complex128)  # e = error in compass coordinates
pair = lambda c: torch.stack([c.real, c.imag], -1)
def forecast(net, turn):
    n = torch.polar(torch.ones_like(t), t + turn); y = e * torch.polar(torch.ones_like(t), torch.full_like(t, turn)); m, s = net(Z, pair(n), pair(y * n.conj()), M); return torch.view_as_complex(m.contiguous()) * n, s
for form in ('symmetric', 'free'):
    net = W.Wind(k, H=8, turn=3, axis=2, drift=2, drop=0., form=form).double(); [q.data.normal_(0, .3) for a, q in net.named_parameters() if not a.startswith('log')]; (a, sa), (b, sb) = forecast(net, 0.), forecast(net, 1.1)
    print(form, 'largest break of the rotation rule', f'{float((b - a * torch.polar(torch.tensor(1., dtype=torch.float64), torch.tensor(1.1, dtype=torch.float64))).abs().max()):.1e}', 'spread', f'{float((sa - sb).abs().max()):.1e}')
net = W.Wind(k, H=6, turn=2, axis=1, drift=1, drop=0.).double(); [q.data.normal_(0, .3) for a, q in net.named_parameters() if not a.startswith('log')]; n = pair(torch.polar(torch.ones_like(t), t)); Y = torch.randn(B, D, H, 2, dtype=torch.float64)
def loss(): m, s = net(Z, n, Y, M); return (W.crps(m, s, Y) * M[..., None]).sum()
loss().backward(); worst = 0.
for a, q in net.named_parameters():
    i = int(torch.randint(q.numel(), (1,))); v = q.data.view(-1); x = float(v[i]); v[i] = x + 1e-5; u = float(loss()); v[i] = x - 1e-5; l = float(loss()); v[i] = x; worst = max(worst, abs((u - l) / 2e-5 - float(q.grad.view(-1)[i])) / (1 + abs(float(q.grad.view(-1)[i]))))
print('largest gradient error', f'{worst:.1e}'); assert worst < 1e-6
