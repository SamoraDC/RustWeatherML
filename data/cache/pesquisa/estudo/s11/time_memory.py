"""Where the time of one training step goes, old memory against the one-half-life version, and whether both give the same numbers. A few seconds on the card."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE]
import apprentice_net as N, fast_memory as F, torch
dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else 'cuda'); B, D, H, p, k = (48, int(os.environ.get('DAYS', 600)), 8, 32, 61) if dev.type == 'cuda' else (3, 60, 8, 32, 61); torch.manual_seed(0); kind = torch.float32 if dev.type == 'cuda' else torch.float64
phi0, w0, r0 = torch.randn(B, D, H, p, device=dev, dtype=kind) * .3, torch.rand(B, D, H, device=dev, dtype=kind), torch.randn(B, D, H, device=dev, dtype=kind); alive = (torch.arange(D, device=dev)[None] >= torch.randint(0, D // 2, (B, 1), device=dev)).to(kind); gm, gv = torch.randn(2, B, D, H, device=dev, dtype=kind)
sync = torch.cuda.synchronize if dev.type == 'cuda' else (lambda: None)
def run(new, n=4):
    for q in range(n):
        phi, w, r = (x.clone().requires_grad_() for x in (phi0, w0, r0)); slow = torch.tensor(0.005, device=dev, dtype=kind, requires_grad=True); rate = torch.zeros(p, device=dev, dtype=kind); sync(); a = time.time()
        m, v = F.Memory.apply(phi, w, r, slow, alive, 2) if new else N.Memory.apply(phi, w, r, rate, slow, alive, 2); sync(); b = time.time(); (m * gm + v * gv).sum().backward(); sync(); c = time.time()
    return [m.detach(), v.detach(), phi.grad, w.grad, r.grad, slow.grad], b - a, c - b
old, new = (run(True, 3) if len(sys.argv) > 2 else run(False, 3)), run(True, 3); print(f'old forward {1e3 * old[1]:.1f} ms backward {1e3 * old[2]:.1f} ms | new forward {1e3 * new[1]:.1f} ms backward {1e3 * new[2]:.1f} ms'); print('largest relative differences: mean, share, d phi, d w, d r, d slow', [f'{float((a - b).abs().max() / a.abs().max()):.1e}' for a, b in zip(old[0], new[0])])
if dev.type == 'cuda':
    z = torch.randn(B, D, H, k, device=dev); net = N.MasterApprentice(k, per_direction=False).to(dev); [net.trunk(z)[0].sum().backward() for _ in range(2)]; sync(); a = time.time(); sum(q.sum() for q in net.trunk(z)).backward(); sync(); print(f'network forward and backward {1e3 * (time.time() - a):.1f} ms')
    S = torch.eye(p, device=dev).expand(B, D, p, p).clone(); torch.linalg.cholesky_ex(S); sync(); a = time.time(); L = torch.linalg.cholesky_ex(S).L; sync(); b = time.time(); X = torch.linalg.solve_triangular(L, torch.randn(B, D, p, 9, device=dev), upper=False); sync(); print(f'factor {1e3 * (b - a):.1f} ms, one triangular solve {1e3 * (time.time() - b):.1f} ms')
