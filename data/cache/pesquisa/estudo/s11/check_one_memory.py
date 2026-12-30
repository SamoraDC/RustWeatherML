"""Checks of the single-memory version of lead_cities.py on random numbers, on the processor. usage: check_one_memory.py path/to/lead_cities.py
1 without a lesson the answer is the one of the studied code   2 a lesson equal to the rows themselves gives the same answer   3 the targets of the forecast rows never reach the memory   4 lessons newer than the delay change nothing"""
import importlib.util, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', 's8'), os.path.join(HERE, '..')]
import torch; spec = importlib.util.spec_from_file_location('lead_new', sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L); torch.manual_seed(0); torch.set_num_threads(1)
B, D, H, k = 2, 40, 8, 6; z, z1 = torch.randn(2, B, D, H, k, dtype=torch.float64); y, y1 = torch.randn(2, B, D, H, dtype=torch.float64); m, m1 = (torch.rand(2, B, D, H, dtype=torch.float64) > .2).double(); net = L.N.MasterApprentice(k + 1, H=16, p=5, per_direction=False).double().eval()
with torch.no_grad(): [q.add_(0.3 * torch.randn_like(q)) for q in net.parameters() if q.dim() == 2]
gap = lambda a, b: max(float((p - q).abs().max()) for p, q in zip(a, b)); plain = net(torch.cat([z, torch.full_like(z[..., :1], .5)], -1), y, m, delay=3, weight=1 / 3)
print('1 no lesson equals the studied code', gap(plain, L.answer(net, z, y, m, .5, 3, weight=1 / 3))); print('2 own rows as lesson', gap(plain, L.answer(net, z, y, m, .5, 3, weight=1 / 3, lesson=(z, y, m))))
a = L.answer(net, z, y, m, 1., 3, lesson=(z1, y1, m1)); print('3 other targets for the forecast rows', gap(a, L.answer(net, z, 9 * y + 5, m, 1., 3, lesson=(z1, y1, m1))), '(other lesson:', round(gap(a, L.answer(net, z, y, m, 1., 3, lesson=(z1, y1 + 1, m1))), 3), ')')
late = y1.clone(); late[:, 28:] += 7; b = L.answer(net, z, y, m, 1., 3, lesson=(z1, late, m1)); print('4 lessons of day 28 and later: change up to day 30', gap([q[:, :31] for q in a], [q[:, :31] for q in b]), 'from day 31 on', round(gap([q[:, 31:] for q in a], [q[:, 31:] for q in b]), 3))
