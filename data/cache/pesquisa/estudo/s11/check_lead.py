"""The clean rewrite must give the numbers of the first program when it is asked for the same thing (product spread, no extra stations). Toy data, processor only."""
import os, sys, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', 's8'), os.path.join(HERE, '..')]; os.environ['CUDA_VISIBLE_DEVICES'] = ''; warnings.simplefilter('ignore')
import lead_cities as new, numpy as np, torch
import lead_ma as old
torch.set_num_threads(2); g = torch.Generator().manual_seed(3); S = lambda *n: torch.randn(*n, generator=g); a = [dict(Z=S(9, 40, 8, 5), Y=S(9, 40, 8), M=(S(9, 40, 8) > -1).float()), dict(Z=S(4, 3, 40, 8, 5), Y=S(4, 3, 40, 8), M=(S(4, 3, 40, 8) > -1).float())]
F = [dict(**a[0], lote=6, atraso=2, lead=0.), dict(**a[1], lote=3, atraso=3, lead=1.)]; G = [dict(**a[0], batch=6, delay=2, lead=0.), dict(**a[1], batch=3, delay=3, lead=1.)]
m = old.treina(F, 6, passos=25, sem=5); n = new.train(G, 6, steps=25, seed=5, spread='product'); z = torch.cat([a[0]['Z'], torch.zeros(9, 40, 8, 1)], -1); p, q = m(z, a[0]['Y'], a[0]['M'], atraso=3), n(z, a[0]['Y'], a[0]['M'], delay=3)
d = max(float((x - w).abs().max()) for x, w in zip(p, q)); print('largest difference between the two programs after 25 steps', d); assert d < 1e-4
x = np.arange(2 * 48 * 3 * 2).reshape(2, 48, 3, 2); f = new.phases(x, 1); assert f.shape == (2, 3, 2, 8, 2) and (f[1, 2, 1, 3] == x[1, 24 + 9 + 2, 1]).all(); print('phases in the right place')
