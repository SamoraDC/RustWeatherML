"""The saved networks as plain numpy (inference only). export() is run once with torch on the CPU; everything else needs no torch."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib import *
def export(tag, label, seed=1):
    import torch
    v = 'temp' if tag == 'filt' else 'cru_temp'
    for k in range(5): e = torch.load(f'{ROOT}/s8/m_{v}_{label}_s{seed}_k{k}.pt', map_location='cpu', weights_only=False); np.savez(f'{C}/net_{tag}_{label}_{k}.npz', **{n: t.numpy() for n, t in e['est'].items()})
silu = lambda x: x / (1 + np.exp(-x)); softplus = lambda x: np.logaddexp(0, x)
class Net:
    def __init__(s, tag, label, k): s.w = dict(np.load(f'{C}/net_{tag}_{label}_{k}.npz')); s.p = s.w['lin.bias'].shape[0] - 1
    def body(s, z):
        w = s.w; h = silu(z @ w['c1.weight'].T + w['c1.bias']); h = h + silu(h @ w['c2.weight'].T + w['c2.bias']); o = h @ w['sai.weight'].T + w['sai.bias']; l = z @ w['lin.weight'].T + w['lin.bias']
        return h, o[..., 0] + l[..., 0], (o[..., 2:] + l[..., 1:]), softplus(o[..., 1] + .5413) + .05
if __name__ == '__main__':
    for tag, label in (('filt', 'sem_aprendiz'), ('filt', 'base'), ('raw', 'base'), ('raw', 'longo'), ('filt', 'longo')): export(tag, label)
    m = meta('filt'); Z = arr('Z', 'filt', True); P = np.load(f'{ROOT}/s8/p_temp_sem_aprendiz_s1.npz')['P']
    for k, (tr, te) in enumerate(m['folds']): h, f, ph, sg = Net('filt', 'sem_aprendiz', k).body(np.asarray(Z[te[:12]][:, DAY2:])); print('fold', k, 'numpy against the saved forecast, largest difference', np.abs(f - P[te[:12], ..., 0]).max(), np.abs(sg - P[te[:12], ..., 1]).max(), 'directions', ph.shape[-1])
