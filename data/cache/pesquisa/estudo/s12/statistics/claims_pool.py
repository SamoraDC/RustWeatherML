"""C1, C2, C3 and C6 recomputed with own code, plus the same questions asked of the RAW version (the production candidate).
At the end the study's own function is called once, only to compare."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import numpy as np

m = C.meta()
ok, cell = m['ok'], m['cell']
L = C.load
mean = lambda *n: np.mean([L(x) for x in n], 0)
ARMS = {
    'filter': L('filter'), 'rawmean': L('rawmean'),
    'treesL1 x3': mean('treel1_s1', 'treel1_s2', 'treel1_s3'), 'treesL1 s1': L('treel1_s1'),
    'treesL2 x3': mean('treel2_s1', 'treel2_s2', 'treel2_s3'),
    'MA filter x3': mean('ma_s1', 'ma_s2', 'ma_s3'), 'MA filter s1': L('ma_s1'), 'MA filter long s1': L('ma_long_s1'),
    'MA raw s1': L('raw_s1'), 'MA raw long s1': L('raw_long_s1'),
    'no memory s1': L('nomem_s1'), 'wide global s1': L('abl_grande'), 'two-stage s1': L('abl_duas'), 'linear directions s1': L('abl_linear'),
}
PAIRS = [('C1', 'treesL1 x3', 'MA filter x3'), ('C1 one seed', 'treesL1 s1', 'MA filter s1'), ('C1 against squared-error trees', 'treesL2 x3', 'MA filter x3'),
         ('C1 for RAW, one seed each', 'treesL1 s1', 'MA raw s1'), ('C1 for RAW 1800 steps', 'treesL1 s1', 'MA raw long s1'), ('C1 for RAW 1800 steps, trees x3', 'treesL1 x3', 'MA raw long s1'), ('filter version 1800 steps', 'treesL1 s1', 'MA filter long s1'),
         ('RAW against filter version', 'MA filter s1', 'MA raw s1'), ('RAW against filter version, 1800 steps', 'MA filter long s1', 'MA raw long s1'),
         ('C2', 'no memory s1', 'MA filter s1'), ('C2 wide global', 'no memory s1', 'wide global s1'), ('C2 wide -> memory', 'wide global s1', 'MA filter s1'),
         ('C3', 'two-stage s1', 'MA filter s1'), ('two-stage against no memory', 'no memory s1', 'two-stage s1'), ('two-stage against trees', 'treesL1 s1', 'two-stage s1'), ('no memory against trees', 'treesL1 s1', 'no memory s1'), ('filter alone against MA x3', 'filter', 'MA filter x3')]
out = {}
print(f"{'question':42} {'gain in MAE, two-way cells x weeks':40} better at   p")
for name, a, b in PAIRS:
    r = C.paired_pool(ARMS[a], ARMS[b], ok, cell)
    # pooled version: ratio of sums, one 8-degree cell = one vote, and bootstrap
    la, lb = (C.weekly(np.where(ok, np.abs(ARMS[k]), 0)) for k in (a, b))
    pooled = 100 * (1 - lb.sum() / la.sum())
    bs = C.pigeonhole(la, lb, cell, np.arange(la.shape[1]), reps=1000)
    out[name] = dict(a=a, b=b, pooled=pooled, boot=np.percentile(bs, [2.5, 97.5]), **{k: v for k, v in r.items()})
    print(f"{name:42} {C.show(r)}  boot [{np.percentile(bs, 2.5):+.2f}; {np.percentile(bs, 97.5):+.2f}]  pooled {pooled:+.2f}  {100 * r['better']:.0f}%  {r['p']:.1e}")

# share of the memory's gain that a wider global network recovers, with its own interval
la, lw, lb = (C.weekly(np.where(ok, np.abs(ARMS[k]), 0)) for k in ('no memory s1', 'wide global s1', 'MA filter s1'))
rng = np.random.default_rng(3)
_, i1 = np.unique(cell, return_inverse=True)
Q, S = i1.max() + 1, []
for _ in range(2000):
    wc = np.bincount(rng.integers(0, Q, Q), minlength=Q)[i1].astype(float)
    wt = np.bincount(rng.integers(0, 52, 52), minlength=52).astype(float)
    A, W, B = la @ wt, lw @ wt, lb @ wt
    k = (A > 0) & (wc > 0)
    S.append((wc[k] * (1 - W[k] / A[k])).sum() / (wc[k] * (1 - B[k] / A[k])).sum())
A, W, B = la.sum(1), lw.sum(1), lb.sum(1)
sh = (1 - W / A).mean() / (1 - B / A).mean()
print(f'share of the memory gain recovered by the wide global network {100 * sh:.0f} % [{100 * np.percentile(S, 2.5):.0f}; {100 * np.percentile(S, 97.5):.0f}]')
out['share recovered'] = dict(share=sh, ci=np.percentile(S, [2.5, 97.5]))

# compare with the study's own function (only here)
sys.path.insert(0, C.ROOT)
import arnes as A_
f = lambda e: C.weekly(np.where(ok, np.abs(e), 0))
for name, a, b in PAIRS[:1] + PAIRS[9:10] + PAIRS[12:13]:
    g = A_.ganho_pool(f(ARMS[a]), f(ARMS[b]), cell)
    print('study function', name, g['ganho'], g['ic'], '| own', C.show(out[name], 3))
C.record('claims_pool', out)
