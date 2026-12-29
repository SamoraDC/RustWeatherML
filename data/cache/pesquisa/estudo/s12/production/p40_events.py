"""Excess error by days since the stress began: 100 (MAE with stress / MAE without - 1), same stations, days and hours. 95 % interval: bootstrap over the 8-degree cells.
usage: p40_events.py [scenario files, default all]"""
import glob, os, sys; import numpy as np, json
C = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache'); clean = np.load(f'{C}/pool_clean.npz'); cell = clean['cell']; u = np.unique(cell); B = np.random.default_rng(0).integers(0, len(u), (2000, len(u))); G = (cell[None] == u[:, None]).astype(float); ARMS = ('base', 'trees', 'ma18', 'ma6', 'ma18_c3', 'ma18_c2')
BINS = [(0, 2), (2, 7), (7, 14), (14, 30), (30, 60), (60, 90), (90, 130)]
def sums(a, b, d): ok = np.isfinite(a) & np.isfinite(b); return G @ np.where(ok, a, 0)[:, d].sum((1, 2)), G @ np.where(ok, b, 0)[:, d].sum((1, 2))
def ratio(x, y): v = 100 * (y.sum() / x.sum() - 1); s = 100 * (y[B].sum(1) / x[B].sum(1) - 1); return v, *np.percentile(s, [2.5, 97.5])
def main(files):
    rows = []
    for f in files:
        name = os.path.basename(f)[5:-4]
        if name.startswith('clean'): continue
        z = np.load(f); print(f'\n{name}'); print('  days since the start      ' + ''.join(f'{f"{a}-{b}":>9}' for a, b in BINS) + '   all 130 days')
        for a in [q for q in ARMS if q in z.files]:
            v = [ratio(*sums(clean[a], z[a], slice(*b))) for b in BINS]; w = ratio(*sums(clean[a], z[a], slice(None))); print(f'  {a:8} excess %          ' + ''.join(f'{q[0]:+9.2f}' for q in v) + f'   {w[0]:+.2f} [{w[1]:+.2f}; {w[2]:+.2f}]'); rows.append(dict(name=name, arm=a, bins=[[round(float(t), 3) for t in q] for q in v], all=[round(float(t), 3) for t in w]))
        v = [ratio(*sums(z['trees'], z['ma18'], slice(*b))) for b in BINS]; w = ratio(*sums(z['trees'], z['ma18'], slice(None))); print('  ma18 lower than trees by %' + ''.join(f'{-q[0]:+9.2f}' for q in v) + f'   {-w[0]:+.2f} [{-w[2]:+.2f}; {-w[1]:+.2f}]')
        weeks = np.array([[ratio(*sums(clean[a], z[a], slice(7 * k, 7 * k + 7)))[0] for k in range(18)] for a in ('trees', 'ma18', 'ma6')])
        for a, q in zip(('trees', 'ma18', 'ma6'), weeks): print(f'  {a:6} week by week ' + ' '.join(f'{t:+.1f}' for t in q))
    json.dump(rows, open(os.path.join(C, '..', 'out', 'events.json'), 'w'))
if __name__ == '__main__': main([f'{C}/pool_{a}.npz' for a in sys.argv[1:]] or sorted(glob.glob(f'{C}/pool_*.npz')))
