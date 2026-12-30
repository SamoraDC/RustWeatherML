"""How long can the shared network stay frozen while only the local memories keep learning? And how optimistic is it on the months it was trained on?

usage: aging.py label seed [columns=plain] [day1=False]
The three networks of lead_cities.py (trained until each four-month block starts) forecast all three blocks. Rows after a network's own block = a network 4 or 8 months old; rows before = months it has seen.
The local memory is honest everywhere: it only holds the past of each day. Descriptive, no decision rule: it sets how often the network must be trained again (production trains the memories alone).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', 's8'), os.path.join(HERE, '..')]
import apprentice_net as N, arnes as A, lead_cities as C, numpy as np, torch
torch.set_num_threads(int(os.environ.get('FIOS', 2))); label, seed = sys.argv[1], int(sys.argv[2]); kw = dict(a.split('=') for a in sys.argv[3:]); columns, day1 = kw.get('columns', 'plain'), kw.get('day1') == 'True'; blocks = A.blocos(meses=4); F = []
for b in range(3):
    saved = torch.load(f'{HERE}/lead_{label}_s{seed}_b{b}.pt', map_location='cpu', weights_only=False); names, me, dp, ey = (saved[k] for k in ('names', 'me', 'dp', 'ey')); X, r, ok, T = C.table(f's5/cid_cru_temp_{columns}.npz', names, me, dp, ey); net = N.MasterApprentice(X.shape[-1] + 1, per_direction=False, **{k: v for k, v in saved['kw'].items() if k not in ('steps', 'lr')}); net.load_state_dict(saved['state']); net.eval()
    whole = lambda l: [torch.from_numpy(q[:, :, l].reshape(14, q.shape[1] // 24, 24, *q.shape[3:])) for q in (X, r, ok)]; out = []
    with torch.no_grad():
        for l in range(3): m, s = C.answer(net, *whole(l), (l + 1) / 2, l + 2, weight=1 / 3, lesson=whole(0) if day1 and l else None); out.append(T['an'][:, :, l] + T['esc'][:, :, l] * ey * m.reshape(14, -1).numpy())
    F.append(np.stack(out, -1))
y = T['y'][:, :, None]; v = np.isfinite(np.stack(F)).all(0) & np.isfinite(y); mae = lambda f, a, b, c=slice(None): float(np.mean([np.abs(y - f)[c, a:b, l][v[c, a:b, l]].mean() for l in range(3)]))
done = np.load(f's8/cid_{label}_s{seed}.npz')['m'] if os.path.exists(f's8/cid_{label}_s{seed}.npz') else None
if done is not None: print('same numbers as the run on the card:', max(float(np.nanmax(np.abs(F[b][:, slice(*blocks[b])] - done[:, slice(*blocks[b])]))) for b in range(3)))
print('MAE, mean of days 1-3, 14 cities. Lines: network trained until the start of block 1, 2, 3. Columns: block 1, 2, 3 (Feb-May, Jun-Sep, Oct-Jan)')
for b in range(3): print(f'network {b + 1}', *[f'{mae(F[b], *q):.4f}' + ('*' if b == j else '') for j, q in enumerate(blocks)], '| Brazil', *[f'{mae(F[b], *q, slice(0, 4)):.4f}' + ('*' if b == j else '') for j, q in enumerate(blocks)])
print('* = as studied (network trained until the block starts); right of it = older network; left of it = months the network has seen')
for name, new, old, q in (('4 months older', F[1], F[0], blocks[1]), ('4 months older', F[2], F[1], blocks[2]), ('8 months older', F[2], F[0], blocks[2])):
    g = A.ganho_t(np.abs(y - old)[:, slice(*q)].mean(-1), np.abs(y - new)[:, slice(*q)].mean(-1)); print(f'cost of a network {name}, block starting at hour {q[0]}:', {k: (round(float(z), 3) if np.isscalar(z) else z) for k, z in g.items()})
for j, b in ((0, 1), (0, 2), (1, 2)): print(f'optimism on seen months: network {b + 1} on block {j + 1}: {100 * (1 - mae(F[b], *blocks[j]) / mae(F[j], *blocks[j])):+.2f} %')
