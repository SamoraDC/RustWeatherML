"""Rewrites the expected answers of tests/fixtures/master.json with the training code (PyTorch, exact variance). The network, the inputs and the targets of the file stay as they are."""
import json, math, os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE]
import apprentice_net as N, torch
path = os.path.join(HERE, *['..'] * 5, 'tests', 'fixtures', 'master.json'); j = json.load(open(path)); n = j['network']; k = len(n['inputs']); H = n['first']['rows']; p = n['skip']['rows'] - 1
net = N.MasterApprentice(k, H=H, p=p, drop=0.0, spread='sum', per_direction=False).double().eval()
with torch.no_grad():
    for layer, name in ((net.c1, 'first'), (net.c2, 'second'), (net.out, 'out'), (net.lin, 'skip')): layer.weight.copy_(torch.tensor(n[name]['weights']).reshape(layer.weight.shape)); layer.bias.copy_(torch.tensor(n[name]['bias']))
    net.log_kappa.fill_(math.log(n['kappa'])); net.log_slow.fill_(math.log(-math.log(n['keep']))); row = torch.tensor([d['rows'] for d in j['days']], dtype=torch.float64); y = [[t for t in d['target']] for d in j['days']]
    z = ((row - torch.tensor(n['mean'])) / torch.tensor(n['scale'])).clamp(-5, 5)[None]; Y = torch.tensor([[0. if t is None else t / n['unit'] for t in d] for d in y], dtype=torch.float64)[None]; M = torch.tensor([[t is not None for t in d] for d in y], dtype=torch.float64)[None]; mean, spread = net(z, Y, M, delay=2)
old = [(d['mean'], d['spread']) for d in j['days']]
for d, m, s in zip(j['days'], mean[0] * n['unit'], spread[0] * n['unit']): d['mean'], d['spread'] = m.tolist(), s.tolist()
print('largest change of the mean', max(abs(a - b) for (o, _), d in zip(old, j['days']) for a, b in zip(o, d['mean'])), 'of the spread', max(abs(a - b) for (_, o), d in zip(old, j['days']) for a, b in zip(o, d['spread'])))
if '--write' in sys.argv: json.dump(j, open(path, 'w'))
