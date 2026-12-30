"""Expected answers for tests/master.rs and tests/workshop.rs, computed by the PyTorch code of the study in double precision. usage: fixtures.py [--write]
The numbers of the test networks come from the generator `Dice` (splitmix64), repeated in the tests, so the files hold only the answers."""
import json, math, os, sys, warnings
os.environ['CUDA_VISIBLE_DEVICES'] = ''; HERE = os.path.dirname(os.path.abspath(__file__)); S = os.path.join(HERE, '..'); sys.path[:0] = [os.path.join(S, d) for d in ('s11', 's8', '')]
import numpy as np, torch
class Dice:
    M = 2**64 - 1
    def __init__(s, seed): s.s = seed
    def roll(s):
        s.s = (s.s + 0x9E3779B97F4A7C15) & s.M; z = s.s; z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & s.M; z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & s.M; return z ^ (z >> 31)
    def unit(s): return (s.roll() >> 40) / 2**24
def load(net, k, seed, log_slow, log_worth, size=.2):
    """fills a MasterApprentice(k, H=64, p=32) with the numbers of the Rust test, in the order of `plan`"""
    d = Dice(seed); take = lambda n: np.array([np.float32(np.float32(size) * (np.float32(d.unit()) - np.float32(.5))) for _ in range(n)], np.float64)
    with torch.no_grad():
        for layer, i, o in ((net.c1, k, 64), (net.c2, 64, 64), (net.out, 64, 34), (net.lin, k, 33)): layer.weight.copy_(torch.from_numpy(take(i * o).reshape(i, o).T.copy())); layer.bias.copy_(torch.from_numpy(take(o)))
        net.log_slow.fill_(float(np.float32(log_slow))); net.log_kappa.fill_(float(np.float32(log_worth)))
    return net
if __name__ == '__main__':
    import apprentice_net as N
    root = os.path.join(HERE, *['..'] * 5, 'tests', 'fixtures'); path = os.path.join(root, 'master.json'); j = json.load(open(path)); n = j.pop('network', j); mean, scale, unit = n['mean'], n['scale'], n['unit']
    net = load(N.MasterApprentice(4, drop=0., per_direction=False).double().eval(), 4, 11, -1.5, -1.2); z = ((torch.tensor([d['rows'] for d in j['days']], dtype=torch.float64) - torch.tensor(mean)) / torch.tensor(scale)).clamp(-5, 5)[None]; y = [d['target'] for d in j['days']]
    Y = torch.tensor([[0. if t is None else t / unit for t in d] for d in y], dtype=torch.float64)[None]; M = torch.tensor([[t is not None for t in d] for d in y], dtype=torch.float64)[None]
    with torch.no_grad(): m, s = net(z, Y, M, delay=2)
    for d, a, b in zip(j['days'], m[0] * unit, s[0] * unit): d['mean'], d['spread'] = [round(v, 7) for v in a.tolist()], [round(v, 7) for v in b.tolist()]
    if '--write' in sys.argv: json.dump(dict(mean=mean, scale=scale, unit=unit, days=j['days']), open(path, 'w'))
    print('master: first day', j['days'][0]['mean'][:3], 'last day', j['days'][-1]['mean'][:3])
    # the artificial city of tests/common/city.rs, code of s11/make_pupil_fixtures.py with the new network
    src = open(os.path.join(S, 's11', 'make_pupil_fixtures.py')).read(); src = src[src.index('import apprentice_net'):]; src = src[:src.index('picks = ')] + src[src.index('torch.manual_seed(5)'):src.index('layer = lambda')]
    a = src.index('net = N.MasterApprentice'); b = src.index('net = net.double()'); src = src[:a] + 'net = load(N.MasterApprentice(len(names) + 1, drop=0., per_direction=False).double().eval(), len(names) + 1, 5, math.log(math.log(2) / 20), math.log(.3))\n' + src[b + len('net = net.double()'):]
    exec(src); out = dict(mean=[round(float(v), 6) for v in me] + [0.], scale=[round(float(v), 6) for v in dp] + [1.], unit=unit, honest=honest, now=now, live=live)
    if '--write' in sys.argv: json.dump(out, open(os.path.join(root, 'workshop.json'), 'w'))
    print('workshop:', len(honest), 'honest and', len(live), 'live forecasts; MAE of the small network', np.nanmean(abs(station[:, None] - mean), 0).round(3), 'of the models', np.nanmean(abs(station[:, None] - base), 0).round(3), 'spread', spread.mean(0).round(3))
