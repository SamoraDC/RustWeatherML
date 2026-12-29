"""Expected answers for the Rust tests tests/raw.rs and tests/workshop.rs, computed by the code of the study with the inputs of the daily job (H-M24) and one memory per lead. usage: make_pupil_fixtures.py raw.json workshop.json
The artificial city is defined by the formulas below, repeated word for word in tests/common/city.rs, so the files only hold a small random network and the answers.

workshop.json  network  60 inputs, two layers of 6, 4 directions
               honest   forecasts of past days at every lead: the memory of day D at lead l holds the days up to D - l - 2
               live     issued at hour `now` (observations after it hidden): the memory holds every complete day, whatever the lead
"""
import json, math, os, sys, warnings
os.environ['CUDA_VISIBLE_DEVICES'] = ''; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', 's8'), os.path.join(HERE, '..')]
import apprentice_net as N, issue_view as V, lead_cities as C, numpy as np, torch
warnings.simplefilter('ignore'); torch.set_num_threads(2); n, tau = 100 * 24, 2 * np.pi; i = np.arange(n); lat, lon = np.array([-23.627]), np.array([-46.655]); f32 = lambda x: np.asarray(x, np.float32); day = np.sin(tau * i / 24)
def temperature(l): return np.stack([f32(np.where((m == 3) & (i % 97 == 0) | (m == 6) & (i < 500), np.nan, 20 + 6 * day + 3 * np.sin(tau * i / 240) + 0.25 * ((i * 7 + m * 13 + l * 5) % 11) - 1.2 + 0.1 * m * l)) for m in range(7)], -1)
def rain(l): return np.stack([f32(np.where((i * 13 + m * 7 + l) % 17 == 0, 1.5, 0.0)) for m in range(7)], -1)
station = f32(np.where((i % 29 == 0) | np.isin(i % 24, (3, 4, 5)), np.nan, 20.7 + 6.5 * np.sin(tau * (i - 1) / 24) + 3 * np.sin(tau * i / 240) + 0.3 * ((i * 11) % 7) - 1))
Z, P = [], []
for l in range(3):
    T = temperature(l)[None]; dew = f32(12 + 2 * np.sin(tau * i / 100) + 0.1 * l + 9 * (i % 53 == 0)); cloud = f32((i * 17 + l * 9) % 101); speed = f32(3 + (i * 5 + l) % 23); toward = f32((i * 31 + 10 * l) % 360); gust = f32(1.7 * (3 + (i * 5 + l) % 23)); pressure = f32(1013 + 6 * np.sin(tau * i / 150) + l); sun = f32(np.maximum(0, 800 * np.sin(tau * (i - 6) / 24))); cape = f32((i * 3) % 900); other_cloud = f32((i * 23) % 101)
    ws = f32(speed / 3.6); r = np.radians(toward); t = T[0, :, 2]; seven = lambda x: np.repeat(f32(x)[None, :, None], 7, -1); rh = 100 * np.exp(17.625 * dew / (243.04 + dew) - 17.625 * t / (243.04 + t))
    Z.append(dict(T=T, RH=seven(rh), U=seven(-ws * np.sin(r)), V=seven(-ws * np.cos(r)), G=seven(gust / 3.6), C=cloud[None], PR=seven(pressure), SR=sun[None], CAPE=cape[None], CG=other_cloud[None])); P.append(rain(l)[None])
def rows(y): q = [V.inputs(Z, P, y[None], lat, lon, l, 'live') for l in range(3)]; return np.stack([a[0][0] for a in q], 1), q[0][1], np.stack([a[2][0] for a in q], 1)          # [hour, lead, input], names, base [hour, lead]
X, names, base = rows(station); clean = lambda x: [None if not np.isfinite(q) else round(float(q), 6) for q in x]
picks = [dict(hour=int(h), lead=l, x=clean((*X[h, l], (l + 1) / 2))) for l in range(3) for h in (40, 400, 777, *range(1500, n, 83))]; json.dump(dict(names=names + ['lead'], rows=picks), open(sys.argv[1], 'w'))

torch.manual_seed(5); me, dp, unit = np.nanmean(X[400:], (0, 1)), np.nanstd(X[400:], (0, 1)) + 1e-3, 1.9; me, dp = f32(me), f32(dp); net = N.MasterApprentice(len(names) + 1, H=6, p=4, drop=0.0, per_direction=False, half=20.0).eval()
with torch.no_grad():
    for q in net.parameters():
        if q.dim() == 2: q.copy_(torch.randn_like(q) * 0.15)
net = net.double()
def answers(y, delay):
    """mean and spread [hour, lead] in degrees; `delay(lead)` = days between a target day and the newest day in the memory"""
    x, _, b = rows(y); z = torch.from_numpy(np.nan_to_num(np.clip((x - me) / dp, -5, 5)).astype(np.float64)); r = (y[:, None] - b) / unit; ok = np.isfinite(r); daily = lambda a, l: torch.from_numpy(np.asarray(a[:, l], np.float64)).reshape(1, n // 24, 24, *a.shape[2:]); view = lambda l: [daily(a, l) for a in (z.numpy(), np.nan_to_num(r), ok)]
    with torch.no_grad(): out = [C.answer(net, *view(l), (l + 1) / 2, delay(l), weight=1 / 3) for l in range(3)]
    return np.stack([b[:, l] + unit * m.reshape(-1).numpy() for l, (m, _) in enumerate(out)], 1), np.stack([unit * s.reshape(-1).numpy() for _, s in out], 1)
mean, spread = answers(station, lambda l: l + 2); say = lambda h, l, m, s: dict(hour=int(h), lead=l, value=round(float(m[h, l]), 6), spread=round(float(s[h, l]), 6)); honest = [say(h, l, mean, spread) for l in range(3) for h in range(5, n, 71)]
now = 1931; hidden = np.where(i > now, np.nan, station).astype(np.float32); today = now // 24; live = []
for ahead in range(4):  # target day = today + ahead, newest complete day = today - 1
    m, s = answers(hidden, lambda l: ahead + 1); live += [say(h, l, m, s) for h in range(max(now + 1, (today + ahead) * 24), (today + ahead + 1) * 24, 5) for l in range(3)]
layer = lambda q: dict(rows=q.weight.shape[0], weights=[float(np.float32(v)) for v in q.weight.detach().reshape(-1)], bias=[float(np.float32(v)) for v in q.bias.detach()])
json.dump(dict(network=dict(inputs=names + ['lead'], mean=[float(v) for v in me] + [0.0], scale=[float(v) for v in dp] + [1.0], unit=unit, kappa=net.log_kappa.exp().item(), keep=math.exp(-net.log_slow.exp().item()), first=layer(net.c1), second=layer(net.c2), out=layer(net.out), skip=layer(net.lin)), honest=honest, now=now, live=live), open(sys.argv[2], 'w'))
print(len(picks), 'rows of inputs;', len(honest), 'honest and', len(live), 'live forecasts;', os.path.getsize(sys.argv[1]), os.path.getsize(sys.argv[2]), 'bytes'); print('MAE of the models', np.nanmean(abs(station[:, None] - base), 0).round(3), 'of the small network', np.nanmean(abs(station[:, None] - mean), 0).round(3), 'spread', spread.mean(0).round(3), 'share of the memory in the forecast', np.abs(mean - base).mean().round(3))
