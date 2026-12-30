"""Shared code of the production-stress audit. CPU only, exploration tier only, nothing is written outside s12/production.

Pool bed   : pool stations, 0-6 h forecasts, 3-hourly slots, raw networks of the fold that never saw the region of the station.
City bed   : 14 cities, hourly, days 1-3, raw networks trained on the pool only (cities never seen).
Features are always recomputed by the study's own function (s8/crua.py), from raw arrays that a stress may have altered.
"""
import json, math, os, sys, time, warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
os.chdir(ROOT)
sys.path[:0] = [ROOT, os.path.join(ROOT, 's8')]
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import torch

import arnes as A
import crua
import dados_ma as D
import ma2 as ma
import motor2 as M2
import piscina as Q

warnings.simplefilter('ignore')
torch.set_num_threads(int(os.environ.get('FIOS', '2')))
CACHE, OUT = os.path.join(HERE, 'cache'), os.path.join(HERE, 'out')
YEAR2 = A.hora(2025, 2, 1)
DAY2 = YEAR2 // 24
HOURS = 17544
DAYS = HOURS // 24
RAW = f'{A.R}/linhas_pool/cru_temp_p3/'
NAMES = json.load(open(RAW + 'nomes.json'))


def scaling():
    """mean, scale and unit exactly as s8/dados_ma.carrega computes them"""
    f = CACHE + '/scaling.npz'
    if not os.path.exists(f):
        y, h = np.load(RAW + 'y.npy'), np.load(RAW + 'h.npy')
        X = np.load(RAW + 'X.npy', mmap_mode='r')
        tr = h < D.LIM * 24
        a = np.asarray(X[np.flatnonzero(tr)[::9]])
        np.savez(f, me=np.nanmean(a, 0), dp=np.nanstd(a, 0) + 1e-6, ey=float(y[tr].std()))
    z = np.load(f)
    return z['me'], z['dp'], float(z['ey'])


def network(path, k=50):
    z = torch.load(path, weights_only=False, map_location='cpu')
    m = ma.MA(k, **{q: v for q, v in z['kw'].items() if q in ('H', 'p', 'queda', 'pesos')})
    m.load_state_dict(z['est'])
    return m.eval()


def pool_stations():
    """indices of the usable stations in the order of the table, folds, cells, 3-hour phase of every station"""
    J = Q.info()
    use = np.flatnonzero(J['usa'])
    s = np.load(RAW + 's.npy', mmap_mode='r')
    U = np.unique(np.asarray(s))
    F, cell = D.folds(U)
    phase = {int(q): (i % 20) % 3 for i, q in enumerate(use)}
    return J, U, F, cell, phase


class Pool:
    """a batch of pool stations with everything the features need"""

    def __init__(s, ix, J, phase):
        s.ix = np.asarray(ix)
        s.lat, s.lon = J['lat'][s.ix], J['lon'][s.ix]
        s.Z, s.O = M2.camada('explora_pool', s.ix)
        s.Z = {k: np.array(v, np.float32) for k, v in s.Z.items()}
        s.phase = np.array([phase[int(q)] for q in s.ix])
        h = np.arange(HOURS).reshape(DAYS, 24)
        s.pick = np.stack([h[:, p::3] for p in s.phase])  # [station, day, slot] -> hour

    def slots(s, x):
        """[station, hour, ...] -> [station, day, slot, ...]"""
        return np.stack([x[j][s.pick[j]] for j in range(len(s.ix))])


def raw_features(Z, lat, lon, O, L=24):
    X, N, m, esc, y = crua.atributos_crus('temp', Z, lat, lon, O, L)
    assert N == NAMES
    return X, m, y


def scale(X, sc):
    me, dp, _ = sc
    return np.nan_to_num(np.clip((X - me) / dp, -5, 5)).astype(np.float32)


def forward(net, Z, Y, M, delay=2, weight=1., window=None, ini=None, dtype=torch.float32, batch=16, parts=False):
    """same as ma2.MA.forward on the CPU, plus `window`: the memory of day D holds only the days D-window .. D-delay.
    Y in units of ey. Returns mean, spread (and baseline, directions, sigma when parts)."""
    out = []
    net = net.to(dtype)
    with torch.no_grad():
        for a in range(0, len(Z), batch):
            z, y, k = (torch.from_numpy(np.asarray(q[a:a + batch])).to(dtype) for q in (Z, Y, M))
            f, ph, sg = net.tronco(z)
            B, Dn, H, p = ph.shape
            w = torch.exp(net.lka) * k * weight / sg ** 2
            if ini is not None:
                w = w * (torch.arange(Dn)[None] >= torch.as_tensor(ini[a:a + batch])[:, None])[..., None]
            r = (y - f) * k
            pw = ph * w[..., None]
            G, c = pw.mT @ ph, (pw.mT @ r[..., None])[..., 0]
            e = torch.arange(Dn)
            age = e[:, None] - delay - e[None]
            Ga = torch.where(age >= 0, torch.exp(-torch.exp(net.ltx) * age.clamp(min=0).to(dtype)), torch.zeros((), dtype=dtype))
            if window is not None:
                Ga = Ga * (e[:, None] - e[None] <= window)
            S = (Ga @ G.reshape(B, Dn, p * p)).reshape(B, Dn, p, p)
            b = Ga @ c
            Lc = torch.linalg.cholesky(S + torch.eye(p, dtype=dtype))
            d = torch.cholesky_solve(b[..., None], Lc)[..., 0]
            u = torch.linalg.solve_triangular(Lc, ph.mT, upper=False)
            mean = f + (ph @ d[..., None])[..., 0]
            sd = sg * torch.sqrt(1 + (u * u).sum(-2))
            out.append([q.numpy() for q in ((mean, sd, f, ph, sg, d, S) if parts else (mean, sd))])
    return [np.concatenate(q) for q in zip(*out)]


def days_since(day, start):
    return day - start


def log(name, **k):
    """own results file; the study's ledger is not touched"""
    with open(OUT + '/results.jsonl', 'a') as f:
        f.write(json.dumps(dict(name=name, **k), default=float) + '\n')


def forward_days(net, Z, Y, M, days, delay=2, weight=1., clip=None, floor_days=None, batch=25, kind='old', gain=None):
    """memory solved only for the wanted days [station, nd]. Same numbers as forward(). Y in units of ey.
    clip : residuals beyond clip x sigma are pulled back to that size before they enter the memory (a guard)
    gain : optional [station, day] multiplier of the memory weight (0 = the day is not learned)
    kind : 'old' = s8/ma2.py network, 'new' = s11/apprentice_net.py network (exact variance)"""
    out = []; Hs = Z.shape[2]
    with torch.no_grad():
        for a in range(0, len(Z), batch):
            z, y, k = (torch.from_numpy(np.asarray(q[a:a + batch], np.float32)) for q in (Z, Y, M)); dd = torch.from_numpy(np.asarray(days[a:a + batch])).long()
            f, ph, sg = (net.tronco if kind == 'old' else net.trunk)(z); B, Dn, H, p = ph.shape
            kappa, slow = (net.lka, net.ltx) if kind == 'old' else (net.log_kappa, net.log_slow)
            w = torch.exp(kappa) * k * weight / sg ** 2; r = (y - f) * k
            if clip is not None: r = torch.clamp(r, -clip * sg, clip * sg)
            if gain is not None: w = w * torch.from_numpy(np.asarray(gain[a:a + batch], np.float32))[..., None]
            pw = ph * w[..., None]; G, c = (pw.mT @ ph).reshape(B, Dn, p * p), (pw.mT @ r[..., None])[..., 0]; e = torch.arange(Dn)[None, None]; age = dd[..., None] - delay - e
            Ga = torch.where(age >= 0, torch.exp(-torch.exp(slow) * age.clamp(min=0).float()), torch.zeros(()))
            S = (Ga @ G).reshape(B, -1, p, p); b = Ga @ c; L = torch.linalg.cholesky(S + torch.eye(p)); d = torch.cholesky_solve(b[..., None], L)[..., 0]
            ix = dd[..., None]; fd = torch.gather(f, 1, ix.expand(-1, -1, H)); sd = torch.gather(sg, 1, ix.expand(-1, -1, H)); pd = torch.gather(ph, 1, ix[..., None].expand(-1, -1, H, p)); u = torch.linalg.solve_triangular(L, pd.mT, upper=False); v = (u * u).sum(-2)
            out.append(((fd + (pd @ d[..., None])[..., 0]).numpy(), (sd * torch.sqrt(1 + v) if kind == 'old' else torch.sqrt(sd ** 2 + v)).numpy()))
    return [np.concatenate(q) for q in zip(*out)]
