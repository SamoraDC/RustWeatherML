"""Own scoring code of the statistics audit. Nothing here imports the study's scoring functions (arnes.ganho_pool, arnes.ganho_t).
Pool layout: [541 stations, 365 days of year 2 (day 0 = 2025-02-01), 8 three-hour slots]. City layout: [14, 17544 hours, 3 leads].
Errors are observation minus forecast, in C."""
import datetime as dt
import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
DATA = os.path.join(ROOT, '..', 'dados')
CACHE = os.path.join(HERE, 'cache')
ORIGIN = dt.datetime(2024, 2, 1)
DAY2 = 366  # first day of year 2 (2025-02-01)
CITIES = ['Sao Paulo', 'Rio', 'SJ Campos', 'Campinas', 'New York', 'Los Angeles', 'London', 'Berlin', 'Oslo', 'Tokyo', 'Shanghai', 'Chongqing', 'Nanjing', 'Dubai']


def path(*a):
    return os.path.join(ROOT, *a)


def load(name):
    """error array of one pool arm from the cache written by build_errors.py"""
    return np.load(os.path.join(CACHE, name + '.npy'))


def meta():
    return dict(np.load(os.path.join(CACHE, 'meta.npz'), allow_pickle=False))


def weekly(x, days=7):
    """[station, day, slot] -> [station, block] sums over whole blocks of `days` days (last incomplete block dropped)"""
    n = x.shape[1] // days
    return x[:, :n * days].reshape(x.shape[0], n, -1).sum(2)


def two_way(a, b, g1, g2, weight=None, one_way=None):
    """a, b [unit, time] summed losses. Statistic = weighted mean over units of 100 (1 - B_i / A_i).
    Delta method + two-way cluster variance (V1 + V2 - V12), labels g1 per unit and g2 per time column. one_way: 'unit' or 'time' keeps one side only.
    Returns dict(gain, lo, hi, se, p (one sided), n units, clusters)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    k = a.sum(1) > 0
    a, b, g1 = a[k], b[k], np.asarray(g1)[k]
    w = np.ones(len(a)) if weight is None else np.asarray(weight, float)[k]
    w = w / w.sum()
    A, B = a.sum(1), b.sum(1)
    gi = 100 * (1 - B / A)
    g = float((w * gi).sum())
    T = a.shape[1]
    # influence of cell (i, t): derivative of g with respect to the mass in week t of station i, plus the between-station part spread over the weeks
    inf = w[:, None] * (-100 * (b - (B / A)[:, None] * a) / A[:, None] + (gi - g)[:, None] / T)
    u1, i1 = np.unique(g1, return_inverse=True)
    u2, i2 = np.unique(np.asarray(g2), return_inverse=True)
    C, W = len(u1), len(u2)
    m = np.zeros((C, W))
    tmp = np.zeros((C, T))
    np.add.at(tmp, i1, inf)
    np.add.at(m.T, i2, tmp.T)
    v1 = (m.sum(1) ** 2).sum() * C / max(C - 1, 1)
    v2 = (m.sum(0) ** 2).sum() * W / max(W - 1, 1)
    v12 = (m ** 2).sum()
    if one_way == 'unit':
        v, df = v1, C - 1
    elif one_way == 'time':
        v, df = v2, W - 1
    else:
        v, df = max(v1 + v2 - v12, v1, v2), min(C, W) - 1
    se = float(np.sqrt(v))
    q = stats.t.ppf(.975, df)
    return dict(gain=g, lo=g - q * se, hi=g + q * se, se=se, p=float(stats.t.sf(g / se, df)) if se > 0 else float('nan'), units=int(k.sum()), c1=C, c2=W, better=float((gi > 0).mean()), median=float(np.median(gi)), gi=gi, keep=k)


def show(r, d=2):
    return f"{r['gain']:+.{d}f}% [{r['lo']:+.{d}f}; {r['hi']:+.{d}f}]"


def paired_pool(ea, eb, ok, cell, loss=np.abs, days=7, weight=None, g2=None, one_way=None):
    """ea, eb error arrays, ok mask; loss applied element-wise"""
    ok = ok & np.isfinite(ea) & np.isfinite(eb)
    la = np.where(ok, loss(np.where(ok, ea, 0)), 0.)
    lb = np.where(ok, loss(np.where(ok, eb, 0)), 0.)
    A, B = weekly(la, days), weekly(lb, days)
    return two_way(A, B, cell, np.arange(A.shape[1]) if g2 is None else g2, weight, one_way)


def pigeonhole(a, b, g1, g2, reps=2000, seed=0, stat=None):
    """bootstrap that redraws clusters of units and clusters of time independently. Statistic: equal-weight mean of the units' relative gains."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    k = a.sum(1) > 0
    a, b, g1 = a[k], b[k], np.asarray(g1)[k]
    _, i1 = np.unique(g1, return_inverse=True)
    _, i2 = np.unique(np.asarray(g2), return_inverse=True)
    C, W = i1.max() + 1, i2.max() + 1
    out = np.empty(reps)
    for r in range(reps):
        wc = np.bincount(rng.integers(0, C, C), minlength=C)[i1].astype(float)
        wt = np.bincount(rng.integers(0, W, W), minlength=W)[i2].astype(float)
        A, B = a @ wt, b @ wt
        q = (A > 0) & (wc > 0)
        out[r] = 100 * (wc[q] * (1 - B[q] / A[q])).sum() / wc[q].sum()
    return out


def crps_normal(e, s):
    """CRPS of N(m, s) at y, with e = y - m"""
    from scipy.special import erf
    z = e / s
    return s * (z * erf(z / np.sqrt(2)) + 2 * np.exp(-z * z / 2) / np.sqrt(2 * np.pi) - 1 / np.sqrt(np.pi))


def month_of_day(n=365, start=dt.date(2025, 2, 1)):
    return np.array([(start + dt.timedelta(days=i)).month for i in range(n)])


def km(a, b, c, d):
    a, b, c, d = map(np.radians, (a, b, c, d))
    return 6371 * 2 * np.arcsin(np.sqrt(np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2))


def record(name, obj):
    """results of the audit, one json file per script, inside this folder only"""
    os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
    def f(o):
        if isinstance(o, dict):
            return {str(k): f(v) for k, v in o.items() if k not in ('gi', 'keep')}
        if isinstance(o, (list, tuple)):
            return [f(v) for v in o]
        if isinstance(o, np.ndarray):
            return f(o.tolist())
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        return o
    with open(os.path.join(HERE, 'out', name + '.json'), 'w') as h:
        json.dump(f(obj), h, indent=1)
