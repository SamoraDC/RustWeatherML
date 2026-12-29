"""City bed: 14 cities, hourly, days 1-3, all of year 2, models frozen at the end of January 2025.
  new    lead-aware master-apprentice trained with the cities' own past (raw + nine plain columns, s11/lead_raw_plain_s1_b0.pt): the production candidate
  v3     the study's replica of the production trees (p13_v3_model.py)          blend  half and half          base   mean of the available models
A stress changes the arrays the live job downloads (D); every input of both models is rebuilt from them."""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
sys.path.insert(0, os.path.join(ROOT, 's11'))
import fast, history as H, lightgbm as lgb
import apprentice_net as N11

KEYS = ['T', 'obs', 'P', 'I_dew', 'I_cloud', 'I_ws', 'I_wd', 'I_gust', 'I_pres', 'I_rad', 'G_cape', 'G_cloud']
MODEL = {n: i for i, n in enumerate(('ecmwf', 'gfs', 'icon', 'gem', 'jma', 'mf', 'aifs'))}
OFF = (DAY2 - 45) * 24  # the v3 table needs at most 28 + 3 days of past
SOL = A.sol


def load():
    D = {k: np.array(v, np.float32) for k, v in A.carrega('explora_ms', chaves=KEYS).items() if k in KEYS}; D['y'] = D.pop('obs')[..., 0]; return D


def to_Z(D, l):
    """the dictionary of motor2.cidades(l), only the ICON slot of the physical fields"""
    q = lambda k: D[k][:, :, l, 0]; T = D['T'][:, :, l]; ws, wd = q('I_ws'), np.radians(q('I_wd')); td = q('I_dew'); three = lambda x: np.stack([np.full_like(x, np.nan)] * 2 + [x], -1)
    rh = 100 * np.exp(17.625 * td / (243.04 + td) - 17.625 * T[..., 2] / (243.04 + T[..., 2])); return dict(T=T, RH=three(rh), U=three(-ws * np.sin(wd)), V=three(-ws * np.cos(wd)), G=three(q('I_gust')), PR=three(q('I_pres')), C=q('I_cloud'), SR=q('I_rad'), CAPE=q('G_cape'), CG=q('G_cloud'))


class Models:
    def __init__(s, new='s11/lead_raw_plain_s1_b0.pt'):
        z = torch.load(new, weights_only=False, map_location='cpu'); s.net = N11.MasterApprentice(len(z['names']) + 1, per_direction=False, **{k: v for k, v in z['kw'].items()}); s.net.load_state_dict(z['state']); s.net.eval(); s.me, s.dp, s.ey, s.names = z['me'], z['dp'], float(z['ey']), z['names']
        s.v3 = lgb.Booster(model_file=f'{CACHE}/v3like_8784.txt'); s.clean = {}

    def inputs(s, D, l, rows=None):
        Z = to_Z(D, l); y = D['y']; rows = np.tile(np.arange(HOURS), (14, 1)) if rows is None else rows; X, m = fast.features(Z, y, A.LAT, A.LON, rows, 24 * (l + 1)); C = H.plain(Z, D['P'][:, :, l], None, A.LAT, A.LON, A.ELEV.astype(float), 24 * (l + 1)); return np.concatenate([X, np.take_along_axis(C, rows[..., None], 1)], -1), m

    def standard(s, X, l): return np.concatenate([np.nan_to_num(np.clip((X - s.me) / s.dp, -5, 5)), np.full((*X.shape[:-1], 1), (l + 1) / 2)], -1).astype(np.float32)

    def table_v3(s, D):
        W = {('obs' if k == 'y' else k): (v[:, OFF:, None] if k == 'y' else v[:, OFF:]) for k, v in D.items() if k != 'P'}; A.sol = lambda n, la, lo: tuple(q[:, OFF:OFF + n] for q in SOL(HOURS, la, lo))
        try: X, names, mu = A.tabela_v3(W)
        finally: A.sol = SOL
        return X[:, YEAR2 - OFF:], names, mu[:, YEAR2 - OFF:]

    def run(s, D, first=DAY2, clip=None, gain=None):
        """forecasts of year 2 [city, hour, lead]. first: first day whose inputs changed (earlier rows are taken from the clean run)."""
        out = {}; days = np.tile(np.arange(DAY2, DAYS), (14, 1)); R = {k: [] for k in ('new', 'base', 'sd')}
        for l in range(3):
            if first is None or l not in s.clean: X, m = s.inputs(D, l)
            else:
                X, m = (q.copy() for q in s.clean[l]); rows = np.tile(np.arange(first * 24, HOURS), (14, 1)); x, v = s.inputs(D, l, rows); X[:, first * 24:], m[:, first * 24:] = x, v
            if l not in s.clean: s.clean[l] = (X.copy(), m.copy())
            r = (D['y'] - m) / s.ey; ok = np.isfinite(r); sh = lambda q: q.reshape(14, DAYS, 24, *q.shape[2:]); u, sd = forward_days(s.net, sh(s.standard(X, l)), sh(np.nan_to_num(r)), sh(ok.astype(np.float32)), days, delay=l + 2, weight=1 / 3, clip=clip, kind='new', gain=gain, batch=7)
            R['base'].append(m[:, YEAR2:]); R['new'].append(m[:, YEAR2:] + u.reshape(14, -1) * s.ey); R['sd'].append(sd.reshape(14, -1) * s.ey)
        out = {k: np.stack(v, -1) for k, v in R.items()}; X, _, mu = s.table_v3(D); out['v3'] = mu + s.v3.predict(X.reshape(-1, X.shape[-1]), num_threads=2).reshape(mu.shape); out['blend'] = (out['v3'] + out['new']) / 2; return {k: v.astype(np.float32) for k, v in out.items()}


def excess(truth, clean, stress, mask, arms=('base', 'v3', 'new', 'blend')):
    """% of MAE added by the stress on the masked hours [city, hour], and how much better the blend is than v3 there"""
    ok = mask[..., None] & np.isfinite(truth)[..., None]; r = {}
    for a in arms: e0, e1 = (np.where(ok, np.abs(truth[..., None] - q[a]), np.nan) for q in (clean, stress)); r[a] = 100 * (np.nansum(e1) / np.nansum(e0) - 1)
    f = lambda q, a: np.nansum(np.where(ok, np.abs(truth[..., None] - q[a]), 0)); r['blend_v3_clean'] = 100 * (1 - f(clean, 'blend') / f(clean, 'v3')); r['blend_v3_stress'] = 100 * (1 - f(stress, 'blend') / f(stress, 'v3')); r['new_v3_stress'] = 100 * (1 - f(stress, 'new') / f(stress, 'v3')); return r
