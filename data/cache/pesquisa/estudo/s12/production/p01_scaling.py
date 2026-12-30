"""Input scaling stored with the raw city networks: which inputs are dead? Also the learned memory length and weight, and what the exporter would write."""
import os, sys, json, math
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..', '..'); os.chdir(ROOT); sys.path[:0] = [ROOT, os.path.join(ROOT, 's8')]
import numpy as np, torch
for f in ('mc_cru_temp_base_s1_8784', 'mc_cru_temp_base_s1_11664', 'mc_cru_temp_base_s1_14592', 'mc_temp_base_s1_14592'):
    z = torch.load(f's8/{f}.pt', weights_only=False, map_location='cpu'); me, dp, N = z['me'], z['dp'], z['N']; e = z['est']
    dead = [n for n, a, b in zip(N, me, dp) if not (np.isfinite(a) and np.isfinite(b))]
    print(f, 'inputs', len(N), 'dead inputs', dead, 'ey', round(z['ey'], 4), 'half-life d', round(math.log(2) / math.exp(e['ltx'].item()), 1), 'kappa', round(math.exp(e['lka'].item()), 3), 'kw', z['kw'], 'dtype', next(iter(e.values())).dtype)
for f in ('m_cru_temp_base_s1_k0', 'm_cru_temp_longo_s1_k0', 'm_cru_temp_longo_s1_k1', 'm_cru_temp_longo_s1_k2', 'm_cru_temp_longo_s1_k3', 'm_cru_temp_longo_s1_k4'):
    z = torch.load(f's8/{f}.pt', weights_only=False, map_location='cpu'); e = z['est']; print(f, list(z), 'half-life d', round(math.log(2) / math.exp(e['ltx'].item()), 1), 'kappa', round(math.exp(e['lka'].item()), 3), 'first layer', tuple(e['c1.weight'].shape), z['kw'])
# what does the exporter write for a dead input?
import exporta, ma2 as ma
z = torch.load('s8/mc_cru_temp_base_s1_14592.pt', weights_only=False, map_location='cpu'); m = ma.MA(len(z['N']), **{k: v for k, v in z['kw'].items() if k != 'passos'}); m.load_state_dict(z['est']); d = exporta.dicio(m, z['N'], z['me'], z['dp'], z['ey']); s = json.dumps(d); print('exported JSON holds NaN tokens:', s.count('NaN'), 'size', len(s), 'bytes')
try: json.loads(s, parse_constant=lambda c: (_ for _ in ()).throw(ValueError('strict parser refuses ' + c)))
except ValueError as x: print('strict JSON parser:', x)
