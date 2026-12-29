"""Are the months of the confirmation (Feb-Sep) the favourable ones for Brazil? Cities (claimed version and final recipe) and the 292 Brazilian pool stations. Differences are post hoc: two-sided p."""
import os, sys, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, numpy as np
with contextlib.redirect_stdout(io.StringIO()): import fair_cities as FC; from fair_cities import M
from cities import E, F, y, gain, S, BR, ALL, H0
from scipy import stats
out = {}; mon = np.repeat(C.month_of_day(), 24)[None, :, None] * np.ones(M.ok.shape, int); dry = (mon >= 2) & (mon <= 9); fin = np.load(C.path('s8', 'cid_raw_plain_s1.npz'))['m'][:, H0:]; v3 = F['v3 x3']; E['final'] = y - fin; E['v3 + final'] = y - .5 * (v3 + fin); E['v3 + net v3 x3'] = y - .5 * (v3 + F['net v3 x3'])
for t, a, b in (('claimed blend', 'v3 x3', 'v3 + raw'), ('claimed RAW alone', 'v3 x3', 'raw seen'), ('final blend', 'v3 x3', 'v3 + final'), ('final alone', 'v3 x3', 'final'), ('final blend against v3 + ordinary network', 'v3 + net v3 x3', 'v3 + final')):
    for w, cs in (('14 cities', ALL), ('Brazil', BR), ('other ten', np.arange(4, 14))): p, q = gain(a, b, cs, mask=dry), gain(a, b, cs, mask=~dry); d = p['gain'] - q['gain']; se = np.hypot(p['se'], q['se']); pv = 2 * stats.t.sf(abs(d) / se, 50); out[f'{t} {w}'] = [p['gain'], q['gain'], d, pv]; print(f'{t:42}{w:10} Feb-Sep {S(p)}  Oct-Jan {S(q)}  difference {d:+.2f} (p {pv:.3f})')
z = gain('v3 x3', 'v3 + final', BR)
print('final blend in Brazil by month:', {int(m): round(gain('v3 x3', 'v3 + final', BR, mask=mon == m)['gain'], 2) for m in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1)}); print('final alone in Brazil by month:', {int(m): round(gain('v3 x3', 'final', BR, mask=mon == m)['gain'], 2) for m in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1)})
m_ = C.meta(); ok, cell = m_['ok'], m_['cell']; inm = (m_['net'] == 'inmet')[:, None, None]; mo = np.broadcast_to(C.month_of_day()[None, :, None], ok.shape); dr = (mo >= 2) & (mo <= 9); z_ = np.load(C.path('s11', 'pool_cru_temp_plain_s1.npz')); plain = C.load('rawmean') - z_['P'][..., 0] * float(z_['ey'])
for t, a, b in (('INMET: trees s1 -> RAW + plain', C.load('treel1_s1'), plain), ('INMET: trees s1 -> RAW 1800', C.load('treel1_s1'), C.load('raw_long_s1')), ('INMET: C1 x3', np.mean([C.load(f'treel1_s{k}') for k in (1, 2, 3)], 0), np.mean([C.load(f'ma_s{k}') for k in (1, 2, 3)], 0))): p, q = C.paired_pool(a, b, ok & inm & dr, cell), C.paired_pool(a, b, ok & inm & ~dr, cell); d = p['gain'] - q['gain']; pv = 2 * stats.norm.sf(abs(d) / np.hypot(p['se'], q['se'])); out[t] = [p['gain'], q['gain'], d, pv]; print(f"{t:42} Feb-Sep {S(p)}  Oct-Jan {S(q)}  difference {d:+.2f} (p {pv:.3f}, clusters treated as independent)")
C.record('season', out)
