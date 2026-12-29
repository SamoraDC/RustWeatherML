"""C4 and C5 at the 14 cities by local solar hour and by weather regime of the error; Holm inside each table."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE]
import cities as M, common as C, numpy as np
from cities import E, F, y, gain, S, BR, ALL, H0
LON = np.array([-46.63, -43.2, -45.88, -47.06, -74.0, -118.24, -.13, 13.4, 10.75, 139.69, 121.47, 106.55, 118.8, 55.27]); loc = (np.arange(y.shape[1])[None] + LON[:, None] / 15) % 24; loc = np.broadcast_to(loc[..., None], M.ok.shape); out = {}
net = np.load(C.path('l1', 'arr', 'rede_fixo_v3_s1.npy'))[:, H0:]; E['v3 + net'] = y - .5 * (F['v3 x3'] + net)
for t, a, b in (('RAW alone against v3', 'v3 x3', 'raw seen'), ('blend against v3', 'v3 x3', 'v3 + raw'), ('blend against v3 + ordinary network', 'v3 + net', 'v3 + raw'), ('RAW unseen against v3', 'v3 x3', 'raw unseen')):
    print(t)
    for u in range(0, 24, 4): k = (loc >= u) & (loc < u + 4); r, h = gain(a, b, mask=k), gain(a, b, BR, mask=k); out[f'{t} {u}'] = dict(all=[r['gain'], r['lo'], r['hi']], brazil=[h['gain'], h['lo'], h['hi']]); print(f'   {u:2}-{u + 4:2} h  all {S(r)}  Brazil {S(h)}')
C.record('cities_hours', out)
