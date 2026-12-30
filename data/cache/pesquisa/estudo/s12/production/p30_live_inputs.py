"""Can the live job give the network the inputs of the study? (1) station temperature: src/data/observations.rs re-implemented line by line on the live system's own METAR cache (files that end before 2025-12-04) against the study's observations.
(2) forecasts: the live system's cached API answers against explora_ms, field by field, with the unit each one needs."""
import os, sys, time, csv, glob, json, re; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
import datetime as dt
C = os.path.join(ROOT, '..', '..'); epoch = dt.datetime(1970, 1, 1); H0 = int((dt.datetime(2024, 2, 1) - epoch).total_seconds() // 3600)
EST = ['SBSP', 'SBRJ', 'SBSJ', 'SBKP', 'NYC', 'LAX', 'EGLC', 'EDDB', None, 'RJTT', 'ZSSS', 'ZUCK', 'ZSNJ', 'OMDB']
files = [f for f in sorted(glob.glob(f'{C}/metar/*.csv')) if re.findall(r'\d{4}-\d\d-\d\d', f)[1] <= '2025-12-03']; print('METAR cache files used', [os.path.basename(f) for f in files])
R = {e: [] for e in EST if e}
for f in files:
    for q in csv.DictReader(open(f)):
        if q['station'] in R:
            try: t = float(q['tmpc'])
            except ValueError: t = np.nan
            m = int((dt.datetime.strptime(q['valid'], '%Y-%m-%d %H:%M') - epoch).total_seconds() // 60); R[q['station']].append((m, t))
last = int((dt.datetime(2025, 12, 3) - dt.datetime(2024, 2, 1)).total_seconds() // 3600); obs = np.load(f'{A.R}/explora_ms/obs.npy')[..., 0][:, :last]
print('station: hours in both, only live, only study | mean difference, share equal within .06 C, largest difference | share of whole degrees in the study')
for c, e in enumerate(EST):
    if e is None: continue
    out = np.full(last, np.nan); dist = np.full(last, 10 ** 9)
    for m, t in sorted(set(R[e])):
        near = (m + 30) // 60; gap = abs(m - near * 60); i = near - H0
        if 0 <= i < last and np.isfinite(t) and gap <= 20 and gap < dist[i]: dist[i] = gap; out[i] = t
    prev = None
    for i in np.flatnonzero(np.isfinite(out)):  # drop_spikes
        if prev is not None and i - prev == 1 and abs(out[i] - out[prev]) > 15: out[i] = np.nan
        else: prev = i
    a, b = out, obs[c]; both = np.isfinite(a) & np.isfinite(b); d = a[both] - b[both]; w = b[np.isfinite(b)]
    print(f'  {A.CID[c]:20} {both.sum():6d} {int((np.isfinite(a) & ~np.isfinite(b)).sum()):4d} {int((~np.isfinite(a) & np.isfinite(b)).sum()):4d} | {d.mean():+.4f} {(np.abs(d) < .06).mean():.4f} {np.abs(d).max():.2f} | {(np.abs(w - np.round(w)) < .01).mean():.2f}')
print('forecast fields: live cache (one file per city, 2025-04-24 to 2025-08-13) against explora_ms'); a0 = A.hora(2025, 4, 24); fld = {'dew_point_2m': 'I_dew', 'cloud_cover': 'I_cloud', 'wind_speed_10m': 'I_ws', 'wind_direction_10m': 'I_wd', 'wind_gusts_10m': 'I_gust', 'pressure_msl': 'I_pres', 'shortwave_radiation': 'I_rad'}
S = {k: np.load(f'{A.R}/explora_ms/{k}.npy', mmap_mode='r') for k in ('T', *fld.values(), 'G_cape', 'G_cloud')}
def series(j, k): return np.array([np.nan if v is None else v for v in j[k]], np.float32)
worst = {}
for c in (0, 4, 8, 13):
    j = json.load(open(glob.glob(f'{C}/nwp/temp_{A.CID[c]}_2025-04-24_2025-08-13.json')[0]))['hourly']; n = len(j['time'])
    for l in range(3):
        for m, name in enumerate(A.M7): d = np.abs(series(j, f'temperature_2m_previous_day{l + 1}_{name}') - S['T'][c, a0:a0 + n, l, m]); worst['T'] = max(worst.get('T', 0), np.nanmax(d))
    for g, F in (('icon', fld), ('gfs', {'cape': 'G_cape', 'cloud_cover': 'G_cloud'})):
        j = json.load(open(glob.glob(f'{C}/nwp/{g}_{A.CID[c]}_2025-04-24_2025-08-13.json')[0]))['hourly']
        for v, k in F.items():
            for l in range(3): x = series(j, f'{v}_previous_day{l + 1}') / (3.6 if v in ('wind_speed_10m', 'wind_gusts_10m') else 1); d = np.abs(x - S[k][c, a0:a0 + n, l, 0]); worst[k] = max(worst.get(k, 0), np.nanmax(d))
print('  largest absolute difference after dividing wind speed and gust by 3.6:', {k: round(float(v), 5) for k, v in worst.items()})
