"""Expected inputs of the shared network for the Rust test tests/raw.rs, computed by the code of the study. usage: make_raw_fixture.py output.json
The artificial city is defined by the formulas below, repeated word for word in the Rust test, so the file only holds the answers."""
import json, os, sys, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', 's8'), os.path.join(HERE, '..')]
import crua, history as H, numpy as np
warnings.simplefilter('ignore'); n, tau = 100 * 24, 2 * np.pi; i = np.arange(n); lat, lon, elev = np.array([-23.627]), np.array([-46.655]), np.array([802.0]); f32 = lambda x: np.asarray(x, np.float32)
day = np.sin(tau * i / 24)
def temperature(l): return np.stack([f32(np.where((m == 3) & (i % 97 == 0) | (m == 6) & (i < 500), np.nan, 20 + 6 * day + 3 * np.sin(tau * i / 240) + 0.25 * ((i * 7 + m * 13 + l * 5) % 11) - 1.2 + 0.1 * m * l)) for m in range(7)], -1)
def rain(l): return np.stack([f32(np.where((i * 13 + m * 7 + l) % 17 == 0, 1.5, 0.0)) for m in range(7)], -1)
station = f32(np.where((i % 29 == 0) | np.isin(i % 24, (3, 4, 5)), np.nan, 20.7 + 6.5 * np.sin(tau * (i - 1) / 24) + 3 * np.sin(tau * i / 240) + 0.3 * ((i * 11) % 7) - 1))
rows = []
for l in range(3):
    T = temperature(l)[None]; dew = f32(12 + 2 * np.sin(tau * i / 100) + 0.1 * l + 9 * (i % 53 == 0)); cloud = f32((i * 17 + l * 9) % 101); speed = f32(3 + (i * 5 + l) % 23); toward = f32((i * 31 + 10 * l) % 360); gust = f32(1.7 * (3 + (i * 5 + l) % 23)); pressure = f32(1013 + 6 * np.sin(tau * i / 150) + l); sun = f32(np.maximum(0, 800 * np.sin(tau * (i - 6) / 24))); cape = f32((i * 3) % 900); other_cloud = f32((i * 23) % 101)
    ws = f32(speed / 3.6); r = np.radians(toward); u, v = f32(-ws * np.sin(r)), f32(-ws * np.cos(r)); t = T[0, :, 2]; seven = lambda x: np.repeat(f32(x)[None, :, None], 7, -1); rh = 100 * np.exp(17.625 * dew / (243.04 + dew) - 17.625 * t / (243.04 + t))
    Z = dict(T=T, RH=seven(rh), U=seven(u), V=seven(v), G=seven(gust / 3.6), C=cloud[None], PR=seven(pressure), SR=sun[None], CAPE=cape[None], CG=other_cloud[None]); O = np.repeat(station[None, :, None], 8, -1)
    X, names, base, scale, y = crua.atributos_crus('temp', Z, lat, lon, O, 24 * (l + 1)); assert (scale == 1).all(); X = np.concatenate([X, H.plain(Z, rain(l)[None], O[..., 2].astype(np.float64), lat, lon, elev, 24 * (l + 1))], -1)[0]
    for h in (40, 400, 777, *range(1500, n, 83)): rows.append(dict(hour=int(h), lead=l, x=[None if not np.isfinite(q) else round(float(q), 6) for q in (*X[h], (l + 1) / 2)]))
json.dump(dict(names=names + H.PLAIN + ['lead'], rows=rows), open(sys.argv[1], 'w')); print(len(rows), 'rows of', len(names) + len(H.PLAIN) + 1, 'missing', sum(q is None for r in rows for q in r['x']), os.path.getsize(sys.argv[1]), 'bytes'); print(dict(zip(names + H.PLAIN, rows[-1]['x'])))
