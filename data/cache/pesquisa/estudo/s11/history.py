"""Two rival sets of history columns for the raw-input version, both computed only from fields the live system already downloads (H-P3, H-P4).

light   eight physical columns of physics.py fed with ICON humidity, wind and radiation, the mean of ICON and GFS clouds, and the rain and
        temperature of the models; the height term is left out because it needs the height of each model's grid cell
plain   nine sums and means of the last hours without any physical formula: what the same information is worth to the network on its own
"""
import numpy as np

import physics as F

LIGHT = F.NAMES[:8]
PLAIN = ['temp_24h', 'temp_max_24h', 'temp_min_24h', 'sun_24h', 'cloud_24h', 'wind_24h', 'humidity_24h', 'rain_24h', 'rain_72h']


def mean_models(x):
    """Mean over the models without AIFS, whose archived rain and clouds hold impossible values."""
    ok = np.isfinite(x[..., :6])
    return np.where(ok.any(-1), np.where(ok, x[..., :6], 0).sum(-1) / np.maximum(ok.sum(-1), 1), np.nan)


def fields(Z, P, wind_seen):
    """Common inputs from the dictionary of motor2 (Z) and the rain of every model (P)."""
    cloud = np.stack([Z['C'], Z['CG']], -1)
    ok = np.isfinite(cloud)
    cloud = np.where(ok.any(-1), np.where(ok, np.clip(cloud, 0, 100), 0).sum(-1) / np.maximum(ok.sum(-1), 1), np.nan) / 100
    f = dict(T=np.nanmean(Z['T'], -1), RH=np.clip(Z['RH'][..., 2], 1, 100), u=Z['U'][..., 2], v=Z['V'][..., 2], cloud=cloud,
             rain=mean_models(np.clip(P, 0, 60)), S=Z['SR'], wind_seen=wind_seen)
    return {k: np.asarray(x, np.float64) for k, x in f.items()} | dict(U=np.hypot(f['u'], f['v']).astype(np.float64))


def light(Z, P, wind_seen, lat, lon, elev, known):
    f = fields(Z, P, wind_seen)
    return F.columns(V=None, lat=lat, lon=lon, elev=elev, cell=elev, known=known, **f)[..., :8]


def plain(Z, P, wind_seen, lat, lon, elev, known):
    f = fields(Z, P, wind_seen)
    day = lambda x: F._window(x, 24, 12)
    out = [day(f['T']), F._highest(f['T'], 24), -F._highest(-f['T'], 24), day(f['S']), day(f['cloud']), day(f['U']), day(f['RH']),
           day(f['rain']) * 24, F._window(f['rain'], 72, 36) * 72]
    return np.stack([x.astype(np.float32) for x in out], -1)
