"""Physical columns in which stations are known to answer the same weather differently (H-P2).

Every column uses forecasts of the same lead at the target hour or earlier hours (24 h windows look back in valid time) and, for the
wind scale only, wind observed up to `known` hours before the target hour. Constants come from the literature and were fixed before
any score was read; none is fitted.

calm       night x (1 - U/Umin): below a minimum wind the air near the ground decouples (Van de Wiel et al. 2012)
cooling    long-wave loss accumulated since sunset, 8 h memory (De Wekker and Whiteman 2006)
rain_cool  rain x (temperature - wet bulb)
sea_u/v    day x land-sea contrast x wind components: the station learns the direction that cools it
sun_night  night x clearness of the last 24 h: stored heat released after sunset
snow_sun, snow_cool   snow on the ground, rebuilt from forecast rain and temperature
lapse      height of the station above the grid cell x (6.5 K/km used by the provider - rate expected in this weather)
"""
import datetime as dt

import numba as nb
import numpy as np

NAMES = ['calm', 'cooling', 'rain_cool', 'sea_u', 'sea_v', 'sun_night', 'snow_sun', 'snow_cool', 'lapse']


@nb.njit(cache=True)
def _memory(x, tau):
    """Exponential memory of tau hours along axis 1; missing values count as 0."""
    q = np.exp(-1.0 / tau)
    y = np.empty_like(x)
    for s in range(x.shape[0]):
        a = 0.0
        for t in range(x.shape[1]):
            v = x[s, t]
            a = q * a + (1 - q) * (v if np.isfinite(v) else 0.0)
            y[s, t] = a
    return y


@nb.njit(cache=True)
def _snow(rain, temp):
    """Snow water (mm): falls below 1 C, melts 4 mm per day and degree above 0 C."""
    y = np.empty_like(temp)
    for s in range(temp.shape[0]):
        a = 0.0
        for t in range(temp.shape[1]):
            c = temp[s, t] if np.isfinite(temp[s, t]) else 10.0
            p = rain[s, t] if np.isfinite(rain[s, t]) else 0.0
            a = max(0.0, a + (p if c < 1.0 else 0.0) - max(c, 0.0) * 4.0 / 24.0)
            y[s, t] = a
    return y


def _window(x, w, least=1):
    """Mean of the last w hours, target hour included; NaN where fewer than `least` values exist."""
    ok = np.isfinite(x)
    c = np.cumsum(np.pad(np.where(ok, x, 0.0), ((0, 0), (1, 0))), 1)
    n = np.cumsum(np.pad(ok, ((0, 0), (1, 0))), 1)
    i = np.arange(x.shape[1]) + 1
    j = np.maximum(i - w, 0)
    k = n[:, i] - n[:, j]
    return np.where(k >= least, (c[:, i] - c[:, j]) / np.maximum(k, 1), np.nan)


@nb.njit(cache=True)
def _highest(x, w):
    y = np.full_like(x, np.nan)
    for s in range(x.shape[0]):
        for t in range(x.shape[1]):
            m = -np.inf
            for q in range(max(0, t - w + 1), t + 1):
                if x[s, q] > m:
                    m = x[s, q]
            if np.isfinite(m):
                y[s, t] = m
    return y


def sun(hours, lat, lon, start=dt.date(2024, 2, 1)):
    """Sine of the solar elevation [station, hour]."""
    h = np.arange(hours)
    doy = np.array([(start + dt.timedelta(days=int(k))).timetuple().tm_yday for k in range(hours // 24 + 1)])[h // 24]
    dec = np.radians(23.44) * np.sin(2 * np.pi * (doy - 80) / 365.25)
    solar = (h[None] % 24 + lon[:, None] / 15) % 24
    la = np.radians(lat)[:, None]
    return np.sin(la) * np.sin(dec)[None] + np.cos(la) * np.cos(dec)[None] * np.cos(np.pi / 12 * (solar - 12))


def columns(T, RH, U, V, cloud, rain, S, u, v, wind_seen, lat, lon, elev, cell, known=24):
    """All inputs [station, hour]: temperature C, humidity %, mean wind speed m/s (U = speed over the models, V unused), cloud 0-1, rain mm/h,
    solar radiation W/m2, wind components of the reference model (m/s), observed wind speed; elev and cell heights in m. Returns [station, hour, column]."""
    n = T.shape[1]
    se = sun(n, lat, lon)
    night = (se < 0).astype(np.float64)
    day = 1 - night
    clear_sky = (0.75 + 2e-5 * elev[:, None]) * 1361 * np.clip(se, 0, None)
    S = np.where(np.isfinite(S), S, 0.0)
    rh = np.clip(RH, 5, 99)
    g = np.log(rh / 100) + 17.625 * T / (243.04 + T)
    dew = 243.04 * g / (17.625 - g)
    e = 6.112 * np.exp(17.625 * dew / (243.04 + dew))
    kelvin = T + 273.15
    loss = 5.67e-8 * kelvin**4 * (1 - cloud) * (1 - 1.24 * (e / kelvin) ** (1 / 7))
    # wind on the scale of the station: observed over forecast, last 60 days known at issue time
    both = np.isfinite(wind_seen) & np.isfinite(U)
    c = lambda x: np.cumsum(np.pad(np.where(both, x, 0.0), ((0, 0), (1, 0))), 1)
    a, b, m = c(wind_seen), c(U), c(np.ones_like(U))
    i = np.arange(n)
    hi = np.clip(i - known + 1, 0, n)
    lo = np.clip(i - known + 1 - 1440, 0, n)
    ratio = np.where(m[:, hi] - m[:, lo] >= 50, np.clip((a[:, hi] - a[:, lo]) / np.maximum(b[:, hi] - b[:, lo], 1e-6), 0.4, 2.5), 1.0)
    W = U * ratio
    least = 1.27 * np.cbrt(np.clip(loss - 40, 0, None))
    calm = night * np.where(least > 0.05, np.clip(1 - W / np.maximum(least, 0.05), 0, 1), 0.0)
    cooling = _memory(loss * night, 8.0) / 60
    wet = (T * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(T + rh) - np.arctan(rh - 1.676331)
           + 0.00391838 * rh**1.5 * np.arctan(0.023101 * rh) - 4.686035)
    rain_cool = np.clip(rain, 0, 1) * (T - wet)
    heat = np.clip(_highest(T, 24) - _window(T, 720, 240), 0, 15) / 5
    clearness = np.clip(_window(S, 24, 24) / np.maximum(_window(clear_sky, 24, 24), 20), 0, 1.2)
    s = np.clip(_snow(rain, T) / 10, 0, 1)
    rate = (6.5 + 3.3 * day * np.clip(S / np.maximum(clear_sky, 50), 0, 1) * np.clip(2 * se, 0, 1)
            - 3.5 * night * np.clip(1 - cloud, 0, 1) * np.clip(1 - W / 4.5, 0, 1))
    lapse = (elev - cell)[:, None] * (6.5 - rate) / 1000
    out = [calm, cooling, rain_cool, day * heat * u / 5, day * heat * v / 5, night * clearness, s * S / 800, s * cooling, lapse]
    return np.stack([x.astype(np.float32) for x in out], -1)
