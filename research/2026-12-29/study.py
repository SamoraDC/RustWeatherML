"""Only isolated open tables. No discovery by globs, no pickle, no interest in later periods."""
from pathlib import Path
import json
import hashlib
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / "data/cache"
OLD = CACHE / "pesquisa/estudo"
DATA = CACHE / "pesquisa/dados/explora_ms"
OUT = CACHE / "r35"
OUT.mkdir(exist_ok=True)
META = json.loads((DATA / "meta.json").read_text())
CITIES = META["cidades"]
assert META["inicio"] == "2024-02-01" and META["fim"] == "2026-01-31"
assert len(CITIES) == 14 and META["n"] == 17544 and META["obs"][0] == "temp"
START = np.datetime64("2025-02-01T00")
TIMES = START + np.arange(365 * 24).astype("timedelta64[h]")
assert TIMES[-1] == np.datetime64("2026-01-31T23")
SCORE = int(np.searchsorted(TIMES, np.datetime64("2025-10-01")))
TRAIN = SCORE - 7 * 24
TRIAL = 365 * 24 - 126 * 24
assert TIMES[TRIAL] == np.datetime64("2025-09-28T00")
NWP = ("T", "P", "I_dew", "I_cloud", "I_ws", "I_wd", "I_gust", "I_pres", "I_rad", "G_cape", "G_cloud", "G_dew")
RNG = 20261229
ARMS = ("v3", "half", "new", "J0", "J1", "J2", "J3", "J1_placebo")


def array(name, full=False):
    assert name in NWP + ("obs",)
    v = np.load(DATA / (name + ".npy"), mmap_mode="r", allow_pickle=False)
    tail = (10,) if name == "obs" else (3, 7 if name in ("T", "P") else 1)
    assert v.shape == (14, META["n"], *tail) and v.dtype == np.dtype("<f4")
    return v if full else v[:, -len(TIMES):]


def arms():
    with np.load(OLD / "s18/joint.npz", allow_pickle=False) as z:
        assert set(z.files) == set(ARMS)
        vals = {k: z[k] for k in ARMS}
        assert all(v.shape == (14, 8760, 3) and np.isfinite(v[~np.isnan(v)]).all() for v in vals.values())
    return vals


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def dump(obj, name):
    def primitive(x):
        return x.tolist() if isinstance(x, (np.generic, np.ndarray)) else str(x)
    path = OUT / (name + ".json")
    text = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2, default=primitive) + "\n"
    draft = path.with_suffix(".part")
    draft.write_text(text)
    draft.replace(path)
    return path


def rotation(times=TIMES):
    """A negative control only. Keep hour, city and calendar month."""
    assert len(times) % 24 == 0
    month = times[::24].astype("datetime64[M]")
    ix = np.arange(len(month))
    for m in np.unique(month):
        ix[month == m] = np.roll(np.flatnonzero(month == m), 13)
    return (ix[:, None] * 24 + np.arange(24)).ravel()


def paired(a, b, width=168, draws=4096):
    """Reference influence function and independent paired bootstrap resampling complete weeks.
    Inputs are LOSSES [city, hour, ...]. Keep all cities, leads and hours together in each draw.
    The scheduled tail that is shorter than a block is disclosed separately, never reweighted.
    """
    assert a.shape == b.shape and a.ndim >= 2 and a.shape[1] >= 2 * width
    n, hours = a.shape[:2]
    weeks = hours // width
    mask = np.isfinite(a) & np.isfinite(b)
    def sums(v):
        return np.where(mask, v, 0)[:, :weeks*width].reshape(n, weeks, -1).sum(-1, dtype=np.float64)
    x, y, count = sums(a), sums(b), sums(mask)
    ok = (x.sum(0) > 0) & (count.sum(0) > 0)
    x, y, count = x[:, ok], y[:, ok], count[:, ok]
    k = x.shape[1]
    if k < 2 or np.any(x.sum(axis=1) <= 0):
        raise ValueError("insufficient positive baseline losses in a city")
    ratio = y.sum(1) / x.sum(1)
    by_city = 100 * (1 - ratio)
    gain = by_city.mean()
    influence = -100 * ((y - ratio[:, None]*x) / x.mean(1, keepdims=True)).mean(0)
    se = influence.std(ddof=1)/np.sqrt(k)
    half = stats.t.ppf(.975, k-1) * se
    p = float(stats.t.sf(gain/se,k-1)) if se > 0 else float(gain <= 0)
    # Linearized week contributions in city-relative units, using each city's full denominator.
    by_week = 100 * ((x-y)/x.mean(1,keepdims=True)).mean(0)
    assert np.isclose(gain, by_week.mean())
    out = dict(gain=gain, ci=[gain-half,gain+half], p=p, se=se, cities=n, weeks=k,
               kept=int(count.sum()), excluded=int(mask[:, :weeks*width].size-count.sum()),
               tail_units=hours-weeks*width, empty_blocks=weeks-k,
               better_cities=int((by_city>0).sum()), better_weeks=int((by_week>0).sum()),
               by_city=by_city, by_week=by_week, mean_a=(x.sum(1)/count.sum(1)).mean(),
               mean_b=(y.sum(1)/count.sum(1)).mean())
    if draws:
        weights = np.random.default_rng(RNG).multinomial(k, np.full(k,1/k), size=draws)
        den = weights @ x.T
        valid = (den>0).all(1)
        if not valid.any():
            raise ValueError("no valid bootstrap draws")
        g = 100 * (1 - (weights[valid] @ y.T) / den[valid]).mean(1)
        out.update(bootstrap=np.quantile(g,[.025,.975]), valid_draws=int(valid.sum()))
    return out


def regions(a, b, **kw):
    assert a.shape[0] == 14
    return {key: paired(a[ids], b[ids], **kw) for key, ids in
            (("all", slice(None)), ("br", slice(4)), ("other", slice(4,None)))}


def short(result):
    def text(k):
        t = result[k]
        return f"{k} {t['gain']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}]"
    return " ".join(text(k) for k in ("all","br") if k in result)


def write_panel(path, forecasts, truth, times):
    """Canonical ordered keys. NaN is kept and parsed independently by Rust."""
    assert all(x.shape == (len(CITIES), len(times), 3) for x in forecasts.values())
    assert truth.shape == (len(CITIES),len(times))
    columns = [np.broadcast_to(truth[...,None], (*truth.shape,3))] + list(forecasts.values())
    with open(path.with_suffix(".part"), "w", encoding="utf-8") as f:
        f.write("city,hour,lead,truth," + ",".join(forecasts) + "\n")
        labels = np.datetime_as_string(times,unit="h").tolist()
        for i,city in enumerate(CITIES):
            keys = (f"{city},{h},{l}" for h in labels for l in (1,2,3))
            vals = np.column_stack([c[i].reshape(-1) for c in columns])
            np.savetxt(f, np.column_stack([np.fromiter(keys,dtype=object),vals.astype(object)]),
                       fmt=["%s"]+["%.9g"]*len(columns), delimiter=",")
    path.with_suffix(".part").replace(path)


def reproduce():
    src = arms()
    truth = array("obs")[...,0]
    with np.load(OLD / "s5/cid_cru_temp_live.npz",allow_pickle=False) as q:
        historical = q["y"][:, -8760:]
    assert np.array_equal(truth, historical, equal_nan=True), "historical truth differs"
    ok = np.isfinite(truth)[...,None] & np.logical_and.reduce([np.isfinite(v) for v in src.values()])
    losses = {k: np.where(ok,np.abs(x.astype(float) - truth[...,None]),np.nan) for k,x in src.items()}
    pairs = [("v3","J1"),("v3","J3"),("v3","J0"),("J0","J1"),("J0","J1_placebo"),("J3","J1")]
    report = dict(inputs={str(p.relative_to(ROOT)):sha(p) for p in
                 (OLD/"s18/joint.npz",OLD/"s5/cid_cru_temp_live.npz",DATA/"obs.npy")},
                  rows=ok.size, complete=int(ok.sum()), missing_truth=int(np.isnan(truth).sum()),
                  missing={k:int(np.isnan(x).sum()) for k,x in src.items()})
    for a,b in pairs:
        record = regions(losses[a],losses[b])
        record["leads"]=[regions(losses[a][...,l],losses[b][...,l]) for l in range(3)]
        print(a,b,short(record),flush=True)
        report[a+"__"+b] = record
    result=report["v3__J1"]
    assert abs(result["all"]["gain"]-4.05)<.01 and abs(result["br"]["gain"]-3.22)<.01
    dump(report,"reference")
    write_panel(OUT/"reference.csv",src,truth,TIMES)


if __name__ == "__main__":
    reproduce()
