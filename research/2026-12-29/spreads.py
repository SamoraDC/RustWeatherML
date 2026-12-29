"""Verified exchange with the three archived native-network studies, restricted to explored months."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from study import OLD, OUT, arms, sha, dump


def forecasts():
    files=[OLD/f"s8/cid_raw_live_s{s}.npz" for s in [1,2,3]]
    runs=[]
    for file in files:
        with np.load(file, allow_pickle=False) as z:
            assert z["m"].shape == z["dp"].shape == (14,17544,3)
            runs.append((z["m"][:,-8760:],z["dp"][:,-8760:]))
    m=np.mean([q[0] for q in runs],axis=0)
    assert np.array_equal(m,arms()["new"],equal_nan=True)
    sd=np.sqrt(np.mean([q[1]**2 for q in runs],axis=0))
    assert np.isfinite(sd).all() and (sd>0).all() and np.isfinite(m).all()
    return files,m,sd


if __name__=="__main__":
    files,m,sd=forecasts()
    f=OUT/"three.bin"
    mat=np.stack([m,sd],axis=-1).astype("<f4")
    mat.tofile(f)
    assert np.array_equal(np.fromfile(f,"<f4").reshape(mat.shape),mat)
    meta=dict(sources={p.name:sha(p) for p in files},sha256=sha(f),shape=mat.shape,
              max_rounding=[np.abs(mat[...,i].astype(float)-v).max() for i,v in enumerate([m,sd])])
    dump(meta,"three")
    print(meta)
