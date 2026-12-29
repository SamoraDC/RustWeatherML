"""One-way archive conversion only. No optimizer, trainer, model import or automatic code loading."""
from pathlib import Path
import json, os, hashlib
os.environ["CUDA_VISIBLE_DEVICES"]=""
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import torch

ROOT=Path(__file__).resolve().parents[2]
STUDY=ROOT/"data/cache/pesquisa/estudo/s11"
OUT=ROOT/"data/cache/r35/regions"
OUT.mkdir(exist_ok=True,parents=True)
expected={"c1.weight":(64,59),"c1.bias":(64,), "c2.weight":(64,64),"c2.bias":(64,),
          "out.weight":(34,64),"out.bias":(34,), "lin.weight":(33,59),"lin.bias":(33,),
          "log_slow":(), "log_kappa":()}


def export():
    torch.set_num_threads(1)
    for k in range(5):
        source=STUDY/f"net_cru_temp_plain_s1_k{k}.pt"
        result=torch.load(source,map_location="cpu",weights_only=True)
        assert result["kw"]=={"per_direction": False}
        state=result["state"]
        assert set(state)==set(expected)
        params=[]
        for key,shape in expected.items():
            value=state[key]
            assert value.dtype==torch.float32 and torch.isfinite(value).all()
            assert tuple(value.shape)==shape,(key,value.shape,shape)
            params.extend(value.T.contiguous().view(-1).tolist() if value.ndim==2 else value.view(-1).tolist())
        orig=hashlib.sha256(source.read_bytes()).hexdigest()
        data=dict(source=source.name,sha256=orig,params=params)
        (OUT/f"net-{k}.json").write_text(json.dumps(data,allow_nan=False)+"\n")
        print(k,len(params),orig)


if __name__=="__main__":
    export()
