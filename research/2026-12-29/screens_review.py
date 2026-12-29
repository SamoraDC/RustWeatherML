"""Fixed five-way Holm adjustment. Additional regional contrasts are descriptive."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from study import OUT, dump, DATA
from regional_review import BASE, M, DAYS, N, OCT, BLOCKS, CELL, cluster

def read(name):
    return json.loads((OUT/(name+".json")).read_text())

def holm(values):
    assert all(0<=p<=1 for p in values.values())
    answer={}
    worst=0.
    for j,(name,p) in enumerate(sorted(values.items(),key=lambda t:t[1])):
        worst=min(1.,max(worst,p*(len(values)-j)))
        answer[name]=dict(p=p,adjusted=worst)
    return answer

def screen_values():
    short=read("short")
    p={"L2":read("ages")["p_joint"],"L4":read("regional")["fit"]["p"],
       "L5":read("paths")["interval"]["weather"]["all"]["p"],
       "L6":short["extra"]["all"]["p"],"P35":short["physical"]["all"]["p"]}
    assert len(p)==5
    return p

def additional():
    raw=np.loadtxt(BASE/"daily.csv",delimiter=",",skiprows=1)
    i=raw[:,1].astype(int)
    d=raw[:,2].astype(int)-OCT
    def loss(pos):
        v=np.zeros((N,DAYS))
        v[i,d]=np.abs(raw[:,3:5]-raw[:,pos:pos+2]).mean(1)
        return v[:,:7*BLOCKS].reshape(N,BLOCKS,7).sum(-1)
    base,fit,control,const=[loss(v) for v in (5,7,9,11)]
    assert np.isclose(cluster(base,fit)["gain"],read("regional")["fit"]["gain"])
    answers={"fit_minus_control":cluster(control,fit),"control_minus_constant":cluster(const,control)}
    info=json.loads((DATA.parent/"explora_pool/pool.json").read_text())
    network=np.array(info["rede"])[M["stations"]]
    for tag in np.unique(network):
        use=network==tag
        if use.sum()>1:
            answers[str(tag)]=cluster(base[use],fit[use],CELL[use])
    return answers


if __name__=="__main__":
    adj=holm(screen_values())
    print(adj,flush=True)
    r=additional()
    for name,a in r.items():
        print(name,"%+.4f [%+.4f,%+.4f] p=%.5f"%(a["gain"],*a["ci"],a["p"]))
    dump(dict(holm=adj,additional=r),"screens")
