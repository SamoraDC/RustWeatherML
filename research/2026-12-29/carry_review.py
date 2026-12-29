"""Amendment 43. Check both transports without estimating any constant from the trial."""
from pathlib import Path
import sys,gzip,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import OUT,CITIES,TRIAL,TIMES,SCORE,array,regions,sha
from schedule_review import R48,immutable_json
from native_tables import panel,TEST
from measure import metrics,normal_losses,reliability
from transfer_prep import cities
N=17*168
BEGIN=SCORE-TRIAL
assert BEGIN==72 and len(TEST)==126*24

def load(f,header):
    with f.open() as stream:
        assert stream.readline().strip()==header
    return np.loadtxt(f,delimiter=",",skiprows=1,ndmin=2)

def contrast(root,raw):
    path=root/"carry37.csv"
    x=load(path,"city,hour,lead,truth,anchor,corrected,abstained")
    assert x.shape==(14*len(TEST)*3,7)
    c,t,h=x[:,:3].astype(int).T
    np.testing.assert_array_equal(x[:,:3],np.stack([c,t,h],1))
    keys=c,t-int(TEST[0].astype(int)),h-1
    shape=raw["published"].shape
    freq=np.bincount(np.ravel_multi_index(keys,shape),minlength=np.prod(shape))
    assert (freq==1).all()
    y,a,s=raw["truth"],raw["published"],raw["published_spread"]
    np.testing.assert_array_equal(x[:,3],y[keys])
    np.testing.assert_array_equal(x[:,4],a[keys])
    m=np.full(shape,np.nan)
    m[keys]=x[:,5]
    assert np.isfinite(m).all() and np.isin(x[:,6],[0.,1.]).all()
    assert np.array_equal(x[x[:,6]==1,4],x[x[:,6]==1,5])
    before=normal_losses(a,s,y,a)
    new=normal_losses(m,s,y,a)
    return dict(input=sha(path),rows=len(x),abstain=int(x[:,6].sum()),reference=metrics(a,y,s),adjusted=metrics(m,y,s),
        same_scale=True,contrasts={k:regions(before[k],new[k]) for k in before},
        leads=[regions(before["mae"][:,:,i],new["mae"][:,:,i]) for i in range(3)])

def baseline(learner,resid,hour,gaps,solar,anchor,scale,native):
    # Rebuild five temporal summaries in report order. No future rows.
    a=resid.astype("f4")
    def mean(start,stop,least):
        good=np.zeros(len(a),int)
        total=np.zeros(len(a),"f4")
        for k in range(start,stop):
            x=a[:,k]
            v=np.isfinite(x)
            good+=v
            total+=np.where(v,x,np.float32(0.))
        return np.where(good>=least,total/np.maximum(good,1).astype("f4"),np.nan)
    top=a[:,0]
    b=mean(1,3,1)
    y=a[np.arange(len(a)),24-gaps]
    r=np.array([top,np.where(np.isnan(b),top,b),mean(3,7,1),y,mean(0,24,8)],dtype="f4").T
    r=np.nan_to_num(r,nan=0.)
    lookup=np.asarray(learner["weights"],dtype="f4")[gaps-1,solar]
    offset=np.zeros(len(a),"f4")
    for k in range(5):offset+=lookup[:,k]*r[:,k]
    left=np.asarray(learner["left"],dtype="f4")[gaps-1]
    if native:
        return anchor.astype("f4")+offset,scale.astype("f4")*left
    return anchor+offset,scale*left

def phase(root,raw,bundle):
    path=root/"carry41.csv"
    x=load(path,"city,issue,h,truth,anchor,sd,five,five_sd,bridge,bridge_sd,native,native_sd,solar")
    shape=(14,N,6)
    c,t,h=x[:,:3].astype(int).T
    np.testing.assert_array_equal(x[:,:3],np.stack([c,t,h],1))
    t-=int(TEST[0].astype(int))
    index=(c,t-BEGIN,h-1)
    seen=np.bincount(np.ravel_multi_index(index,shape),minlength=np.prod(shape)).reshape(shape)
    observed=raw["truth"][:,:,0]
    available=np.isfinite(observed[:,BEGIN-1:BEGIN+N-1,None])
    np.testing.assert_array_equal(seen,np.broadcast_to(available,shape))
    assert np.isfinite(x[:,4:]).all() and (x[:,[5,7,9,11]]>0.).all()
    y=observed[c,t+h]
    np.testing.assert_array_equal(x[:,3],y)
    original=raw["published"][:,:,0]
    anchor=original[c,t+h]
    scale=raw["published_spread"][c,t+h,0]
    np.testing.assert_array_equal(x[:,4],anchor)
    np.testing.assert_array_equal(x[:,5],scale)
    lng=np.array([v[2] for v in cities()])
    stamp=int(TEST[0].astype(int))+t-1
    solar=np.mod(np.mod(stamp,24)+lng[c]/15,24).astype("f4").astype(int)
    np.testing.assert_array_equal(x[:,12],solar)
    old=json.loads((OUT/"short-fit.json").read_text())["five"]
    resid=(observed.astype("f4")-original.astype("f4"))[c[:,None],t[:,None]-1-np.arange(24)]
    for model,k in ((old,6),(bundle["nowcast"],10)):
        m,s=baseline(model,resid,t,h+1,solar,anchor,scale,k==10)
        np.testing.assert_allclose(x[:,k],m,atol=1e-10,rtol=0.)
        np.testing.assert_allclose(x[:,k+1],s,atol=1e-10,rtol=0.)
    def grid(v):
        z=np.full(shape,np.nan)
        z[index]=v
        return z
    target=grid(y)
    ref=grid(anchor)
    estimates={}
    losses={}
    q=float(bundle["workshop"]["school"]["reach"][0])
    for k,name in enumerate(("day1","five","bridge","native")):
        m=grid(x[:,4+2*k])
        s=grid(x[:,5+2*k])
        estimates[name]=metrics(m,target,s)
        if name=="native": estimates[name]["declared_80"]=metrics(m,target,s,q80=q)["p80"]
        losses[name]=normal_losses(m,s,target,ref)
    comparisons={}
    for a,b in (("five","bridge"),("native","bridge"),("five","native"),("day1","native")):
        l,r=losses[a],losses[b]
        comparisons[a+"__"+b]={k:regions(l[k],r[k]) for k in l}
        comparisons[a+"__"+b]["leads"]=[regions(l["mae"][:,:,j],r["mae"][:,:,j]) for j in range(6)]
    return dict(scheduled=np.prod(shape),available=x.shape[0],observed=np.isfinite(y).sum(),
                scores=estimates,paired=comparisons,input=sha(path),reach=q)

def run(folder):
    raw=panel(folder)[0]
    with gzip.open(folder/"trial/bundle.json.gz","rt") as f:bundle=json.load(f)
    report=dict(contrast=contrast(folder,raw),phase=phase(folder,raw,bundle),release=False)
    immutable_json(folder/"transport.json",report)
    print("h37",report["contrast"]["contrasts"]["mae"]["all"]["gain"])
    print("h41",[(k,a["mae"]["all"]["gain"],a["crps"]["all"]["gain"]) for k,a in report["phase"]["paired"].items()])
if __name__=="__main__":run({"replication":OUT,"separated":R48}[sys.argv[1]])
