"""Independent transfer audit. No learned predictions generated here except the previous comparator.
Verify all station, time, horizon keys, the 28-day guide from the seven raw columns,
the five-summary calculation and the normal score. Keep station-by-week totals and no optimization.
"""
from pathlib import Path
import json,sys
import numpy as np
from scipy.special import ndtr,ndtri
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import dump,sha,DATA,array
from transfer_prep import HOME,H,OFFSET,START,cities,distance,cell
from regional_review import cluster

FITS=HOME/"fits"
N=89
BEGIN=(np.datetime64("2025-02-01")-np.datetime64(START)).astype(int)*24
WINDOW=25*168
M=json.loads((HOME/"metadata.json").read_text())
assert M["hours"]==H and M["sha"]==sha(HOME/"temperature.f32") and BEGIN==184*24
TABLE=np.memmap(HOME/"temperature.f32",dtype="<f4",mode="r",shape=(N,H,8))
SITES=M["stations"]
SOURCES=np.array([s["source"] for s in SITES])
CELL=np.array([s["cell"] for s in SITES])
FOOTPRINT=np.array([s["eligible"] for s in SITES])
COORDS=cities()
FIVE=json.loads((FITS/"five.json").read_text())
MODEL=np.asarray(FIVE["weights"],np.float32)
LEFT=np.asarray(FIVE["left"],np.float32)
PRIMARY=["base","full","level","rotated","null","anchor"]
TOKENS={"mae","crps","square","hit","half","coverage","width","bias","interval"}
COUNT=25

def verify_metadata():
    names=json.loads((DATA.parent/"explora_pool/pool.json").read_text())["nomes"]
    obs=np.load(DATA.parent/"explora_pool/obs.npy",mmap_mode="r",allow_pickle=False)
    assert len(set(s["name"] for s in SITES))==N
    for i,s in enumerate(SITES):
        j=s["index"]
        if SOURCES[i]=="city":
            assert COORDS[j][0]==s["name"]!="oslo"
            truth=array("obs",True)[j,OFFSET:OFFSET+H,0]
            assert np.array_equal(TABLE[i,:,1:],array("T",True)[j,OFFSET:OFFSET+H,1,:],equal_nan=True)
        else:
            assert names[j]==s["name"]
            truth=obs[j,OFFSET:OFFSET+H,0]
            assert FOOTPRINT[i]==(min(distance(s["lat"],s["lon"],x,y) for _,x,y,_ in COORDS)>=150)
        assert cell(s["lat"],s["lon"])==CELL[i]
        assert np.array_equal(TABLE[i,:,0],truth,equal_nan=True)
    assert np.all(SOURCES[:13]=="city") and not FOOTPRINT[:13].any() and np.all(SOURCES[13:]!="city")

def retrieve(i):
    v=TABLE[i]
    y=v[:,0].astype(float)
    assert np.all(np.isfinite(v[:,1:]).sum(1)>=3)
    guide=np.nanmean(v[:,1:],axis=1,dtype=float)
    # Variance by centered residuals, independent of the second-moment implementation in Rust.
    history=np.full((28,H),np.nan)
    for k in range(28):
        n=(k+3)*24
        history[k,n:]=y[:-n]-guide[:-n]
    count=3.+np.isfinite(history).sum(0)
    bias=np.nansum(history,axis=0)/count
    width=np.sqrt((np.nansum((history-bias)**2,axis=0)+3*(bias*bias+1.5**2))/count)
    return y,guide+bias,np.clip(width,.25,4.)

def five(errors,j,gap,solar):
    history=errors[j[:,None]-np.arange(24)]
    def avg(a,b,k=1,otherwise=0.):
        z=history[:,a:b]
        n=np.isfinite(z).sum(1)
        total=np.zeros(len(z),np.float32)
        for c in range(z.shape[1]):
            total+=np.where(np.isfinite(z[:,c]),z[:,c],0.)
        return np.where(n>=k,total/np.maximum(1,n).astype(np.float32),otherwise)
    newest=history[:,0]
    feature=[newest,avg(1,3,1,newest),avg(3,7),np.nan_to_num(errors[j+gap-24]),avg(0,24,8)]
    delta=np.zeros(len(j),np.float32)
    for k,v in enumerate(feature):
        delta+=v*MODEL[gap-1,solar,k]
    return delta.astype(float),LEFT[gap-1].astype(float)

def keys(y,lag):
    issue=np.arange(BEGIN,BEGIN+WINDOW)
    j=issue-lag
    gap=np.arange(1+lag,8,dtype=int)
    r,k=np.where(np.isfinite(y[j,None]) & np.isfinite(y[j[:,None]+gap]))
    return issue[r],gap[k]

def losses(mu,s,y):
    assert np.all(s>0) and np.isfinite(mu+s+y).all()
    e=mu-y
    z=e/s
    mae=abs(e)
    q=s*ndtri(.9)
    return dict(mae=mae,crps=e*(2*ndtr(z)-1)+s*(np.sqrt(2/np.pi)*np.exp(-.5*z*z)-1/np.sqrt(np.pi)),
                bias=e,square=e**2,hit=mae<=1.,half=mae<=.5,coverage=mae<=q,width=2*q,interval=2*q+10*np.maximum(0.,mae-q))

def summarize(lag):
    path=FITS/f"lag{lag}.f64"
    cols=19 if lag==1 else 13
    a=np.memmap(path,dtype="<f8",mode="r").reshape(-1,cols)
    arms=PRIMARY if lag==1 else PRIMARY[:2]
    where=dict(base=(8,9),full=(10,11),level=(13,14),rotated=(15,16),null=(17,18),anchor=(6,7))
    count=np.zeros((N,COUNT))
    vals={k:{m:np.zeros_like(count) for m in TOKENS} for k in arms}
    errors=dict(guide=0.,width=0.,base=0.,scale=0.,crps=0.)
    def check(k,v,w,tol=2.e-11):
        x=np.max(abs(v-w),initial=0.)
        errors[k]=max(errors[k],x)
        assert x<=tol,(i,k,x,tol)
    pos=0
    for i,s in enumerate(SITES):
        if not (FOOTPRINT[i] or SOURCES[i]=="city"):
            continue
        y,guide,width=retrieve(i)
        issue,gap=keys(y,lag)
        j=issue-lag
        t=j+gap
        solar=(((j%24)+s["lon"]/15.)%24).astype(np.float32).astype(int)%24
        data=a[pos:pos+len(j)]
        pos+=len(j)
        if not len(data):
            continue
        assert np.array_equal(data[:,1],issue-BEGIN) and np.array_equal(data[:,2],gap)
        assert np.all(data[:,0]==i) and np.all(data[:,3]==lag)
        assert np.array_equal(data[:,4],y[t]) and np.array_equal(data[:,5],solar)
        check("guide",data[:,6],guide[t])
        check("width",data[:,7],width[t])
        delta,fraction=five((y-guide).astype(np.float32),j,gap,solar)
        check("base",data[:,8],guide[t]+delta,3.e-6)
        check("scale",data[:,9],width[t]*fraction)
        assert np.all(abs(data[:,10]-guide[t])<=6.+1e-11)
        ratio=data[:,11]/width[t]
        assert np.all((ratio>=.15-1.e-11)&(ratio<=1.85+1.e-11))
        weeks=(issue-BEGIN)//168
        count[i]=np.bincount(weeks,minlength=COUNT)
        for k in arms:
            m,c=where[k]
            measures=losses(data[:,m],data[:,c],data[:,4])
            if k=="full":
                check("crps",measures["crps"],data[:,12],1.2e-5)
            for name,v in measures.items():
                vals[k][name][i]=np.bincount(weeks,weights=v.astype(float),minlength=COUNT)
    assert pos==len(a) and count.sum()==pos
    regions=dict(external=FOOTPRINT,inmet=FOOTPRINT&(SOURCES=="inmet"),meteostat=FOOTPRINT&(SOURCES=="meteostat"),
                 new_cells=FOOTPRINT&~np.isin(CELL,CELL[:13].tolist()+[cell(COORDS[8][1],COORDS[8][2])]),
                 cities=SOURCES=="city")
    assert np.array_equal(regions["new_cells"],FOOTPRINT & np.array([s["new_cell"] for s in SITES]))
    def summarize_region(selection):
        ok=selection&(count.sum(1)>0)
        num=count[ok].sum(1)
        result=dict(rows=int(num.sum()),stations=int(ok.sum()),empty=[s["name"] for s in np.asarray(SITES)[selection&~ok]])
        absolute={}
        for k in arms:
            z={m:np.mean(d[ok].sum(1)/num) for m,d in vals[k].items()}
            z["rmse"]=np.mean(np.sqrt(vals[k]["square"][ok].sum(1)/num))
            absolute[k]=z
        result["absolute"]=absolute
        contrasts={}
        pairs=[("base","full")]
        if lag==1:
            pairs+=[("level","full"),("rotated","full"),("base","null"),("base","level"),("anchor","full")]
        for ref,alt in pairs:
            contrasts[alt+"_vs_"+ref]={k:cluster(vals[ref][k][ok],vals[alt][k][ok],CELL[ok]) for k in ["mae","crps"]}
        result["effects"]=contrasts
        return result
    groups={k:summarize_region(sel) for k,sel in regions.items()}
    details=[]
    for i,s in enumerate(SITES):
        n=count[i].sum()
        q=dict(name=s["name"],cell=s["cell"],source=s["source"],count=int(n))
        if n>0:
            for k in ("mae","crps"):
                ref=vals["base"][k][i].sum()
                full=vals["full"][k][i].sum()
                q[k]=[ref/n,full/n,100*(1-full/ref)]
        details.append(q)
    print("lag",lag,"n",pos,"largest absolute verification differences",errors,flush=True)
    return dict(groups=groups,checks=errors,stations=details,archive_sha=sha(path))

def run():
    verify_metadata()
    early,late=summarize(1),summarize(2)
    tests={}
    g=early["groups"]
    for region,z in g.items():
        m=z["effects"]["full_vs_base"]
        print(region,z["stations"],z["rows"]," ".join(f"{k} {v['gain']:.4f}% [{v['ci'][0]:.4f},{v['ci'][1]:.4f}]" for k,v in m.items()))
    eff=g["external"]["effects"]
    for k,v in eff["full_vs_base"].items():
        tests[k]=dict(threshold=v["gain"]>=.5,lower=v["ci"][0]>0,
                      sites=3*v["better"]>=2*v["stations"],weeks=3*v["wins_weeks"]>=2*v["weeks"],
                      sources=all(g[source]["effects"]["full_vs_base"][k]["gain"]>=0 for source in ("meteostat","inmet")),
                      level=eff["full_vs_level"][k]["gain"]>0,rotated=eff["full_vs_rotated"][k]["gain"]>0,
                      null=eff["null_vs_base"][k]["gain"]<=0,late=late["groups"]["external"]["effects"]["full_vs_base"][k]["gain"]>=0)
    m=g["external"]["absolute"]
    tests["aux"]=dict(hit=m["full"]["hit"]>=m["base"]["hit"],rmse=m["full"]["rmse"]<=m["base"]["rmse"],
                       coverage=abs(m["full"]["coverage"]-.8)<=abs(m["base"]["coverage"]-.8))
    passed=all(all(v.values()) for v in tests.values())
    print("passed",passed,tests)
    dump(dict(early=early,late=late,tests=tests,passed=passed),"transfer")

if __name__=="__main__":
    run()
