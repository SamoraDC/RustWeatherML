"""Independent replay of Amendment 45. No gradients, memberships or predictions
are imported from the learner. Linear algebra here is only a reference oracle.
"""
import sys,json,struct,zlib
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import array,OUT,DATA,META,CITIES,arms,TIMES,TRIAL,sha
from transfer_prep import cities,distance
from source_files import MEASURES

ROOT=OUT/"h45"
SOURCE=OUT/"sources"
VERIFY=json.loads((SOURCE/"quality.json").read_text())
META45=json.loads((SOURCE/"manifest.json").read_text())
STATIONS=META45["sites"]
CELLS=np.array([s["cell"] for s in STATIONS])
POOL=np.memmap(SOURCE/"pool.f32",mode="r",dtype="<f4",shape=(73,8760,43))
PSTART=int(np.datetime64("2024-08-01T00").astype(int))
PTEST=int(np.datetime64("2025-02-01T00").astype(int))-PSTART
MODES=["full","null","without_tffr","new_cells","without_first","no_penalty","spatial"]
ACTUAL=["full","rotate"]+MODES[1:-1]

def rot(hours,valid):
    delta=hours.astype('datetime64[h]').astype("datetime64[M]")
    ix=np.arange(len(hours))
    for month in np.unique(delta):
        for h in range(24):
            use=(delta==month)&(hours%24==h)&valid
            ix[use]=np.roll(ix[use],13)
    return ix

def city_rows(i):
    n=META["n"]
    z=np.full((n,3,14),np.nan,dtype=np.float32)
    z[:,:,:7]=array("T",True)[i]
    for j,k in enumerate(MEASURES,7):
        f=array(k,True)[i,:,:,0]
        z[:,:,j]=f*3.6/3.6 if k in ("I_ws","I_gust") else f
    return np.column_stack((array("obs",True)[i,:,0],z.reshape(n,-1)))

def describe(row,t,h0,lon,d,omit=False):
    assert d in (1,2,3) and min(t)>=32*24 and max(t)<len(row)
    n=len(t)
    o=d-1
    weather=row[:,1:].reshape(-1,3,14).astype(float)
    weather=np.delete(weather,6,axis=2)
    fresh=weather[t,o]
    earlier=weather[t-3,o]
    yesterday=weather[t-24,o]
    issue=t-24*d
    # Construct the second-order link by aligning initialization, never by
    # borrowing a newer member at the date to be verified.
    u=issue+min(d,2)*24
    h=min(d,2)-1
    if d==1:
        v,s=t,1
    else:
        v,s=issue+24,0
    now=weather[u,h]
    old=weather[u,h+1]
    link=weather[v,s]
    older=weather[v,s+1]
    prior=weather[u-24,h]
    prior_old=weather[u-24,h+1]
    legal=np.logical_and.reduce([np.isfinite(x).all(1) for x in
               (fresh,earlier,yesterday,now,old,link,older,prior,prior_old)])
    assert np.all(u-24*(h+1)<=issue) and np.all(v-24*(s+1)<=issue)
    # Reference reconstruction as a weighted list of observations and a zero-mean prior.
    trailing=issue[:,None]-np.arange(1,29)*24
    valid=np.isfinite(weather[:,o]).all(1)
    consensus=weather[:,o,:6].mean(1)
    old_errors=np.where(valid,np.clip(row[:,0].astype(float)-consensus,-6.,6.),np.nan)[trailing]
    weight=3+np.isfinite(old_errors).sum(1)
    bias=np.nansum(old_errors,1)/weight
    var=(np.nansum((old_errors-bias[:,None])**2,1)+3.*(bias**2+2.25))/weight
    sig=np.clip(np.sqrt(var),.25,4.)
    def wind(z):
        theta=np.deg2rad(z[:,9])
        return -z[:,8]*np.sin(theta),-z[:,8]*np.cos(theta)
    def b(x):return np.clip(x,-1,1)
    m=consensus[t]
    sd=fresh[:,:6].std(1)
    hour=(h0+t)%24
    solar=2*np.pi*(hour/24.+lon/360.)
    year=2*np.pi*(h0+t)/(365.2425*24.)
    east,north=wind(fresh)
    light=b(fresh[:,12]/800.)
    cloud=fresh[:,7]/100.
    speed=b(fresh[:,8]/10.)
    swing=b((m-consensus[t-3])/6.)
    x=np.column_stack((np.ones(n),np.sin(solar),np.cos(solar),np.sin(year),np.cos(year),
        (m-15.)/25.,sd/3.,(fresh[:,:6]-m[:,None])/3.,(m-fresh[:,6])/20.,cloud,
        east/12.,north/12.,fresh[:,10]/20.,(fresh[:,11]-1013.)/30.,light,speed,swing,
        (m-consensus[t-24])/8.,(fresh[:,11]-yesterday[:,11])/12.,
        (fresh[:,7]-yesterday[:,7])/100.,(fresh[:,8]-yesterday[:,8])/8.,
        bias/6.,sig/4.,light*(1-cloud),speed*cloud*(1-light),b(sd/3.)*speed))
    members=now[:,:6]-old[:,:6]
    included=slice(int(omit),6)
    change=members[:,included].mean(1)
    movement=b(change/2.)
    deviation=members[:,included].std(1)
    abschange=np.abs(members[:,included]).mean(1)
    signed=np.sign(members[:,included]).mean(1)
    moisture=now[:,6]-old[:,6]
    rad=b((now[:,12]-old[:,12])/500.)
    ue,un=wind(now)
    ve,vn=wind(old)
    related=(link[:,included]-older[:,included]).mean(1)
    last=(prior[:,included]-prior_old[:,included]).mean(1)
    if omit:members[:,0]=0.
    r=np.column_stack((members/4.,movement,deviation/2.,abs(change)/2.,abschange/2.,
        change/(1.+deviation),signed,moisture/4.,(now[:,7]-old[:,7])/100.,(ue-ve)/6.,
        (un-vn)/6.,(now[:,10]-old[:,10])/8.,(now[:,11]-old[:,11])/8.,rad,movement*light,
        movement*speed,movement*cloud,movement*swing,(change-moisture)/3.,rad*(1-cloud),
        related/2.,abs(related)/2.,last/2.,abs(last)/2.,(change-related)/4.,(change-last)/4.))
    assert x.shape==r.shape==(n,31)
    return dict(x=b(x),r=b(r),mean=m+bias,scale=sig,valid=legal,times=h0+t,y=row[t,0].astype(float))

def model(d,name):
    b=(ROOT/'fits'/f"{name}-{d}.bin").read_bytes()
    assert b[:8]==b"REVREG01" and zlib.adler32(b[:-4])==int.from_bytes(b[-4:],"little")
    schema,end,lead,p,q,clock=struct.unpack("<QqHBBB",b[8:29])
    expected_end="2025-01-22" if name=="spatial" else "2025-08-02"
    assert end==int(np.datetime64(expected_end+"T00").astype(int))
    assert schema==(0x72570002 if name=="without_first" else 0x72570001)
    assert p==q==31 and lead==24*d and clock==1
    z=np.frombuffer(b[29:-4],dtype="<f8")
    assert len(z)==31*31+4*31 and np.isfinite(z).all()
    return [z[:p*q].reshape(q,p).T,*np.split(z[p*q:],4)]

def predict(f,parts):
    gamma,loc,step,size,sc=parts
    u=f["r"]-f["x"]@gamma
    current=f['mean']+np.clip(f["x"]@loc,-4.,4.)
    current_s=f['scale']*np.clip(1.+f['x']@size,.4,2.)
    delta=np.where(f['valid'],np.clip(u@step,-1.,1.),0.)
    factor=np.where(f['valid'],1.+np.clip(u@sc,-.25,.25),1.)
    return current,current_s,delta,factor

def included(i,mode):
    m=STATIONS[i]
    if mode=="without_tffr":return m["name"]!="TFFR"
    if mode=="new_cells":return m["new_cell"]
    if mode=="spatial":
        return m["cell"]%5!=0 and all(distance(m["lat"],m["lon"],s["lat"],s["lon"])>=150 for s in STATIONS if s["cell"]%5==0)
    return True

def selected(d,name):
    last=np.datetime64("2025-01-21T00") if name=="spatial" else np.datetime64("2025-08-01T00")
    ix=np.arange(32*24,int(last.astype(int))-PSTART)
    for i,info in enumerate(STATIONS):
        if not included(i,name):continue
        f=describe(POOL[i],ix,PSTART,info["lon"],d,name=="without_first")
        mask=f["valid"]&np.isfinite(f["y"])
        y=np.clip(f["y"]-f["mean"],-6,6)
        if name=="null":y=y[rot(f["times"],mask)]
        yield i,f["x"][mask],f["r"][mask],y[mask],f['scale'][mask]

def check_fit(d,name):
    entries=list(selected(d,name))
    diagnostic=json.loads((ROOT/'fits'/f'{name}-{d}.json').read_text())
    assert diagnostic["sites"]==[[STATIONS[i]['name'],len(y)] for i,x,r,y,s in entries]
    entries=[(i,x,r,y,s) for i,x,r,y,s in entries if len(y)]
    groups=Counter(CELLS[i] for i,*_ in entries)
    k=len(groups)
    assert diagnostic["fit"]["rows"]==sum(len(y) for i,x,r,y,s in entries)
    assert diagnostic["fit"]["groups"]==k and diagnostic["fit"]["stations"]==len(entries)
    assert diagnostic["fit"]["worst_residual"]<1e-7
    eye=np.eye(31)
    def moment(component):
        return sum(component(i,x,r,y,s)/(len(y)*groups[CELLS[i]]*k) for i,x,r,y,s in entries)
    gram=moment(lambda i,x,r,y,s:x.T@x)
    gamma=np.linalg.solve(gram+.0001*eye,moment(lambda i,x,r,y,s:x.T@r))
    def solve(target):
        level=np.linalg.solve(gram+.001*eye,moment(lambda i,x,r,y,s:x.T@target(i,x,r,y,s)))
        innov=np.zeros((31,31))
        slopes={g:np.zeros(31) for g in groups}
        for i,x,r,y,s in entries:
            g=CELLS[i]
            z=r-x@gamma
            v=target(i,x,r,y,s)-x@level
            slopes[g]+=z.T@v/(len(y)*groups[g])
            innov+=z.T@z/(len(y)*groups[g]*k)
        a=np.stack(list(slopes.values()))
        drift=np.cov(a,rowvar=False,bias=True)
        response=a.mean(0)
        step=np.linalg.solve(innov+.001*eye+(0. if name=='no_penalty' else 4.)*drift,response)
        gain=step@(2*response-innov@step)
        return level,step,gain
    loc,mean_step,point_gain=solve(lambda i,x,r,y,s:y)
    def target_scale(i,x,r,y,s):
        error=y-np.clip(x@loc,-4.,4.)-np.clip((r-x@gamma)@mean_step,-1.,1.)
        return np.clip(np.sqrt(np.pi/2.)*np.abs(error)/s-1.,-1.,3.)
    size,size_step,size_gain=solve(target_scale)
    expect=[gamma,loc,mean_step,size,size_step]
    diff=[float(np.max(abs(a-b))) for a,b in zip(expect,model(d,name))]
    assert max(diff)<5e-7,(d,name,diff)
    assert abs(diagnostic['fit']['location']['unbounded_gain']-point_gain)<1e-8
    assert abs(diagnostic['fit']['scale']['unbounded_gain']-size_gain)<1e-8
    return dict(coefficients=diff,rows=diagnostic["fit"]["rows"],groups=k,
                moved=diagnostic["fit"]["rows"]-diagnostic["unmoved_on_permutation"],
                fingerprint=sha(ROOT/'fits'/f'{name}-{d}.bin'))

def audit(d):
    assert sha(SOURCE/'pool.f32')==VERIFY["sha"]
    assert sha(SOURCE/'manifest.json')==VERIFY["provenance"]
    checks={name:check_fit(d,name) for name in MODES}
    report=ROOT/f"verification-{d}.json"
    data=json.dumps(checks,allow_nan=False,indent=2)+"\n"
    if report.exists(): assert report.read_text()==data
    else:
        with report.open("x") as f:f.write(data)
    print('verified D',d,'max coefficient displacement',max(max(x["coefficients"]) for x in checks.values()),flush=True)

if __name__=="__main__":
    audit(int(sys.argv[1]))
