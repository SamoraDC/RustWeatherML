"""H-N2: network on the pool rows of motor2 (CPU). modes: fold = held-out regions (same folds as arvores_fold.py) | cid = trained on all stations > 150 km from the 14 cities, applied at leads 1-3 in 4-month blocks"""
import os; os.environ['CUDA_VISIBLE_DEVICES']=''
import sys; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,piscina as Q,motor2 as M2,numpy as np,torch,torch.nn as tn,math,time
var,modo,sem=sys.argv[1],sys.argv[2],int(sys.argv[3]); torch.set_num_threads(int(os.environ.get('FIOS','6'))); PASSOS,BS=6000,2048; t0=time.time(); J=Q.info(); R,N=M2.linhas(var); y,s,h=R['y'],R['s'],R['h']; X=R['X']; a0=A.hora(2025,2,1)
class Rede(tn.Module):
    def __init__(s,k,H=128,d=.1):
        super().__init__(); s.f=tn.Sequential(tn.Linear(k,H),tn.SiLU(),tn.Dropout(d),tn.Linear(H,H),tn.SiLU(),tn.Dropout(d),tn.Linear(H,2)); tn.init.zeros_(s.f[-1].weight); tn.init.zeros_(s.f[-1].bias)
    def forward(s,x): o=s.f(x); return o[:,0],tn.functional.softplus(o[:,1]+.5413)+1e-3
def crps(m,s,y): z=(y-m)/s; return (s*(z*torch.erf(z/math.sqrt(2))+2*torch.exp(-z*z/2)/math.sqrt(2*math.pi)-1/math.sqrt(math.pi))).mean()
class Prep:
    def __init__(s,x): s.me,s.dp=np.nanmean(x,0),np.nanstd(x,0)+1e-6; s.f=np.isnan(x).mean(0)>.005
    def __call__(s,x): z=np.clip((x-s.me)/s.dp,-5,5); return torch.from_numpy(np.concatenate([np.nan_to_num(z,nan=0.),np.isnan(z[:,s.f])],1).astype(np.float32))
def treina(i):
    x=np.asarray(X[i]); p=Prep(x[::7]); torch.manual_seed(sem); rng=np.random.default_rng(sem); sy=float(y[i].std()); lead=N.index('lead'); r=Rede(len(N)+int(p.f.sum())); em=Rede(len(N)+int(p.f.sum())); em.load_state_dict(r.state_dict()); em.eval(); op=torch.optim.AdamW(r.parameters(),1e-3,weight_decay=1e-2); pr,pe=list(r.parameters()),list(em.parameters())
    yy=(y[i]/sy).astype(np.float32); r.train()
    for it in range(PASSOS):
        for q in op.param_groups: q['lr']=5e-4*(1+math.cos(math.pi*it/PASSOS))
        j=rng.integers(0,len(i),BS); m,sc=r(p(x[j])); l=crps(m,sc,torch.from_numpy(yy[j])); op.zero_grad(); l.backward(); op.step()
        with torch.no_grad(): torch._foreach_lerp_(pe,pr,1-min(.999,(1+it)/(10+it)))
    return em,p,sy
def aplica(mod,x):
    em,p,sy=mod; o=[]
    with torch.no_grad():
        for i in range(0,len(x),200000): a,b=em(p(np.asarray(x[i:i+200000]))); o.append((a.numpy()*sy,b.numpy()*sy))
    return np.concatenate([a for a,_ in o]),np.concatenate([b for _,b in o])
if modo=='fold':
    F=np.load('s4/fold_ref.npz'); fold=F['fold']; te=h>=a0; assert np.array_equal(s[te],F['s']) and np.array_equal(h[te],F['h']); P=np.full((len(y),2),np.nan,np.float32)
    for k in range(5):
        fora=fold==k; perto=np.zeros(len(fora),bool)
        for i in np.flatnonzero(fora&J['usa']): perto|=Q.km(J['lat'][i],J['lon'][i],J['lat'],J['lon'])<150
        m=treina(np.flatnonzero((h<a0-A.EMBARGO)&~(fora|perto)[s])); i=np.flatnonzero(te&fora[s]); P[i]=np.stack(aplica(m,X[i]),1); print(var,sem,k,f"filtro {np.abs(y[i]).mean():.4f} rede {np.abs(y[i]-P[i,0]).mean():.4f}",f'{time.time()-t0:.0f}s',flush=True)
    np.save(f's7/fold_{var}_s{sem}.npy',P[te])
else:
    C=np.load(f's5/cid_{var}.npz'); Xc,an,esc,yc=C['X'],C['an'],C['esc'],C['y']; assert list(C['nomes'])==N; k=len(N); Xc=Xc.copy(); Xc[...,N.index('lead')]=0; P=np.full((*an.shape,2),np.nan,np.float32); lo=Q.longe(list(range(14)),J); B=(A.blocos((2024,10,1),(2025,2,1),4) if os.environ.get('PRE')=='1' else A.blocos(meses=4))
    for a,b in B: m=treina(np.flatnonzero((h<a-A.EMBARGO)&lo[s])); u,v=aplica(m,Xc[:,a:b].reshape(-1,k)); P[:,a:b]=np.stack([u,v],1).reshape(14,b-a,3,2); print(var,sem,(a,b),f'{time.time()-t0:.0f}s',flush=True)
    Y=an+esc*P[...,0]; q=lambda z:np.nanmean(np.where(np.isfinite(P[...,0]),np.abs(yc[...,None]-z),np.nan),(0,1)).round(4); print(var,sem,'filtro',q(an),'rede',q(Y)); np.savez_compressed(f"s7/{'pre_' if os.environ.get('PRE')=='1' else ''}cid_{var}_s{sem}.npz",m=Y,dp=esc*P[...,1])
