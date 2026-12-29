"""H-N1: pooled MLP. usage: a4_rede.py features seed[,seed] [variant]. Inputs = the tree features, standardised on the training rows, clipped to +-5, missing -> 0 plus a flag for columns missing in > 0.5 % of rows;
v3: the integer city code becomes a one-hot vector. 2 hidden layers of 128 SiLU units, dropout 0.1, output mean and log scale, loss = closed-form CRPS of a normal, AdamW lr 1e-3 wd 1e-2, batch 1024, weight average (EMA 0.999).
Epochs: chosen on the last 56 days before the training cut (7-day embargo before them, patience 5, max 40), then refit from scratch on all training rows for that number of epochs.
variant 'falso' = control: whole days of the features shuffled inside city and month."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/l1')
from comum import *
import torch,torch.nn as tn,math; dev='cuda'; torch.backends.cudnn.benchmark=True
v=sys.argv[1]; var=sys.argv[3] if len(sys.argv)>3 else 'real'
X,N,b,y=tabela(v); al=(y-b).astype(np.float32)
if var=='falso': X=A.permuta_dias(X,semente=5)
nc,n,nl,k=X.shape; h,c,base=linhas(nc,n,nl,al.reshape(-1)); Z=X.reshape(-1,k).astype(np.float32); ya=al.reshape(-1); del X
if 'city' in N: i=N.index('city'); um=np.eye(nc,dtype=np.float32)[c]; Z=np.delete(Z,i,1); cols=Z.shape[1]
else: um=None
falta=np.isnan(Z).mean(0)>.005
class Rede(tn.Module):
    def __init__(s,k,H=128,d=.1):
        super().__init__(); s.f=tn.Sequential(tn.Linear(k,H),tn.SiLU(),tn.Dropout(d),tn.Linear(H,H),tn.SiLU(),tn.Dropout(d),tn.Linear(H,2)); tn.init.zeros_(s.f[-1].weight); tn.init.zeros_(s.f[-1].bias)
    def forward(s,x): o=s.f(x); return o[:,0],torch.nn.functional.softplus(o[:,1]+.5413)+1e-3
def crps(m,s,y): z=(y-m)/s; return (s*(z*torch.erf(z/math.sqrt(2))+2*torch.exp(-z*z/2)/math.sqrt(2*math.pi)-1/math.sqrt(math.pi))).mean()
def treina(x,t,ep,sem,xv=None,tv=None,pac=5,bs=1024):
    torch.manual_seed(sem); g=torch.Generator(device=dev).manual_seed(sem); r=Rede(x.shape[1]).to(dev); em=Rede(x.shape[1]).to(dev); em.load_state_dict(r.state_dict()); em.eval(); op=torch.optim.AdamW(r.parameters(),lr=1e-3,weight_decay=1e-2,fused=True); best=(9.,0); hist=[]; pr=list(r.parameters()); pe=list(em.parameters()); it=0
    for e in range(ep):
        r.train(); p=torch.randperm(len(x),device=dev,generator=g)
        for i in range(0,len(x)-bs+1,bs):
            j=p[i:i+bs]; m,s=r(x[j]); l=crps(m,s,t[j]); op.zero_grad(set_to_none=True); l.backward(); op.step(); it+=1; d=min(.999,(1+it)/(10+it))
            with torch.no_grad(): torch._foreach_lerp_(pe,pr,1-d)
        if xv is not None:
            with torch.no_grad(): m,s=em(xv); q=float(crps(m,s,tv)); hist.append(round(q,4))
            if q<best[0]: best=(q,e+1)
            elif e+1-best[1]>=pac: break
    return em,best,hist
def aplica(r,x):
    with torch.no_grad(): L=[r(x[i:i+200000]) for i in range(0,len(x),200000)]
    return torch.cat([a for a,_ in L]).cpu().numpy(),torch.cat([a for _,a in L]).cpu().numpy()
for sem in map(int,sys.argv[2].split(',')):
    f=f'{AQ}/arr/rede_{var}_{v}_s{sem}'
    if os.path.exists(f+'.npy'): continue
    P=np.full(len(ya),np.nan,np.float32); S=P.copy(); t0=time.time(); eps=[]
    with A.vaga('gpu'):  # one acquisition per seed (about 1-2 min)
        for ib,(a,bb) in enumerate(B):
            cut=a-A.EMBARGO; tr=base&(h<cut); me,dp=np.nanmean(Z[tr],0),np.nanstd(Z[tr],0)+1e-6; sy=ya[tr].std()
            def ent(s): q=np.clip((Z[s]-me)/dp,-5,5); fl=np.isnan(q[:,falta]).astype(np.float32); q=np.nan_to_num(q,nan=0.); return torch.from_numpy(np.concatenate([q,fl]+([um[s]] if um is not None else []),1).astype(np.float32)).to(dev)
            val=tr&(h>=cut-56*24); dentro=tr&(h<cut-56*24-A.EMBARGO); te=(h>=a)&(h<bb); T=lambda s:torch.from_numpy(ya[s]/sy).to(dev)
            _,(q,ep),hist=treina(ent(dentro),T(dentro),40,sem,ent(val),T(val)); r,_,_=treina(ent(tr),T(tr),max(ep,2),sem); m,s=aplica(r,ent(te))
            P[te]=m*sy; S[te]=s*sy; eps.append(ep); print('   block',ib,'epochs',ep,'val CRPS',q,hist[:3],hist[-1],f'{time.time()-t0:.0f}s',flush=True)
            if ib in(2,4) and var=='real': torch.save(dict(sd=r.state_dict(),me=me,dp=dp,sy=sy,falta=falta,k=ent(np.flatnonzero(te)[:2]).shape[1]),f'{f}_b{ib}.pt')
    P=P.reshape(nc,n,nl)+b; S=S.reshape(nc,n,nl); np.save(f+'.npy',P.astype(np.float32)); np.save(f+'_dp.npy',S); print('net',var,v,sem,'epochs',eps,'MAE',np.nanmean(np.abs(y-P),(0,1)).round(4),'CRPS',np.nanmean(A.crps_normal(y,P,S),(0,1)).round(4),f'{time.time()-t0:.0f}s',flush=True)
