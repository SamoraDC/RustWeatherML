"""The network of a4_rede.py as a library (same architecture, loss, optimiser and early stopping), plus the simpler training rule 'fixo': exactly 3000 steps, step size falling as a half cosine from 1e-3 to 0, no validation, no refit."""
from comum import *
import torch,torch.nn as tn,math; dev='cuda'
class Rede(tn.Module):
    def __init__(s,k,H=128,d=.1):
        super().__init__(); s.f=tn.Sequential(tn.Linear(k,H),tn.SiLU(),tn.Dropout(d),tn.Linear(H,H),tn.SiLU(),tn.Dropout(d),tn.Linear(H,2)); tn.init.zeros_(s.f[-1].weight); tn.init.zeros_(s.f[-1].bias)
    def forward(s,x): o=s.f(x); return o[:,0],torch.nn.functional.softplus(o[:,1]+.5413)+1e-3
def crps(m,s,y): z=(y-m)/s; return (s*(z*torch.erf(z/math.sqrt(2))+2*torch.exp(-z*z/2)/math.sqrt(2*math.pi)-1/math.sqrt(math.pi))).mean()
def treina(x,t,sem,ep=40,xv=None,tv=None,pac=5,bs=1024,passos=None,H=128,d=.1):
    torch.manual_seed(sem); g=torch.Generator(device=dev).manual_seed(sem); r=Rede(x.shape[1],H,d).to(dev); em=Rede(x.shape[1],H,d).to(dev); em.load_state_dict(r.state_dict()); em.eval(); op=torch.optim.AdamW(r.parameters(),lr=1e-3,weight_decay=1e-2,fused=True); best=(9.,0); pr=list(r.parameters()); pe=list(em.parameters()); it=0
    if passos: ep=passos//(len(x)//bs)+1
    for e in range(ep):
        r.train(); p=torch.randperm(len(x),device=dev,generator=g)
        for i in range(0,len(x)-bs+1,bs):
            if passos:
                if it>=passos: break
                for q in op.param_groups: q['lr']=5e-4*(1+math.cos(math.pi*it/passos))
            j=p[i:i+bs]; m,s=r(x[j]); l=crps(m,s,t[j]); op.zero_grad(set_to_none=True); l.backward(); op.step(); it+=1; dd=min(.999,(1+it)/(10+it))
            with torch.no_grad(): torch._foreach_lerp_(pe,pr,1-dd)
        if xv is not None:
            with torch.no_grad(): m,s=em(xv); q=float(crps(m,s,tv))
            if q<best[0]: best=(q,e+1)
            elif e+1-best[1]>=pac: break
    return em,best
def aplica(r,x):
    with torch.no_grad(): L=[r(x[i:i+200000]) for i in range(0,len(x),200000)]
    return torch.cat([a for a,_ in L]).cpu().numpy(),torch.cat([b for _,b in L]).cpu().numpy()
class Dados:
    """flat rows of one feature table (v = 'v3', 'agn' or 'uniao' = both, target against the mean of the two references)"""
    def __init__(s,v,falso=False):
        if v=='uniao':
            X,N,b,y=tabela('v3'); X2,N2,b2,_=tabela('agn'); i=[j for j,q in enumerate(N2) if q not in N]; X=np.concatenate([X,X2[...,i],(b2-b)[...,None]],-1); N=N+[N2[j] for j in i]+['ref_dif']; b=.5*(b+b2)
        else: X,N,b,y=tabela(v)
        if falso: X=A.permuta_dias(X,semente=5)
        s.b,s.y,s.N=b,y,N; al=(y-b).astype(np.float32); s.f=X.shape[:3]; s.h,s.c,s.base=linhas(*s.f,al.reshape(-1)); s.Z=X.reshape(-1,X.shape[-1]).astype(np.float32); s.ya=al.reshape(-1); s.um=None
        if 'city' in N: s.um=np.eye(s.f[0],dtype=np.float32)[s.c]; s.Z=np.delete(s.Z,N.index('city'),1)
        s.falta=np.isnan(s.Z).mean(0)>.005
    def escala(s,tr): s.me,s.dp=np.nanmean(s.Z[tr],0),np.nanstd(s.Z[tr],0)+1e-6; s.sy=s.ya[tr].std()
    def x(s,q): z=np.clip((s.Z[q]-s.me)/s.dp,-5,5); fl=np.isnan(z[:,s.falta]).astype(np.float32); return torch.from_numpy(np.concatenate([np.nan_to_num(z,nan=0.),fl]+([s.um[q]] if s.um is not None else []),1).astype(np.float32)).to(dev)
    def t(s,q): return torch.from_numpy(s.ya[q]/s.sy).to(dev)
def bloco(D,tr,te,a,sem,regra='parada',H=128):
    """trains on the boolean rows tr (all before a-7d) and predicts te: mean and scale of the target in C"""
    D.escala(tr); cut=a-A.EMBARGO
    if regra=='fixo': r,_=treina(D.x(tr),D.t(tr),sem,passos=3000,H=H)
    else: v=tr&(D.h>=cut-56*24); d=tr&(D.h<cut-56*24-A.EMBARGO); _,(q,ep)=treina(D.x(d),D.t(d),sem,40,D.x(v),D.t(v),H=H); r,_=treina(D.x(tr),D.t(tr),sem,max(ep,2),H=H)
    m,s=aplica(r,D.x(te)); return m*D.sy,s*D.sy,r
