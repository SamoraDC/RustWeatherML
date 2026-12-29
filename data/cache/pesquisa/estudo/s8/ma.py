"""MESTRE-APRENDIZ (master-apprentice), model written from scratch.
Hypothesis: every station answers the same weather through a few shared, non-linear directions phi(z); what differs is the station's own coefficient vector, which drifts slowly.
    y_t = f(z_t) + phi(z_t)'d_s + sigma(z_t) eps,      d_s ~ N(0, I) before any data,     information of the past fades by gamma per day
Apprentice (closed form, no training): S = sum gamma^age w phi phi',  b = sum gamma^age w phi (y - f),  w = kappa/sigma^2,  d = (I + S)^-1 b
    forecast mean  f + phi'd ,   forecast scale  sigma sqrt(1 + phi'(I+S)^-1 phi)
With phi fixed to the filter's regressors this IS the old hierarchical filter; with phi = 0 it is a plain global network.
Master (f, phi, sigma: one tiny network): trained on the error made AFTER the apprentice has learned from the past only, each station pretending to be installed on a random day."""
import torch,math,torch.nn as tn
class MA(tn.Module):
    def __init__(s,k,H=64,p=32,meia=270.,kappa=.3,queda=.1,pesos=True):
        super().__init__(); s.p,s.pesos=p,pesos; s.c1,s.c2,s.sai=tn.Linear(k,H),tn.Linear(H,H),tn.Linear(H,2+p); s.lin=tn.Linear(k,1+p); s.q=tn.Dropout(queda)
        with torch.no_grad(): s.sai.weight.mul_(.1); s.sai.bias.zero_(); s.lin.weight.mul_(.1); s.lin.weight[0].zero_(); s.lin.bias.zero_(); (s.lin.bias.__setitem__(1,.2) if p else None)
        s.ltx=tn.Parameter(torch.tensor(math.log(math.log(2)/meia))); s.lka=tn.Parameter(torch.tensor(math.log(kappa)))
    def tronco(s,z):
        h=tn.functional.silu(s.c1(z)); h=h+tn.functional.silu(s.c2(s.q(h))); o,l=s.sai(s.q(h)),s.lin(z); return o[...,0]+l[...,0],o[...,2:]+l[...,1:],tn.functional.softplus(o[...,1]+.5413)+.05
    def forward(s,Z,Y,M,ini=None,atraso=2):
        """Z[b,day,hour,k] Y,M[b,day,hour]; ini[b] = first day with observations. Memory used on day D: days ini..D-atraso only."""
        f,ph,sg=s.tronco(Z)
        if s.p==0: return f,sg
        B,D=Z.shape[:2]; w=torch.exp(s.lka)*M; w=w/sg**2 if s.pesos else w; r=(Y-f)*M; pw=ph*w[...,None]
        G=torch.einsum('bdhi,bdhj->bdij',pw,ph); c=torch.einsum('bdhi,bdh->bdi',pw,r); d=torch.arange(D,device=Z.device); lag=d[:,None]-atraso-d[None]; Ga=torch.where(lag>=0,torch.exp(-torch.exp(s.ltx)*lag.clamp(min=0)),0.)
        if ini is not None: v=(d[None]>=ini[:,None]).to(G.dtype); G=G*v[:,:,None,None]; c=c*v[:,:,None]
        S=torch.einsum('de,beij->bdij',Ga,G); b=torch.einsum('de,bei->bdi',Ga,c); L=torch.linalg.cholesky(S+torch.eye(s.p,device=Z.device)); dl=torch.cholesky_solve(b[...,None],L)[...,0]
        u=torch.linalg.solve_triangular(L,ph.transpose(-1,-2),upper=False); return f+torch.einsum('bdhi,bdi->bdh',ph,dl),sg*torch.sqrt(1+(u*u).sum(-2))
def crps(m,s,y): z=(y-m)/s; return s*(z*torch.erf(z/math.sqrt(2))+2*torch.exp(-z*z/2)/math.sqrt(2*math.pi)-1/math.sqrt(math.pi))
def treina(Z,Y,M,passos=1200,lote=48,lr=2e-3,sem=0,novo=True,**kw):
    """Z,Y,M on the GPU: training stations x training days only"""
    torch.manual_seed(sem); g=torch.Generator(device=Z.device).manual_seed(sem); r=MA(Z.shape[-1],**kw).to(Z.device); em=MA(Z.shape[-1],**kw).to(Z.device); em.load_state_dict(r.state_dict()); em.eval()
    nd=[q for n,q in r.named_parameters() if n in('ltx','lka')]; op=torch.optim.AdamW([dict(params=[q for n,q in r.named_parameters() if n not in('ltx','lka')],weight_decay=1e-2),dict(params=nd,weight_decay=0.)],lr); D=Z.shape[1]; dia=torch.arange(D,device=Z.device)
    for it in range(passos):
        a=lr*min(1,(it+1)/50)*.5*(1+math.cos(math.pi*it/passos)); [q.__setitem__('lr',a) for q in op.param_groups]; i=torch.randint(0,Z.shape[0],(lote,),generator=g,device=Z.device)
        ini=torch.randint(0,int(D*.8),(lote,),generator=g,device=Z.device)*(torch.rand(lote,generator=g,device=Z.device)<.5) if novo else torch.zeros(lote,dtype=torch.long,device=Z.device)
        m,sc=r(Z[i],Y[i],M[i],ini); peso=M[i]*(dia[None]>=ini[:,None])[...,None]; l=(crps(m,sc,Y[i])*peso).sum()/peso.sum(); op.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(r.parameters(),1.); op.step()
        with torch.no_grad(): torch._foreach_lerp_(list(em.parameters()),list(r.parameters()),1-min(.995,(1+it)/(10+it)))
    return em
def denso(X,y,s,h,U,k):
    """table rows (3-hourly) -> [station, day, 8, k]"""
    import numpy as np
    nd=int(h.max())//24+1; ix=np.full(int(s.max())+1,-1); ix[U]=np.arange(len(U)); a,d,q=ix[s],h//24,(h%24)//3; Z=np.zeros((len(U),nd,8,k),np.float32); Y=np.zeros((len(U),nd,8),np.float32); M=np.zeros_like(Y); Z[a,d,q]=X; Y[a,d,q]=y; M[a,d,q]=1; return Z,Y,M
