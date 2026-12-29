"""MESTRE-APRENDIZ, optimised: same mathematics as ma.py, with the gradient of the whole memory derived by hand.
Forward, station-day D:  G_e = sum_h w phi phi',  c_e = sum_h w r phi,  S = Ga G,  b = Ga c,  A = I + S,  d = A^-1 b,  U_h = A^-1 phi_h,  mean m_h = phi_h'd,  variance share v_h = phi_h'U_h
Backward, with g = dL/dm and t = dL/dv (no new system to solve):
    l = sum_h g_h U_h ,   Q = -(l d' + d l')/2 - sum_h t_h U_h U_h' ,   Gb = Ga'Q ,   cb = Ga'l
    dL/dphi = g d + 2 t U + 2 w Gb phi + w r cb ,   dL/dw = phi'Gb phi + r phi'cb ,   dL/dr = w phi'cb ,   dL/dlog(rate) = -rate sum lag Ga (<Q,G> + <l,c>)"""
import torch,math,torch.nn as tn
from espera import Espera
class Memoria(torch.autograd.Function):
    @staticmethod
    def forward(ctx,ph,w,r,ltx,viva,atraso,mem):
        """ph[b,d,h,p] w,r[b,d,h]; viva[b,d] = 1 where the station already existed; mem = optional permutation of stations (negative control, no gradient)"""
        B,D,H,p=ph.shape; w=w*viva[...,None]; pw=ph*w[...,None]; G=pw.mT@ph; c=(pw.mT@r[...,None])[...,0]; e=torch.arange(D,device=ph.device); lag=(e[:,None]-atraso-e[None]).to(ph.dtype); tx=torch.exp(ltx); Ga=torch.where(lag>=0,torch.exp(-tx*lag.clamp(min=0)),torch.zeros((),dtype=ph.dtype,device=ph.device)); G_,c_=(G,c) if mem is None else (G[mem],c[mem])
        S=(Ga@G_.reshape(B,D,p*p)).reshape(B,D,p,p); b=Ga@c_; L=torch.linalg.cholesky_ex(S+torch.eye(p,dtype=ph.dtype,device=ph.device)).L; X=torch.linalg.solve_triangular(L.mT,torch.linalg.solve_triangular(L,torch.cat([b[...,None],ph.mT],-1),upper=False),upper=True); d,U=X[...,0],X[...,1:].mT
        ctx.save_for_backward(ph,w,r,G,c,Ga,lag,tx,d,U); ctx.viva=viva; return (ph@d[...,None])[...,0],(ph*U).sum(-1)
    @staticmethod
    def backward(ctx,g,t):
        ph,w,r,G,c,Ga,lag,tx,d,U=ctx.saved_tensors; B,D,H,p=ph.shape; l=(U.mT@g[...,None])[...,0]; ld=l[...,None]*d[...,None,:]; Q=-(ld+ld.mT)/2-(t[...,None]*U).mT@U; Gb=(Ga.T@Q.reshape(B,D,p*p)).reshape(B,D,p,p); cb=Ga.T@l; pG=ph@Gb; pc=(ph@cb[...,None])[...,0]
        dph=g[...,None]*d[...,None,:]+2*t[...,None]*U+2*w[...,None]*pG+(w*r)[...,None]*cb[...,None,:]; dw=((pG*ph).sum(-1)+r*pc)*ctx.viva[...,None]; K=torch.einsum('bdx,bex->de',Q.reshape(B,D,p*p),G.reshape(B,D,p*p))+torch.einsum('bdx,bex->de',l,c); return dph,dw,w*pc,-tx*(lag.clamp(min=0)*Ga*K).sum(),None,None,None
class MA(tn.Module):
    def __init__(s,k,H=64,p=32,meia=270.,kappa=.3,queda=.1,pesos=True):
        super().__init__(); s.p,s.pesos=p,pesos; s.c1,s.c2,s.sai=tn.Linear(k,H),tn.Linear(H,H),tn.Linear(H,2+p); s.lin=tn.Linear(k,1+p); s.q=tn.Dropout(queda)
        with torch.no_grad(): s.sai.weight.mul_(.1); s.sai.bias.zero_(); s.lin.weight.mul_(.1); s.lin.weight[0].zero_(); s.lin.bias.zero_(); (s.lin.bias.__setitem__(1,.2) if p else None)
        s.ltx=tn.Parameter(torch.tensor(math.log(math.log(2)/meia))); s.lka=tn.Parameter(torch.tensor(math.log(kappa)))
    def tronco(s,z):
        h=tn.functional.silu(s.c1(z)); h=h+tn.functional.silu(s.c2(s.q(h))); o,l=s.sai(s.q(h)),s.lin(z); return o[...,0]+l[...,0],o[...,2:]+l[...,1:],tn.functional.softplus(o[...,1]+.5413)+.05
    def forward(s,Z,Y,M,ini=None,atraso=2,mem=None,peso=1.):
        """Z[b,day,hour,k] Y,M[b,day,hour]; ini[b] = first day with observations. Memory used on day D: days ini..D-atraso only. mem: optional permutation of stations whose memory is used (negative control); peso = weight of one row relative to training (1/3 when rows are hourly instead of 3-hourly)"""
        f,ph,sg=s.tronco(Z)
        if s.p==0: return f,sg
        w=torch.exp(s.lka)*M*peso; w=w/sg**2 if s.pesos else w; viva=torch.ones_like(M[...,0]) if ini is None else (torch.arange(Z.shape[1],device=Z.device)[None]>=ini[:,None]).to(Z.dtype)
        m,v=Memoria.apply(ph,w,(Y-f)*M,s.ltx,viva,atraso,mem); return f+m,sg*torch.sqrt(1+v)
def crps(m,s,y): z=(y-m)/s; return s*(z*torch.erf(z/math.sqrt(2))+2*torch.exp(-z*z/2)/math.sqrt(2*math.pi)-1/math.sqrt(math.pi))
def treina(Z,Y,M,passos=600,lote=48,lr=2e-3,sem=0,novo=True,perda='crps',**kw):
    """Z,Y,M on the GPU: training stations x training days only"""
    torch.manual_seed(sem); g=torch.Generator(device=Z.device).manual_seed(sem); r=MA(Z.shape[-1],**kw).to(Z.device); em=MA(Z.shape[-1],**kw).to(Z.device); em.load_state_dict(r.state_dict()); em.eval()
    nd=[q for n,q in r.named_parameters() if n in('ltx','lka')]; op=torch.optim.AdamW([dict(params=[q for n,q in r.named_parameters() if n not in('ltx','lka')],weight_decay=1e-2),dict(params=nd,weight_decay=0.)],lr); D=Z.shape[1]; dia=torch.arange(D,device=Z.device)
    dorme=Espera(Z.device)
    for it in range(passos):
        a=lr*min(1,(it+1)/50)*.5*(1+math.cos(math.pi*it/passos)); [q.__setitem__('lr',a) for q in op.param_groups]; i=torch.randint(0,Z.shape[0],(lote,),generator=g,device=Z.device)
        ini=torch.randint(0,int(D*.8),(lote,),generator=g,device=Z.device)*(torch.rand(lote,generator=g,device=Z.device)<.5) if novo else torch.zeros(lote,dtype=torch.long,device=Z.device)
        m,sc=r(Z[i],Y[i],M[i],ini); peso=M[i]*(dia[None]>=ini[:,None])[...,None]; e=crps(m,sc,Y[i]) if perda=='crps' else (m-Y[i]).abs()+.2*crps(m,sc,Y[i]); l=(e*peso).sum()/peso.sum(); op.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(r.parameters(),1.); op.step()
        with torch.no_grad(): torch._foreach_lerp_(list(em.parameters()),list(r.parameters()),1-min(.995,(1+it)/(10+it)))
        dorme()
    return em
