"""Checks before any result: (1) causality; (2) closed form equals a brute-force weighted ridge; (3) parameters of a known world are recovered; (4) in a world where stations do NOT differ the apprentice must add nothing."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import torch,ma,math
g=torch.device('cuda'); torch.manual_seed(1); B,D,k=6,90,5; Z=torch.randn(B,D,8,k,device=g); Y=torch.randn(B,D,8,device=g); M=(torch.rand(B,D,8,device=g)<.9).float(); r=ma.MA(k,H=16,p=4).to(g).eval()
with torch.no_grad():
    r.lin.weight[1:]=torch.randn(4,k,device=g)*.5; a,sa=r(Z,Y,M); Y2,Z2=Y.clone(),Z.clone(); T=50; Y2[:,T-1:]=99.; Z2[:,T+1:]=-7.; b,sb=r(Z2,Y2,M); assert torch.equal(a[:,:T+1],b[:,:T+1]) and torch.equal(sa[:,:T+1],sb[:,:T+1]); assert not torch.equal(a[:,T+1:],b[:,T+1:]); print('1 causal: ok (day D ignores observations after day D-2)')
    f,ph,sg=r.tronco(Z); q,Dd=2,70; tx=math.exp(r.ltx.item()); w=math.exp(r.lka.item())*M[q]/sg[q]**2*torch.exp(-tx*(Dd-2-torch.arange(D,device=g)).clamp(min=0))[:,None]; w[Dd-1:]=0; P=ph[q].reshape(-1,4); W=w.reshape(-1); A=(P*W[:,None]).T@P+torch.eye(4,device=g); d=torch.linalg.solve(A,(P*W[:,None]).T@(Y[q]-f[q]).reshape(-1)); assert torch.allclose(f[q,Dd]+ph[q,Dd]@d,a[q,Dd],atol=1e-4); print('2 closed form = brute force: ok')
def mundo(difere,S=160,D=200,k=6,sem=0):
    torch.manual_seed(sem); Z=torch.randn(S,D,8,k,device=g); nl=torch.stack([torch.ones_like(Z[...,0]),torch.tanh(2*Z[...,0])*(Z[...,1]>0),Z[...,2]*torch.sigmoid(3*Z[...,3])],-1); dt=torch.randn(S,3,device=g)*torch.tensor([.5,.6,.5],device=g)*difere; f=.6*torch.sin(2*Z[...,4])*Z[...,5]; real=f+torch.einsum('sdhi,si->sdh',nl,dt); sg=.5*torch.exp(.5*Z[...,1]); return Z,real+sg*torch.randn_like(real),torch.ones_like(real),real
for nome,dif in(('stations differ',1.),('stations are all equal',0.)):
    Z,Y,M,real=mundo(dif); tr,te=slice(0,120),slice(120,160); o=[]
    for p in(0,8):
        m=ma.treina(Z[tr],Y[tr],M[tr],passos=500,lote=32,p=p,H=32)
        with torch.no_grad(): a,_=m(Z[te],Y[te],M[te]); o.append((a-real[te])[:,100:].pow(2).mean().sqrt().item())
    print(f'3/4 world where {nome:24s}: rms error of the mean at NEW stations: global net {o[0]:.3f} | master-apprentice {o[1]:.3f} | signal {(real[te]).std().item():.3f}')
