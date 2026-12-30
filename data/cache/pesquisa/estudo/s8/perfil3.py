import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import torch,time,math,ma2 as ma
g=torch.device('cuda'); Z=torch.randn(48,358,8,54,device=g); Y=torch.randn(48,358,8,device=g); M=torch.ones_like(Y); s=ma.MA(54).to(g); T={}
def tic(n):
    torch.cuda.synchronize(); a=time.time(); T.setdefault(n,[]).append(a-tic.t); tic.t=time.time()
for k in range(12):
    torch.cuda.synchronize(); tic.t=time.time(); f,ph,sg=s.tronco(Z); tic('network')
    D=358; w=torch.exp(s.lka)*M/sg**2; r=(Y-f)*M; pw=ph*w[...,None]; G=pw.transpose(-1,-2)@ph; tic('G full'); G=G[...,s.ii,s.jj]; tic('G lower entries'); c=torch.einsum('bdhi,bdh->bdi',pw,r); tic('c')
    d=torch.arange(D,device=g); lag=d[:,None]-2-d[None]; Ga=torch.where(lag>=0,torch.exp(-torch.exp(s.ltx)*lag.clamp(min=0)),0.); S=Ga@G; tic('decayed sums S'); b=Ga@c; tic('decayed sums b'); m,v=ma.Aprendiz.apply(S+(s.ii==s.jj).float(),b,ph,s.ii,s.jj); tic('apprentice'); l=ma.crps(f+m,sg*torch.sqrt(1+v),Y).mean(); tic('loss'); s.zero_grad(); l.backward(); tic('backward')
print({n:round(1000*sum(x[4:])/len(x[4:]),1) for n,x in T.items()})
