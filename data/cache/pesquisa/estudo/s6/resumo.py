import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,numpy as np,glob
F=sorted(glob.glob('s6/r_s*.npz')); y=np.load('s6/cid.npz')['y']; n=y.shape[1]; R=[np.load(f) for f in F]; ks=list(R[0]); P={k:np.mean([r[k] for r in R],0) for k in ks}; P['CP+P']=.5*P['CP']+.5*P['P']; P['C+P']=.5*P['C']+.5*P['P']; a=A.hora(2025,2,1)//6; w=np.arange(n); ok=(w>=a)&(w<A.hora(2026,2,1)//6)
# climatologia por cidade x janela x estacao do ano, so com o passado
cl=np.full((14,n),np.nan)
for c in range(14):
    for i in range(a,n): j=np.arange(i%4,i-8,4); d=np.abs((j-i)//4%365); d=np.minimum(d,365-d); z=y[c,j]; m=np.isfinite(z); pes=np.exp(-.5*(d[m]/25)**2); cl[c,i]=(np.sum(pes*z[m])+.2*3)/(pes.sum()+3)
Y=y[...,None]; val=ok[None,:,None]&np.isfinite(Y)&np.isfinite(P['C']); L={k:np.where(val,(p-Y)**2,np.nan) for k,p in P.items()}; L['clima']=np.where(val,(cl[...,None]-Y)**2,np.nan)
print('sementes',len(F),'chuva',np.nanmean(np.where(ok[None],y,np.nan),1).round(2))
for k,l in L.items():
    g=lambda r,**e:A.ganho(L[r],l,sem=7,**e) if False else None; b=np.nanmean(l,(0,1)); br=np.nanmean(l[:4],(0,1)); r=np.nanmean(L['clima'],(0,1)); rb=np.nanmean(L['clima'][:4],(0,1)); print(f"{k:6} Brier x100 {(100*b).round(2)} habilidade {(100*(1-b/r)).round(1)} | Brasil {(100*br).round(2)} habilidade {(100*(1-br/rb)).round(1)}")
sm=(w[ok]-a)//28; ns=sm.max()+1; rng=np.random.default_rng(0); B=np.stack([np.bincount(rng.integers(0,ns,ns),minlength=ns) for _ in range(2000)],1)
def cmp(x,z,c):
    p,q=(np.array([np.nansum(L[k][c][:,ok][:,sm==s]) for s in range(ns)]) for k in(x,z)); d=100*(1-(q@B)/(p@B)); return f"{100*(1-q.sum()/p.sum()):+.2f}% [{np.percentile(d,2.5):+.2f};{np.percentile(d,97.5):+.2f}]"
for x,z in(('C','CP'),('C','P'),('C','M'),('ref','P'),('C','C+P'),('ref','C')): u,b=cmp(x,z,range(14)),cmp(x,z,range(4)); print(f'{z} x {x}: todas {u} Brasil {b}'); A.registra(f's6_{z}_x_{x}',tipo='H-R2',sementes=len(F),todas=u,brasil=b)
q=np.linspace(0,1,11)
for nome,c in(('todas',range(14)),('Brasil',range(4))):
    p,o=P['CP'][c].ravel(),np.broadcast_to(Y,P['CP'].shape)[c].ravel(); m=val[c].ravel(); p,o=p[m],o[m]; i=np.clip(np.digitize(p,q)-1,0,9); print('confiabilidade CP',nome,[(int(100*p[i==k].mean()),int(100*o[i==k].mean())) for k in range(10) if (i==k).sum()>50])
