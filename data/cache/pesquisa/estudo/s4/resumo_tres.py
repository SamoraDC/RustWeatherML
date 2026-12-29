import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,piscina as Q,numpy as np
J=Q.info(); F=[np.load(f's4/tres_f{k}.npz') for k in range(5)]; ix=np.concatenate([f['ix'] for f in F]); red=J['rede'][ix]; L={n:np.concatenate([f[n] for f in F]).astype(np.float32) for n in('um','um270','tres','cru')}; z2=np.concatenate([f['z2'] for f in F]); nh=L['um'].shape[1]; sem=np.arange(nh)//168; ns=sem.max()+1
S={n:np.stack([np.nansum(np.where(sem==s,v,0),1) for s in range(ns)],1) for n,v in L.items()}; rng=np.random.default_rng(0); B=rng.integers(0,ns,(1000,ns)); w=np.stack([np.bincount(b,minlength=ns) for b in B],1)
def cmp(a,b,m):
    x,y=S[a][m].sum(0),S[b][m].sum(0); d=100*(1-(y@w)/(x@w)); return f"{100*(1-y.sum()/x.sum()):+.2f}% [{np.percentile(d,2.5):+.2f};{np.percentile(d,97.5):+.2f}] estacoes+ {100*np.mean(S[b][m].sum(1)<S[a][m].sum(1)):.0f}%"
for nome,m in(('todas',np.ones(len(ix),bool)),('INMET',red=='inmet'),('aeroportos',red!='inmet')):
    print(nome,m.sum(),{n:round(float(np.nanmean(v[m])),4) for n,v in L.items()},'| tres x um',cmp('um','tres',m),'| um270 x um',cmp('um','um270',m),'| z2 mediana',np.nanmedian(z2[m]).round(2))
    A.registra('s4_tres_niveis_'+nome,tipo='H-A11',mae={n:float(np.nanmean(v[m])) for n,v in L.items()},tres_x_um=cmp('um','tres',m))
