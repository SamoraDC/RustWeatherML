"""H-R1: how much rain in a 6-hour window. Held-out REGIONS of the gauge pool (5 folds of 8 x 8 degree cells, 150 km buffer), trained before Feb 2025, scored Feb 2025..Jan 2026 (0-6 h forecasts).
G = trees for P(amount >= x) with x as a monotone input | B = climate of amounts given the mean of the models (40 bins, the calibrated mean) | Bs = same, bins by month half-year | cru = mean of the models as a single value"""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,piscina as Q,numpy as np,lightgbm as lgb,time
sem=int(sys.argv[1]); t=time.time(); Z=np.load('s6/pool.npz'); C=list(np.load('s6/cid.npz')['nomes']); X,mm,ix=Z['X'],Z['mm'],Z['ix']; J=Q.info(); S,n,k=X.shape; w=np.arange(n)*6; a=A.hora(2025,2,1); G=np.array([.1,.5,1,2,3,5,7.5,10,15,20,30,40,60,80,120]); dx=np.diff(np.concatenate([[0],G])); cel=np.floor((J['lat'][ix]+90)/8).astype(int)*100+np.floor((J['lon'][ix]+180)/8).astype(int); u,inv=np.unique(cel,return_inverse=True); fold=np.random.default_rng(20261225).permutation(len(u))[inv]%5; rng=np.random.default_rng(sem); m=X[...,C.index('mm')]**2; val=np.isfinite(mm)&np.isfinite(m); tr0=val&(w<a-A.EMBARGO)&(w>=14*24); te=val&(w>=a); P={q:np.full((S,n,len(G)),np.nan,np.float32) for q in('G','B','Bs')}; mes=((w//24)%365)[None]; verao=np.broadcast_to((mes<90)|(mes>=242),val.shape)  # fev=0: out..abr
par=dict(A.GBDT,objective='binary',learning_rate=.06,num_leaves=47,min_data_in_leaf=300,seed=sem,num_threads=6,monotone_constraints=[0]*k+[-1])
def esfria(H): return np.minimum.accumulate(H,-1)
for f in range(5):
    fora=fold==f; perto=np.array([Q.km(J['lat'][ix[i]],J['lon'][ix[i]],J['lat'][ix[fora]],J['lon'][ix[fora]]).min()<150 for i in range(S)]); tr=tr0&~perto[:,None]; T=te&fora[:,None]; xt,yt=X[tr],mm[tr]; R=3; g=rng.integers(0,len(G),(len(yt),R)); XX=np.concatenate([np.repeat(xt,R,0),np.log(G[g]).reshape(-1,1).astype(np.float32)],1); yy=(np.repeat(yt[:,None],R,1)>=G[g]).reshape(-1).astype(np.float32)
    with A.vaga(): h=lgb.train(par,lgb.Dataset(XX,yy),350)
    xs=X[T]; P['G'][T]=esfria(np.stack([h.predict(np.concatenate([xs,np.full((len(xs),1),np.log(x),np.float32)],1),num_threads=6) for x in G],-1))
    for nome,est in(('B',None),('Bs',verao)):
        for e in((None,) if est is None else (True,False)):
            a1=tr if e is None else tr&(est==e); a2=T if e is None else T&(est==e); q=np.unique(np.quantile(m[a1],np.linspace(0,1,41)[1:-1])); i=np.digitize(m[a1],q); H=np.stack([[(mm[a1][i==b]>=x).mean() for x in G] for b in range(len(q)+1)]); P[nome][a2]=H[np.digitize(m[a2],q)]
    print(sem,f,len(yy),f'{time.time()-t:.0f}s',flush=True)
P['cru']=(m[...,None]>=G).astype(np.float32); o=(mm[...,None]>=G).astype(np.float32); L={q:np.where(te,((p-o)**2*dx).sum(-1),np.nan) for q,p in P.items()}; np.savez_compressed(f's6/quant_s{sem}.npz',G=P['G'],te=te); sm=(w-a)//(24*28)
def cmp(x,y):
    s=[(np.nansum(L[x][:,sm==j]),np.nansum(L[y][:,sm==j])) for j in range(13)]; s=np.array(s); B=np.stack([np.bincount(np.random.default_rng(i).integers(0,13,13),minlength=13) for i in range(1000)]); d=100*(1-(B@s[:,1])/(B@s[:,0])); return f"{100*(1-s[:,1].sum()/s[:,0].sum()):+.2f}% [{np.percentile(d,2.5):+.2f};{np.percentile(d,97.5):+.2f}]"
print({q:round(float(np.nanmean(l)),4) for q,l in L.items()}); r={f'G x {q}':cmp(q,'G') for q in('B','Bs','cru')}; print(r); A.registra('s6_quantidade',tipo='H-R1',semente=sem,crps={q:float(np.nanmean(l)) for q,l in L.items()},**r)
for x in(.1,1,5,10,20): j=list(G).index(x); b=lambda p:np.nanmean(np.where(te,(p[...,j]-o[...,j])**2,np.nan)); print(f'>= {x} mm: freq {100*np.nanmean(np.where(te,o[...,j],np.nan)):.2f}% Brier x100 G {100*b(P["G"]):.3f} B {100*b(P["B"]):.3f} ganho {100*(1-b(P["G"])/b(P["B"])):+.1f}%')
