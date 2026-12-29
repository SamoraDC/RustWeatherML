"""H-A2 / H-A4 (pre-registered). Test: 14 cities, leads 1-3, 2025-02..2026-01, 4-month blocks; training strictly before each block minus 7 days.
arms: B pool 0-6 h only (unseen) | C pool + other cities at fixed leads, equal total weight (unseen) | D two stages: B, then few trees on the other cities with B as offset (unseen) | S pool + all cities incl. the target (seen) | Z shuffled pool target inside station and month (negative control)"""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,agn,piscina as Q,numpy as np,time
braco,sem=sys.argv[1],int(sys.argv[2]); t=time.time(); R,NP=Q.linhas(); J=Q.info(); D=Q.cidades_ms(); X,N,an,mu=agn.atributos(D,A.LAT,A.LON); assert N==NP; y=D['obs'][...,0][...,None]; al=y-an; nc,n,nl,k=X.shape; del D
P=np.full(al.shape,np.nan,np.float32); par=dict(seed=sem); hB=np.broadcast_to(np.arange(n)[None,:,None],al.shape); cB=np.broadcast_to(np.arange(nc)[:,None,None],al.shape); yr=R['y'].copy()
if braco=='Z':
    rng=np.random.default_rng(sem); g=R['s'].astype(np.int64)*10000+R['h']//(24*30)*24+R['h']%24; o=np.lexsort((rng.random(len(g)),g)); o2=np.argsort(g,kind='stable'); yr[o2]=R['y'][o]
for a,b in A.blocos(meses=4):
    for grupo,fora in (Q.FORA if braco!='S' else [(list(range(14)),set())]):
        lim=a-A.EMBARGO; ma=R['h']<lim
        if fora: ma&=Q.longe(fora,J)[R['s']]
        ia=np.flatnonzero(ma); XA=np.asarray(R['X'][ia]); yA=yr[ia]; mb=np.isfinite(al)&(hB>=28*24)&(hB%2==0)&(hB<lim)&~np.isin(cB,list(fora))
        if braco in('B','Z'): f=Q.treina_mista(XA,yA,par=par); pr=lambda x:f.predict(x,num_threads=8)
        elif braco in('C','S'): f=Q.treina_mista(XA,yA,X[mb],al[mb],par=par); pr=lambda x:f.predict(x,num_threads=8)
        elif braco=='D': f=Q.treina_mista(XA,yA,par=par); g=Q.treina_mista(None,None,X[mb],al[mb],par=dict(par,num_leaves=15,learning_rate=.03,min_data_in_leaf=1000),arvores=150,ini=f.predict(X[mb],num_threads=8)); pr=lambda x:f.predict(x,num_threads=8)+g.predict(x,num_threads=8)
        for c in grupo: P[c,a:b]=pr(X[c,a:b].reshape(-1,k)).reshape(b-a,nl)
        print(braco,sem,(a,b),grupo,len(yA),int(mb.sum()),f'{time.time()-t:.0f}s',flush=True)
np.save(f's4/{braco}_s{sem}.npy',P+an); print(braco,sem,'MAE',np.nanmean(np.abs(y-P-an),(0,1)).round(4),f'{time.time()-t:.0f}s',flush=True)
