"""Trees on top of the filter. Test: 14 cities, leads 1-3, Feb 2025..Jan 2026, 4-month blocks, training strictly before each block minus 7 days.
unseen city: U14 = other cities only | UP = pool (0-6 h) only | UPC = pool + other cities (equal total weight) | ZP = UP with the pool target shuffled inside station x month x hour (negative control)
seen city:   S14 = all cities | SPC = pool + all cities
The city's own filter always starts from a prior without stations within 150 km (s4/priors618.pkl)."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,piscina as Q,piscina2 as Q2,agn2,numpy as np,time,pickle
br,sem=sys.argv[1],int(sys.argv[2]); t=time.time(); PR=pickle.load(open('s4/priors618.pkl','rb')); D=Q.cidades_ms(); X=an=None
for g,_ in Q.FORA:
    d={k:v[g] for k,v in D.items()}; x,N,a_,_=agn2.atributos(d,A.LAT[g],A.LON[g],[PR[tuple(g),l][1] for l in range(3)])
    if X is None: X=np.empty((14,*x.shape[1:]),np.float32); an=np.empty((14,*a_.shape[1:]),np.float32)
    X[g]=x; an[g]=a_
y=D['obs'][...,0][...,None]; al=y-an; nc,n,nl,k=X.shape; del D; hB=np.broadcast_to(np.arange(n)[None,:,None],al.shape); cB=np.broadcast_to(np.arange(nc)[:,None,None],al.shape); P=np.full(al.shape,np.nan,np.float32); par=dict(seed=sem); usa_p=br in('UP','UPC','ZP','SPC'); usa_c=br in('U14','UPC','S14','SPC')
if usa_p:
    R,NP=Q2.linhas2(PR['geral']); assert NP==N; J=Q.info(); yr=R['y']
    if br=='ZP': rng=np.random.default_rng(sem); g=R['s'].astype(np.int64)*100000+(R['h']//(24*30))*24+R['h']%24; o=np.lexsort((rng.random(len(g)),g)); o2=np.argsort(g,kind='stable'); yr=yr.copy(); yr[o2]=R['y'][o]
GR=[(list(range(14)),set())] if br[0]=='S' else [(list(range(14)),set(range(14)))] if br in('UP','ZP') else Q.FORA
PRE=os.environ.get('PRE')=='1'  # PRE=1: only Oct 2024..Jan 2025, used to fit the lead shrinkage before the first test block
for a,b in(A.blocos((2024,10,1),(2025,2,1),4) if PRE else A.blocos(meses=4)):
    for grupo,fora in GR:
        lim=a-A.EMBARGO; XA=yA=XB=yB=None
        if usa_p:
            ma=R['h']<lim
            if fora: ma&=Q.longe(sorted(fora),J)[R['s']]
            i=np.flatnonzero(ma); XA=np.asarray(R['X'][i]); yA=yr[i]
        if usa_c: mb=np.isfinite(al)&(hB>=28*24)&(hB%2==0)&(hB<lim)&~np.isin(cB,sorted(fora)); XB=X[mb]; yB=al[mb]
        f=Q.treina_mista(XA,yA,XB,yB,par=par)
        for c in grupo: P[c,a:b]=f.predict(X[c,a:b].reshape(-1,k),num_threads=8).reshape(b-a,nl)
        print(br,sem,(a,b),grupo[:4],0 if yA is None else len(yA),0 if yB is None else len(yB),f'{time.time()-t:.0f}s',flush=True); del XA
np.save(f"s4/{'pre_' if PRE else ''}{br}_s{sem}.npy",P+an); print(br,sem,'MAE',np.nanmean(np.abs(y-P-an),(0,1)).round(4),f'{time.time()-t:.0f}s',flush=True)
