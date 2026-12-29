"""Pool rows as dense tensors, with the same 5 regional folds (8-degree cells, 150 km buffer) of s4/arvores_fold.py."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import arnes as A,piscina as Q,numpy as np,json,ma
A0=A.hora(2025,2,1); LIM=(A0-A.EMBARGO)//24
def carrega(var='temp',tabela=None,tira=('lead','models')):
    d=f"{A.R}/linhas_pool/"+(tabela or (f"{var}_p3" if var.startswith("cru_") else f"explora_pool_{var}_p3"))+"/"; N=json.load(open(d+'nomes.json')); y,s,h=(np.load(d+k+'.npy') for k in('y','s','h')); X=np.load(d+'X.npy',mmap_mode='r'); ix=[i for i,n in enumerate(N) if n not in tira]; tr=h<LIM*24; am=np.asarray(X[np.flatnonzero(tr)[::9]])[:,ix]; me,dp=np.nanmean(am,0),np.nanstd(am,0)+1e-6; ey=float(y[tr].std())
    Z=np.nan_to_num(np.clip((np.asarray(X)[:,ix]-me)/dp,-5,5),copy=False).astype(np.float32); U=np.unique(s); return *ma.denso(Z,y/ey,s,h,U,len(ix)),U,ey,[N[i] for i in ix],(me,dp),(y,s,h)
def folds(U):
    J=Q.info(); cel=np.floor((J['lat']+90)/8).astype(int)*100+np.floor((J['lon']+180)/8).astype(int); u,inv=np.unique(cel,return_inverse=True); f=(np.random.default_rng(20261225).permutation(len(u))%5)[inv]; L=[]
    for k in range(5):
        fora=f==k; perto=np.zeros(len(fora),bool)
        for i in np.flatnonzero(fora&J['usa']): perto|=Q.km(J['lat'][i],J['lon'][i],J['lat'],J['lon'])<150
        L.append((np.flatnonzero(~(fora|perto)[U]),np.flatnonzero(fora[U])))
    return L,cel[U]
