"""Finite-size growth of run-to-run differences. Fixed before running.
S_j(k) = 24-h rms (day j+k) of the bias-free difference between the run of day j and the run of day j-1, k = age of the newer run in days. Norms: one city and model ('single'), and all physical models of Sao Paulo+Rio together ('joint').
lambda(delta) = sum ln(S(k1)/S(k0)) / sum(time to the first k1 with S(k1)>=sqrt2*S(k0), or to the last age if never) over all starts with S(k0) in [delta,sqrt2 delta) (occurrence/exposure form, so pairs that never double are counted).
Null: every age k taken from a pair 14-60 days away (same growth of the mean, same seasons, no continuity). If data = null the 'fast growth of small errors' is regression to the mean.
Second test: do two disjoint groups of models (IFS+ICON+ARPEGE, GFS+GEM+JMA) agree on which days have large jumps and fast growth? month-by-city means removed; null = dates shifted 14-60 days."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/p1')
from comum import *
d=np.load(P1+'/_d.npy'); R={}; rng=np.random.default_rng(5)
E=np.where(np.isfinite(dias(d)).sum(2)>=20,np.nanmean(dias(d)**2,2),np.nan)  # [c,day,k,m]
def pares(E,K):  # E[...,day,k] on valid day -> S2[...,j,k] with valid day j+k
    n=ND-K; return np.stack([E[...,k:n+k,k] for k in range(K)],-1)
def fs(S,K,TH):
    """S [n,K] rms"""
    num=np.zeros(len(TH)); den=np.zeros(len(TH)); nn=np.zeros(len(TH)); cz=np.zeros(len(TH))
    ok=np.isfinite(S).all(1); S=S[ok]; L=np.log(S)
    for k0 in range(K-1):
        b=np.floor(np.log2(S[:,k0]/TH[0])*2).astype(int); up=L[:,k0+1:]>=L[:,[k0]]+np.log(2)/2; tem=up.any(1); k1=np.where(tem,up.argmax(1)+k0+1,K-1); g=np.where(tem,L[np.arange(len(L)),k1]-L[:,k0],0)
        for i in range(len(TH)): s=b==i; num[i]+=g[s].sum(); den[i]+=(k1-k0)[s].sum(); nn[i]+=s.sum(); cz[i]+=(~tem[s]).sum()
    return num,den,nn,cz
TH=.25*2**(np.arange(9)/2)
def roda(X,K,nome):  # X [series,day,k] mean squares
    S=np.sqrt(pares(X,K)); n=S.shape[1]; f=lambda S:sum(np.array(fs(s,K,TH)) for s in S); a=f(S); lam=a[0]/a[1]; nb=60; NU=[]; BO=[]
    for _ in range(nb):
        Z=np.stack([S[:,np.clip(np.arange(n)+rng.choice([-1,1])*rng.integers(14,61),0,n-1),k] for k in range(K)],-1); z=f(Z); NU.append(z[0]/z[1])
        w=rng.integers(0,n//7,n//7); ix=(w[:,None]*7+np.arange(7)).ravel(); z=f(S[:,ix]); BO.append(z[0]/z[1])
    q=lambda x,p:np.nanpercentile(x,p,0).round(2).tolist(); r=dict(delta=TH.round(2).tolist(),n=a[2].astype(int).tolist(),censored=(a[3]/np.maximum(a[2],1)).round(2).tolist(),lam=lam.round(2).tolist(),lo=q(BO,2.5),hi=q(BO,97.5),null=q(NU,50),null_lo=q(NU,2.5),null_hi=q(NU,97.5)); R[nome]=r; print(nome); [print('  ',k.ljust(9),v) for k,v in r.items()]
fis=[0,1,3,4]
roda(np.stack([E[c,:,:7,m] for c in(0,1) for m in fis]),7,'single SP,RJ x 4 physical models, ages 0-6'); roda(np.stack([E[c,:,1:7,m] for c in(0,1) for m in fis]),6,'single, ages 1-6 (first hours left out)')
roda(np.nanmean(np.stack([E[c,:,1:7,m] for c in(0,1) for m in fis]),0,keepdims=True),6,'joint norm SP+RJ+4 models, ages 1-6'); roda(np.stack([E[c,:,1:7,6] for c in(0,1)]),6,'AIFS single, ages 1-6')
# ---- agreement between independent groups of models
def g2(ms):
    X=np.where(NINHO[:,None,None,ms],np.nan,E[:,:,:3][...,ms]); return pares(np.nanmean(X,-1),3)  # [c,j,k]
def sm(x):  # remove month x city mean, unit variance
    y=x.copy(); me=MES[:x.shape[1]]
    for c in range(len(x)):
        for m in range(1,13): s=me==m; y[c,s]-=np.nanmean(y[c,s]); 
        y[c]/=np.nanstd(y[c])
    return y
LA,LB=np.log(g2([0,2,5])),np.log(g2([1,3,4])); cc=lambda a,b:np.array([np.corrcoef(a[c][np.isfinite(a[c]+b[c])],b[c][np.isfinite(a[c]+b[c])])[0,1] for c in range(14)])
def parc(a,b,Z):  # partial correlation per city given controls Z (list)
    r=[]
    for c in range(14):
        ok=np.isfinite(a[c]+b[c]+sum(z[c] for z in Z)); X=np.stack([np.ones(ok.sum())]+[z[c][ok] for z in Z],1); f=lambda y:y-X@np.linalg.lstsq(X,y,rcond=None)[0]; r.append(np.corrcoef(f(a[c][ok]),f(b[c][ok]))[0,1])
    return np.array(r)
gA,gB=sm(LA[...,2]-LA[...,1]),sm(LB[...,2]-LB[...,1]); A1,B1=sm(LA[...,1]),sm(LB[...,1]); A2,B2=sm(LA[...,2]),sm(LB[...,2]); st={}
for nome,f in (('size of jump age1-2',lambda s:cc(A1,np.roll(B1,s,1))),('size of jump age2-3',lambda s:cc(A2,np.roll(B2,s,1))),('growth, given both starting sizes',lambda s:parc(gA,np.roll(gB,s,1),[A1,np.roll(B1,s,1)]))):
    v=f(0); nul=np.array([[f(s)[BR].mean(),f(s)[OUT].mean()] for s in list(range(14,61,2))+list(range(-60,-13,2))]); st[nome]=dict(BR=round(float(v[BR].mean()),3),OUT=round(float(v[OUT].mean()),3),by_city=v.round(2).tolist(),null_sd=nul.std(0).round(3).tolist(),null_max=np.abs(nul).max(0).round(3).tolist()); print(nome,st[nome])
R['agreement']=st; json.dump(R,open(P1+'/fsle.json','w'),indent=1); A.registra('p1_fsle',tipo='H-P1',acordo={k:[v['BR'],v['OUT']] for k,v in st.items()},lam=R['single, ages 1-6 (first hours left out)']['lam'],nulo=R['single, ages 1-6 (first hours left out)']['null'])
