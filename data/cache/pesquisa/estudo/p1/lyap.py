"""H-P2. Largest Lyapunov exponent from station temperature anomalies: Rosenstein (nearest neighbour) and Kantz (all neighbours within eps), against 39 IAAFT surrogates and 39 realisations of a fitted AR(p).
Fixed before running: anomalies = temperature minus harmonics (annual 0-2 x diurnal 0-3) fitted on the first year; second version 'std' also divides by a harmonic SD fitted on the first year (removes the seasonal/diurnal cycle of the variance, which stationary surrogates cannot have);
delay = first lag with autocorrelation <= 1-1/e (Rosenstein's rule); embedding m=6 (4,8,10 as sensitivity); Theiler window 240 h; scaling region 1..24 h (straight line through 1,3,6,...,24 h); Kantz eps=0.5 SD in the maximum norm, at least 10 neighbours.
Extra statistic, the one that matters for a forecaster: error of the mean of the futures of the 20 nearest neighbours at 1..48 h (nonlinear prediction error), against the same surrogates.
Two-sided rank test: with 39 surrogates outside all of them = p 0.05. Gaps <1 % filled by linear interpolation of the anomaly; Sao Jose dos Campos has 23 % missing and is left out; the INMET stations A701 and A771 (0.1 C resolution, Sao Paulo) are added if complete."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/p1')
from comum import *
import torch,time
dv='cuda' if torch.cuda.is_available() else 'cpu'; O=np.load(A.R+'/explora/OBS_todos.npy',mmap_mode='r')[...,0]; pts=json.load(open(A.R+'/explora/pontos.json'))['pontos']; TS=[1,3,6,9,12,15,18,21,24]; TC=[0]+TS+[36,48,72]; HP=[1,3,6,12,24,48]; TW=240; NS=39
def base_h(n):
    t=np.arange(n); a=2*np.pi*t/(365.25*24); h=2*np.pi*t/24; P=[np.ones(n)]+[f(k*a) for k in(1,2) for f in(np.cos,np.sin)]; Q=[np.ones(n)]+[f(k*h) for k in(1,2,3) for f in(np.cos,np.sin)]; return np.stack([p*q for p in P for q in Q],1)
def anomalia(y,std):
    X=base_h(len(y)); ok=np.isfinite(y); f=ok&(np.arange(len(y))<8784); b=np.linalg.lstsq(X[f],y[f],rcond=None)[0]; x=y-X@b
    if std: X2=X; g=np.linalg.lstsq(X2[f],np.abs(x[f]),rcond=None)[0]; x=x/np.maximum(X2@g,.3*np.nanmean(np.abs(x[f])))
    i=np.arange(len(x)); x=np.interp(i,i[ok],x[ok]); return (x-x.mean())/x.std()
def apara(x,mx=200):  # trim the ends so that the periodic extension has no jump
    best=(9e9,0,0)
    for a in range(0,mx,4):
        for b in range(0,mx,4): z=x[a:len(x)-b]; s=(z[0]-z[-1])**2+((z[1]-z[0])-(z[-1]-z[-2]))**2; best=min(best,(s,a,b))
    return x[best[1]:len(x)-best[2]]
def iaaft(x,n,it=100,seed=0):
    g=torch.Generator(device=dv).manual_seed(seed); x=torch.tensor(x,device=dv,dtype=torch.float64); amp=torch.fft.rfft(x).abs(); so=x.sort()[0]; y=torch.stack([x[torch.randperm(len(x),generator=g,device=dv)] for _ in range(n)])
    for _ in range(it): F=torch.fft.rfft(y); F=amp*F/F.abs().clamp_min(1e-12); z=torch.fft.irfft(F,n=len(x)); y=so[z.argsort(1).argsort(1)]
    return y.float()
def ar(x,n,seed=0):
    best=None
    for p in(1,2,3,4,6,12,24,25,26,48,49,72):
        X=np.stack([x[72-k:len(x)-k] for k in range(1,p+1)],1); y=x[72:]; b=np.linalg.lstsq(X,y,rcond=None)[0]; r=y-X@b; bic=len(y)*np.log(r.var())+p*np.log(len(y)); best=min(best or (9e99,),(bic,p,b.tolist(),r.tolist()),key=lambda q:q[0])
    _,p,b,r=best; b=np.array(b)[::-1]; r=np.array(r); rg=np.random.default_rng(seed); N=len(x); y=np.zeros((n,N+1000)); e=rg.choice(r-r.mean(),(n,N+1000))
    for t in range(p,N+1000): y[:,t]=y[:,t-p:t]@b+e[:,t]
    return torch.tensor(y[:,1000:],device=dv,dtype=torch.float32),p
def mede(x,tau,m):
    """statistics of one series (tensor, unit variance)"""
    n=len(x); L=(m-1)*tau; H=TC[-1]; nv=n-L; V=torch.stack([x[k*tau:k*tau+nv] for k in range(m)],1); nr=nv-H; ref=torch.arange(0,nr,2,device=dv); D0=V[:nr]; tc=torch.tensor(TC,device=dv); fut=torch.stack([x[L+t:L+t+nr] for t in TC],1); futp=torch.stack([x[L+t:L+t+nr] for t in HP],1); ro=[]; ka=[]; pe=[]
    idx=torch.arange(nr,device=dv)
    for a in range(0,len(ref),1500):
        i=ref[a:a+1500]; d=torch.cdist(D0[i],D0); th=(idx[None]-i[:,None]).abs()<=TW; d[th]=1e9; kn=d.topk(20,1,largest=False); j=kn.indices[:,0]; ro.append(torch.stack([(V[i+t]-V[j+t]).norm(dim=1).clamp_min(1e-4).log() for t in TC],1)); pe.append(((futp[kn.indices].mean(1)-futp[i])**2))
        dm=torch.cdist(D0[i],D0,p=float('inf')); dm[th]=1e9; w=(dm<.5).float(); q=w.sum(1); s=[]
        for t in range(len(TC)): f=fut[:,t]; s.append(((f[i][:,None]-f[None]).abs()*w).sum(1)/q.clamp_min(1))
        s=torch.stack(s,1).clamp_min(1e-4).log(); ka.append(torch.where(q[:,None]>=10,s,torch.nan))
    C=torch.cat(ro).mean(0).cpu().numpy(); K=torch.cat(ka); fr=float(torch.isfinite(K[:,0]).float().mean()); K=torch.nanmean(K,0).cpu().numpy(); ts=np.array(TS); s=lambda c:float(np.polyfit(ts,c[1:1+len(TS)],1)[0]*24); return dict(ros=s(C),kan=s(K),fr=fr,pe=(torch.cat(pe).mean(0).sqrt()).cpu().numpy().tolist(),cR=C.round(3).tolist(),cK=K.round(3).tolist())
if __name__=='__main__':
    cid=[c for c in list(range(14))+[19,20] if np.isfinite(O[c]).mean()>.98]; print('series:',[pts[c] for c in cid],'| missing',[round(float(1-np.isfinite(O[c]).mean()),4) for c in(2,19,20)]); arq=P1+'/lyap.json'; R=json.load(open(arq)) if os.path.exists(arq) else {}
    for std in(False,True):
        for c in (cid if not std else [0,1,3,19,5,7,9,13]):  # the variance-cycle control runs on 8 series, without AR (GPU shared)
            ch=f"{'std' if std else 'anom'}|{pts[c]}"
            if ch in R: continue
            t0=time.time(); x=apara(anomalia(np.array(O[c],np.float64),std)); x=(x-x.mean())/x.std(); ac=np.array([1.]+[np.corrcoef(x[:-k],x[k:])[0,1] for k in range(1,200)]); tau=int(np.argmax(ac<=1-1/np.e))
            with A.vaga('gpu'):
                X=torch.tensor(x,device=dv,dtype=torch.float32); Y=iaaft(x,NS,seed=c); Z,p=ar(x,NS,seed=c); Z=Z/Z.std(1,keepdim=True); r=dict(tau=tau,p=p,n=len(x),acf_1e=int(np.argmax(ac<=1/np.e)),spec_err=float((torch.fft.rfft(Y[0].double()).abs()-torch.fft.rfft(X.double()).abs()).norm()/torch.fft.rfft(X.double()).abs().norm()),skew3h=[float((((s[3:]-s[:-3])**3).mean()/((s[3:]-s[:-3])**2).mean()**1.5)) for s in(X,Y[0])])
                for m in((6,) if std else (6,4,8,10)):
                    k=NS if m==6 else 9; r[f'm{m}']=dict(data=mede(X,tau,m),sur=[mede(s,tau,m) for s in Y[:k]],ar=[mede(s,tau,m) for s in Z[:(k if not std else 1)]] if m==6 else [])
            R[ch]=r; json.dump(R,open(arq,'w')); a=r['m6']; f=lambda q,g:[g(z) for z in a[q]]; g=lambda z:z['ros']; h=lambda z:z['kan']; e24=lambda z:z['pe'][4]
            print(f"{ch:26} tau {tau:3} p {p:3} spec {r['spec_err']:.3f} | Ros/day {g(a['data']):.3f} sur [{min(f('sur',g)):.3f},{max(f('sur',g)):.3f}] ar [{min(f('ar',g)):.3f},{max(f('ar',g)):.3f}] | Kan {h(a['data']):.3f} (use {a['data']['fr']:.2f}) sur [{min(f('sur',h)):.3f},{max(f('sur',h)):.3f}] ar [{min(f('ar',h)):.3f},{max(f('ar',h)):.3f}] | knn24h {e24(a['data']):.3f} sur [{min(f('sur',e24)):.3f},{max(f('sur',e24)):.3f}] | {time.time()-t0:.0f}s",flush=True)
