"""H-P2, the practical question: does the nonlinear dynamics of the station's own series help a forecaster? Out of sample: everything fitted on the first year, tested from 2025-02-08 on.
Forecasts of the anomaly 24, 48, 72 h ahead: linear (direct regression on the last 48 hourly values, ridge), nearest neighbours (mean future of the 20 nearest states, embedding 6, delay of lyap.json), both. Then the weight that each one gets in a blend with v3 (fitted Feb-Jul 2025, tested Aug 2025-Jan 2026)."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/p1')
from lyap import *
from scipy.spatial.distance import cdist
L=json.load(open(P1+'/lyap.json')); o=np.load(A.R+'/explora/obs.npy',mmap_mode='r')[...,0]; V=np.load(A.AQUI+'/base/v3_visto.npy'); N=o.shape[1]; n1=8784; cs=[c for c in range(14) if c!=2]; R={}; K_=np.full((14,N,3),np.nan); LI=K_.copy()
for c in cs:
    y=np.array(o[c],np.float64); Xh=base_h(N); ok=np.isfinite(y); f=ok&(np.arange(N)<n1); b=np.linalg.lstsq(Xh[f],y[f],rcond=None)[0]; cl=Xh@b; i=np.arange(N); x=np.interp(i,i[ok],(y-cl)[ok]); xs=(x-x.mean())/x.std(); tau=next(k for k in range(1,200) if np.corrcoef(xs[:-k],xs[k:])[0,1]<=1-1/np.e); m=6; t0=max((m-1)*tau,48)
    V1=np.stack([x[np.arange(t0,N)-k*tau] for k in range(m)],1); G1=np.stack([np.ones(N-t0)]+[x[np.arange(t0,N)-k] for k in range(48)],1); org=np.arange(t0,N)
    for l,h in enumerate((24,48,72)):
        lib=org+h<n1-168; te=(org+h>=n1+168)&(org+h<N); z=x[np.minimum(org+h,N-1)]; q=np.zeros(te.sum()); Vt=V1[te]; Vl=V1[lib]; zl=z[lib]
        for a in range(0,len(Vt),1000): d=cdist(Vt[a:a+1000],Vl,'sqeuclidean'); q[a:a+1000]=zl[np.argpartition(d,20,1)[:,:20]].mean(1)
        K_[c,(org+h)[te],l]=q+cl[(org+h)[te]]; Gl=G1[lib]; be=np.linalg.solve(Gl.T@Gl+10*np.eye(49),Gl.T@zl); LI[c,(org+h)[te],l]=G1[te]@be+cl[(org+h)[te]]
ok=np.isfinite(K_)&np.isfinite(V)&np.isfinite(o[...,None]); e=np.where(ok,o[...,None]-V,np.nan); rm=lambda x:np.sqrt(np.nanmean(np.where(ok,x,np.nan)[cs]**2,1)).mean(0).round(3).tolist(); cl_=None
R['rmse_C']=dict(v3=rm(e),linear=rm(o[...,None]-LI),neighbours=rm(o[...,None]-K_),mean_of_both=rm(o[...,None]-(K_+LI)/2)); print('RMSE C, day 1,2,3',R['rmse_C'])
g=[A.ganho(np.where(ok,(o[...,None]-LI)**2,np.nan)[:,:,[l]],np.where(ok,(o[...,None]-K_)**2,np.nan)[:,:,[l]]) for l in range(3)]; R['neighbours_vs_linear_mse']=[[x['ganho'],x['ic95']] for x in g]; print('neighbours against linear, MSE gain %',R['neighbours_vs_linear_mse'])
a,b=A.hora(2025,8,1)-168,A.hora(2025,8,1)
for nome,Q in(('neighbours',K_),('linear',LI)):
    d=np.where(ok,Q-V,np.nan); P=V.copy(); ws=[]
    for l in range(3): num=np.nansum((e*d)[:,:a,l],1); den=np.nansum((d*d)[:,:a,l],1); w_=num.sum()/den.sum(); ws.append(round(float(w_),4)); P[...,l]=V[...,l]+w_*np.where(np.isfinite(d[...,l]),d[...,l],0)
    q=A.ganho(np.abs(e)[:,b:],np.abs(np.where(ok,o[...,None]-P,np.nan))[:,b:]); qb=A.ganho(np.abs(e)[:,b:],np.abs(np.where(ok,o[...,None]-P,np.nan))[:,b:],BR); R['blend_'+nome]=dict(weights=ws,gain=q['ganho'],ic=q['ic95'],gain_BR=qb['ganho'],ic_BR=qb['ic95']); print('blend with v3:',nome,R['blend_'+nome]); A.registra('p1_mistura_'+nome,tipo='H-P2',**R['blend_'+nome])
json.dump(R,open(P1+'/nlin.json','w'),indent=1)
