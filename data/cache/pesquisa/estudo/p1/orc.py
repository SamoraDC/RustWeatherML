"""Error budget of the corrected forecast (v3, mean of 3 seeds) at days 1-3 and of the same method fed with 0-6 h forecasts (day 0). Definitions fixed before running.
1 noise = C(0) minus the value of the residual autocovariance extrapolated to lag 0+ from lags 1..3 h (log-linear) [upper bound: fast real weather is counted as noise]; rounding alone = 1/12 C2 for whole-degree METAR [lower bound].
2 local part = variance of the anchored error at the city minus its covariance with the error at a neighbour (same model forecasts, neighbour's own shrunk bias), by distance (Brazil only, 37 points + INMET).
3 initial/shared error = day-0 residual variance minus the local part; growth = MSE_l - MSE_0.
4 models: covariance of the errors of the 7 anchored models: mean of 7 against the limit of infinitely many equally good models (mean off-diagonal covariance).
5 slow bias still in the residual: gain of an oracle that subtracts the same-hour mean of the other days within +-15 d, against the same oracle on residuals whose days were shuffled within the month (what noise alone gives).
6 older run: closed-form weight w*=1/2-(MSE_old-MSE_new)/(2 mean (P_new-P_old)^2), fitted on the first half and tested on the second."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/p1')
from comum import *
import agn
D=A.carrega(chaves=['T','obs','Z_T','OBS_todos','OBS_vizinhos']); T,o,Z=D['T'],D['obs'][...,0],D['Z_T']; P=np.load(A.AQUI+'/base/v3_visto.npy'); p0=A.R+'/explora_v3_lead0.npy'; P0=np.load(p0); print('day-0 file',P0.shape); P0=P0.reshape(14,-1,P0.shape[-1])[...,0]; mu0=np.nanmean(Z[:14],-1); E=np.stack([o-mu0-P0]+[o-P[...,l] for l in range(3)],2); H=A.hora(2025,2,1); E=E[:,H:]; ok=np.isfinite(E).all(2); E=np.where(ok[...,None],E,np.nan); nh=E.shape[1]; R={}; nwk=nh//168; w=pesos(nwk,1000,9)
def med(x,cs):  # weekly bootstrap of the city-mean of mean(x) ; x [c,h,...]
    f=lambda v:np.moveaxis(v[cs][:,:nwk*168].reshape(len(cs),nwk,168,*v.shape[2:]).sum(2),1,0).reshape(nwk,-1); k=np.isfinite(x); N=w@f(k.astype(float)); S=w@f(np.where(k,x,0).astype(float)); return (S/np.maximum(N,1)).reshape(len(w),len(cs),*x.shape[2:]).mean(1)
G=(('BR',BR),('OUT',OUT))
for gn,cs in G:
    mse=med(E**2,cs); mae=med(np.abs(E),cs); r=dict(MSE=[pt(mse[:,l]) for l in range(4)],MAE=[pt(mae[:,l]) for l in range(4)],MAE_over_RMSE=[round(float(np.mean([np.nanmean(np.abs(E[c,:,l]))/np.sqrt(np.nanmean(E[c,:,l]**2)) for c in cs])),3) for l in range(4)],growth=[pt(mse[:,l]-mse[:,0]) for l in(1,2,3)],step12=pt(mse[:,2]-mse[:,1]),step23=pt(mse[:,3]-mse[:,2])); 
    ac=np.stack([med(np.stack([E[:,k:,l]*E[:,:nh-k,l] if k else E[:,:,l]**2 for l in range(4)],2) if k==0 else np.concatenate([np.stack([E[:,k:,l]*E[:,:nh-k,l] for l in range(4)],2),np.full((14,k,4),np.nan)],1),cs) for k in(0,1,2,3)],1)
    lc=np.log(ac[:,1:]); sl=(lc[:,2]-lc[:,0])/2; c0=np.exp(lc.mean(1)-2*sl); r['noise_nugget']=[pt(ac[:,0,l]-c0[:,l]) for l in range(4)]; r['rho123']=[(ac[0,k]/ac[0,0]).round(3).tolist() for k in(1,2,3)]; R[gn]=r; print(gn,json.dumps(r))
print('by city MSE day0..3'); [print('  ',A.CID[c].ljust(20),np.nanmean(E[c]**2,0).round(3),'MAE',np.nanmean(np.abs(E[c]),0).round(3)) for c in range(14)]; R['by_city']={A.CID[c]:dict(MSE=np.nanmean(E[c]**2,0).round(3).tolist(),MAE=np.nanmean(np.abs(E[c]),0).round(3).tolist()) for c in range(14)}
# 2 neighbours
v=json.load(open(A.R+'/explora/vizinhos.json')); p=json.load(open(A.R+'/explora/pontos.json')); nomes=p['pontos']+[x['cod'] for x in v]; la=np.array(p['lat']+[x['lat'] for x in v]); lo=np.array(p['lon']+[x['lon'] for x in v]); el=np.array(p['elev']+[x['alt'] for x in v]); TT=np.concatenate([D['OBS_todos'][...,0],D['OBS_vizinhos'][...,0]]); rd=np.radians
dist=lambda i,j:6371*2*np.arcsin(np.sqrt(np.sin(rd(la[j]-la[i])/2)**2+np.cos(rd(la[i]))*np.cos(rd(la[j]))*np.sin(rd(lo[j]-lo[i])/2)**2)); MU=[mu0]+[np.nanmean(T[:,:,l],-1) for l in range(3)]
def anc(c,ob): return np.stack([ob-(MU[l][c]+agn.memoria(ob-MU[0 if l==0 else 1][c],24*max(l,1),12.)[0]) for l in range(4)],1)[1000:]
rows=[]
for c in BR:
    ec=anc(c,o[c])
    for j in range(len(nomes)):
        dd=dist(c,j)
        if j==c or not .5<dd<150 or np.isfinite(TT[j]).mean()<.5 or abs(el[j]-el[c])>200: continue
        ej=anc(c,TT[j]); k=np.isfinite(ec).all(1)&np.isfinite(ej).all(1); k&=(np.abs(ej)<15).all(1)
        if k.sum()<4000: continue
        a,b=ec[k],ej[k]; rows.append([c,nomes[j],round(float(dd),1),float(el[j]-el[c]),*[float(np.mean(a[:,l]*b[:,l])-a[:,l].mean()*b[:,l].mean()) for l in range(4)],*[float(a[:,l].var()) for l in range(4)],*[float(b[:,l].var()) for l in range(4)]])
print('pairs within 45 km: city, neighbour, km, dz | shared variance (covariance) day0..3 | variance at city | correlation')
for q in sorted(rows,key=lambda q:q[2]): 
    if q[2]<45: print('  ',A.CID[q[0]][:12].ljust(13),q[1].ljust(8),f'{q[2]:5.1f} {q[3]:+5.0f}',np.round(q[4:8],2),np.round(q[8:12],2),(np.array(q[4:8])/np.sqrt(np.array(q[8:12])*np.array(q[12:16]))).round(2))
X=np.array([[q[2],*[q[4+l]/q[8+l] for l in range(4)],*[q[4+l]/np.sqrt(q[8+l]*q[12+l]) for l in range(4)]] for q in rows]); R['shared_by_distance']={}
for a,b in((0,15),(15,30),(30,60),(60,100),(100,150)):
    s=(X[:,0]>=a)&(X[:,0]<b); R['shared_by_distance'][f'{a}-{b}']=dict(n=int(s.sum()),share_of_city_variance=X[s,1:5].mean(0).round(3).tolist() if s.any() else None,corr=X[s,5:].mean(0).round(3).tolist() if s.any() else None); print(f'  {a}-{b} km n={s.sum()}',R['shared_by_distance'][f'{a}-{b}'])
# 4 many models
for gn,cs in G:
    L=[]
    for l in range(4):
        F=Z[:14] if l==0 else T[:,:,l-1]; ref=Z[:14] if l==0 else T[:,:,0]; q=[]
        for c in cs:
            em=np.stack([o[c]-F[c,:,m]-agn.memoria(o[c]-ref[c,:,m],24*max(l,1),12.)[0] for m in range(7)],1)[H:]; k=np.isfinite(em).all(1); S=np.cov(em[k].T); of=(S.sum()-np.trace(S))/42; q.append([S.sum()/49,of,np.trace(S)/7,1/np.linalg.inv(S).sum()])
        L.append(np.mean(q,0))
    L=np.array(L); R[gn]['models']=dict(mse_mean7=L[:,0].round(3).tolist(),infinite=L[:,1].round(3).tolist(),single=L[:,2].round(3).tolist(),best_linear=L[:,3].round(3).tolist()); print(gn,'anchored errors: single model, mean of 7, best weights, infinitely many',[L[:,i].round(3).tolist() for i in(2,0,3,1)])
# 5 oracle slow bias
def orac(x):
    y=x.reshape(14,-1,24,x.shape[-1]); ok=np.isfinite(y); s=np.cumsum(np.concatenate([np.zeros_like(y[:,:1]),np.where(ok,y,0)],1),1,dtype=np.float64); n=np.cumsum(np.concatenate([np.zeros_like(y[:,:1]),ok],1),1); nd=y.shape[1]; i=np.arange(nd); a=np.clip(i-15,0,nd); b=np.clip(i+16,0,nd); m=(s[:,b]-s[:,a]-np.where(ok,y,0)); q=(n[:,b]-n[:,a]-ok); q3=sum(np.roll(q,k,2) for k in(-1,0,1)); m3=sum(np.roll(m,k,2) for k in(-1,0,1)); kap=30.; return (y-m3/(q3+kap)).reshape(x.shape)
Eo=orac(E); nd=nh//24; me=MES[H//24:H//24+nd]; Es=E.copy().reshape(14,nd,24,4); rg=np.random.default_rng(0)
for c in range(14):
    for m in range(1,13): i=np.flatnonzero(me==m); Es[c,i]=Es[c,rg.permutation(i)]
for gn,cs in G: g=[A.ganho(np.abs(E)[:,:,[l]],np.abs(Eo)[:,:,[l]],cs) for l in range(4)]; R[gn]['oracle_slow_bias_mae']=[[x['ganho'],x['ic95']] for x in g]; print(gn,'oracle slow bias, MAE gain % day0..3',R[gn]['oracle_slow_bias_mae'])
# 6 older run
def velho(P,nome):
    h=A.hora(2025,5,1); rr={}
    for l in(0,1):
        a,b=P[...,l],P[...,l+1]; W=np.zeros(14); tr=slice(0,h-168); f=lambda x,s:np.nanmean(x[:,s],1); ok=np.isfinite(a+b+o); m=lambda x:np.where(ok,x,np.nan); Dd=f(m((a-b)**2),tr); w_=.5-(f(m((o-b)**2),tr)-f(m((o-a)**2),tr))/(2*Dd); wg=np.clip(np.mean(w_),0,.5); q=a*(1-wg)+b*wg; te=slice(h,None); g=A.ganho(np.abs(m(o-a))[:,te],np.abs(m(o-q))[:,te]); gb=A.ganho(np.abs(m(o-a))[:,te],np.abs(m(o-q))[:,te],BR); rr[f'day{l+1}']=dict(w=round(float(np.mean(w_)),3),w_BR=round(float(w_[:4].mean()),3),gain=g['ganho'],ic=g['ic95'],gain_BR=gb['ganho'],ic_BR=gb['ic95'])
    print('older run',nome,rr); A.registra('p1_corrida_anterior_'+nome,tipo='extra H-P1',**rr); return rr
R['older_run']={'v3':velho(P,'v3'),'mean7_anchored':velho(np.load(A.AQUI+'/base/ancora.npy'),'ancora')}
json.dump(R,open(P1+'/orc.json','w'),indent=1)
