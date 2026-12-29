"""Coefficients of the scale recipe fitted on the whole explore tier (issue errors of v3_visto, 2024-08-08..2026-01-31), station-free and station versions, and the quantile factors of e/s. Also: gain table against the interval of today (city x lead x 6-h block quantiles)."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/p1')
from tamanho import *
R={}; J=lambda q:[NQ.index(x) for x in q]; e=o[...,None]-np.load(A.AQUI+'/base/v3_visto.npy'); X=np.load(P1+'/_x_v3_visto.npy'); jx=NQ.index('jump'); jm=float(np.nanmean(X[:,H0:H1,:2,jx])); X[:,:,2,jx]=np.where(np.isfinite(X[:,:,2,jx]),jm,np.nan); X4=X.copy()
F3=limpa(np.load(A.R+'/explora/T.npy')[:3,:,2]-np.load(A.R+'/explora/TL.npy')[:3,:,0]); j3=np.log(np.maximum(np.sqrt(np.nanmean(F3**2,-1)),.05)); X4[:3,:,2,jx]=np.where(np.isfinite(j3)&np.isfinite(X[:3,:,2,jx]),j3,X[:3,:,2,jx]); ae=np.abs(e); lt=np.broadcast_to(np.arange(3),e.shape)
NB=['sin1','cos1','sin2','cos2','season_sin','season_cos','sin1*ssin','sin1*scos','cos1*ssin','cos1*scos']; NL=['lead2','lead3','lead2*sin1','lead2*cos1','lead3*sin1','lead3*cos1']
for nome,est,vs in(('station_free',False,['spread','timing','jump','cape','own20']),('station',True,['spread','timing','jump','cape','own3'])):
    Xb=base_x(est); Xc=X[...,J(vs)]; ok=np.isfinite(e)&np.isfinite(Xc).all(-1)&((hh>=H0)&(hh%2==0))[None,:,None]; mu,sd=Xc[ok].mean(0),Xc[ok].std(0); F=np.concatenate([Xb[ok],(Xc[ok]-mu)/sd],1); b=glm(F,ae[ok]); s=np.exp(b[0]+F@b[1:]); z=e[ok]/s; qz=[np.quantile(z[lt[ok]==l],QL).round(3).tolist() for l in range(3)]
    blk=[]; hw=np.broadcast_to((hh//168)[None,:,None],e.shape)[ok]; rg=np.random.default_rng(0); uw=np.unique(hw)
    for _ in range(40): c=np.bincount(rg.choice(uw,len(uw)),minlength=uw.max()+1)[hw]; r=np.repeat(np.arange(len(hw)),c)[::4]; blk.append(glm(F[r],ae[ok][r],7.5)[-len(vs):])
    R[nome]=dict(vars=vs,mean=mu.round(3).tolist(),sd=sd.round(3).tolist(),beta=b[-len(vs):].round(4).tolist(),beta_se=np.std(blk,0).round(4).tolist(),intercept=round(float(b[0]),4),hour_season=dict(zip(NB,b[1:11].round(4).tolist())),lead=dict(zip(NL,(b[-len(vs)-6:-len(vs)]).round(4).tolist())),levels=QL.round(2).tolist(),quantile_factors_by_lead=qz,sd_log_scale=round(float(np.std(np.log(s))),3),sd_log_scale_day_to_day=round(float(np.std(F[:,-len(vs):]@b[-len(vs):])),3)); print(nome,json.dumps(R[nome]))
# against today's kind of interval: empirical quantiles per city, lead and 6-h block of the training side
Q=np.full((*e.shape,len(QL)),np.nan,np.float32); s0=np.full(e.shape,np.nan,np.float32); bl=(hh%24)//6
for a,b_ in Bt:
    for c in range(14):
        for k in range(4):
            tr=(hh>=H0)&(hh<a-A.EMBARGO)&(bl==k); te=(hh>=a)&(hh<b_)&(bl==k)
            for l in range(3): x=e[c,tr,l]; x=x[np.isfinite(x)]; Q[c,te,l]=np.quantile(x,QL); s0[c,te,l]=np.abs(x).mean()
Q=np.where(np.isfinite(e)[...,None],Q,np.nan); s0=np.where(np.isfinite(e),s0,np.nan); T0=(s0,Q); Xb=base_x()
R['vs_today_blocks']={}
for nome,xb,vs in(('station GLM, no candidates',Xb,None),('station + 5',Xb,['spread','timing','jump','cape','own3']),('station-free + 5',base_x(False),['spread','timing','jump','cape','own20'])): R['vs_today_blocks'][nome]=compara('TODAY -> '+nome,e,T0,passeia(xb,None if vs is None else X[...,J(vs)],e)[:2],extra=dict(vars=vs))
v5=['spread','timing','jump','cape','own20']; e3=e.copy(); e3[3:]=np.nan; e3[:,:,:2]=np.nan; Xf=base_x(False); r0=passeia(Xf,X[...,J(v5)],e)[:2]; r4=passeia(Xf,X4[...,J(v5)],e)[:2]; g=[A.ganho(a[:3,H1:,2:3],b[:3,H1:,2:3]) for a,b in zip(notas(e,*r0)[:2],notas(e,*r4)[:2])]; c4=[rc(e3[:3],q[0][:3],[0,1,2]) if False else None for q in(r0,r4)]; R['day3_own_jump']=dict(crps=[g[0]['ganho'],g[0]['ic95']],interval=[g[1]['ganho'],g[1]['ic95']],by_city=g[1]['por_cidade']); print('day 3 with the 4-day-old run (SP,RJ,SJC):',R['day3_own_jump']); A.registra('p1_escala_salto_dia3',tipo='H-P3',**R['day3_own_jump'])
json.dump(R,open(P1+'/final.json','w'),indent=1)
