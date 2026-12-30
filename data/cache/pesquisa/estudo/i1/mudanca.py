"""H-C1, interval part: temperature change over 1, 3, 6, 24 h along the 72-h issue path, plus 'tomorrow against today' at the same hour.
ind = independence rule (root of the sum of squared half-widths, level by level); traj = 100 template paths; tab = own table of (r_t - r_{t-k})/sqrt(s_t^2+s_{t-k}^2) by k x lead day x solar block.
Events: at least 5 C colder / warmer. p from the pooled CDF table of z (31 levels per lead) with continuity correction of half a rounding cell."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/i1')
from caminhos import *; import json,time
N=100; Ks=(1,3,6,24); t0=time.time(); PS2=np.array([.0005,.001,.0025,.005,.01,.025,*np.round(np.arange(.05,.951,.05),2),.975,.99,.995,.9975,.999,.9995]); NTT=FIM
L={(k,m,v):np.full((14,n,3),np.nan,np.float32) for k in Ks for m in('ind','traj','tab') for v in('is80','is95','c80','c95','w80','crps')}; EV={v:np.full((14,n,3),np.nan,np.float32) for v in('frio_traj','frio_tab','frio_ind','quente_traj','quente_tab','quente_ind')}; TAB={}
def poe(arr,c,D,t,val): arr[c,24*(D+t//24)-OFF[c]+t%24,t//24]=val
def cdf(tab,u): return np.interp(u,tab,PS2,left=.0002,right=.9998)
CC=CEL_ARR/2; SH={}
for a,b in BL:
    s,sp,z,Q,tr=bloco(a); lib=biblioteca(z,tr); rng=np.random.default_rng(a+1); q=np.stack([Q[LEADP,CELP[c]] for c in range(14)])   # [city,72,23]
    zd={}
    for k in Ks:
        u=(RP[:,:,k:]-RP[:,:,:72-k])/np.sqrt(sp[:,:,k:]**2+sp[:,:,:72-k]**2); tq=np.zeros((3,8,len(PS)))
        for l in range(3):
            for bl in range(8):
                m=(LEADP[k:]==l)[None,:]&(CELP[:,k:]==bl); mm=np.broadcast_to(m[:,None,:],u.shape)&tr[:,:,None]&np.isfinite(u); tq[l,bl]=np.quantile(u[mm],PS) if mm.sum()>200 else np.nan
        zd[k]=tq
        if k==24: TAB[a]=np.stack([np.quantile(u[np.broadcast_to(((LEADP[k:]==l)[None,None,:]),u.shape)&tr[:,:,None]&np.isfinite(u)],PS2) if l else np.full(len(PS2),np.nan) for l in range(3)])
    C,DD=np.nonzero(alvos(a,b))
    for c,D in zip(C,DD):
        if not np.isfinite(FP[c,D]).all() or not np.isfinite(sp[c,D]).all(): continue
        Z=lib[0][sorteia(lib,ESP[c,D],N,rng)]; X=FP[c,D]+sp[c,D]*postos(Z,Q,c)
        for k in Ks:
            t=np.arange(k,72); y=YP[c,D,t]-YP[c,D,t-k]; d=FP[c,D,t]-FP[c,D,t-k]; s1,s2=sp[c,D,t],sp[c,D,t-k]; q1=q[c,t]*s1[:,None]; q2=q[c,t-k][:,::-1]*s2[:,None]; m1,m2=q1[:,I50:I50+1],q2[:,I50:I50+1]
            qi=d[:,None]+(m1-m2)+np.sign(PS-.5)*np.sqrt((q1-m1)**2+(q2-m2)**2); qt=np.quantile(X[:,t]-X[:,t-k],PS,axis=0).T; qb=d[:,None]+zd[k][LEADP[t],CELP[c,t]]*np.sqrt(s1**2+s2**2)[:,None]
            for m,qq in(('ind',qi),('traj',qt),('tab',qb)):
                for v,val in(('is80',is_(y,qq[:,I10],qq[:,I90],.2)),('is95',is_(y,qq[:,I025],qq[:,I975],.05)),('c80',cob(y,qq[:,I10],qq[:,I90])),('c95',cob(y,qq[:,I025],qq[:,I975])),('w80',np.where(np.isfinite(y),qq[:,I90]-qq[:,I10],np.nan)),('crps',crps(y,qq[:,IQS]))): L[k,m,v][c,24*(D+t//24)-OFF[c]+t%24,t//24]=val
            if k==24:
                dx=X[:,t]-X[:,t-k]; hh=24*(D+t//24)-OFF[c]+t%24; ll=t//24
                for nome,lim,sg in(('frio',-5+CC[c],1),('quente',5-CC[c],-1)):
                    g=lambda qq:np.array([np.interp(lim,np.maximum.accumulate(qq[i]+1e-6*np.arange(len(PS))),PS,left=.004,right=.996) for i in range(len(t))]); 
                    u=(lim-d)/np.sqrt(s1**2+s2**2); pt=np.array([np.interp(x,TAB[a][l],PS2,left=.0002,right=.9998) for x,l in zip(u,ll)]); pj=(dx<=lim).mean(0); pi=g(qi)
                    for v,p in(('tab',pt),('traj',pj),('ind',pi)): EV[f'{nome}_{v}'][c,hh,ll]=p if sg>0 else 1-p
    print('bloco',a,f'{time.time()-t0:.0f}s',flush=True)
out={}
te=slice(T0,FIM)
for k in Ks:
    for m in('ind','traj','tab'):
        x={v:[round(porcidade(L[k,m,v][:,te,l]),4) if np.isfinite(L[k,m,v][:,te,l]).any() else None for l in range(3)] for v in('is80','is95','c80','c95','w80','crps')}; out[f'{k}h_{m}']=x; print(f'k={k:2} {m:5}',x)
    for v in('is80','crps'):
        for m in('traj','tab'):
            g=A.ganho(L[k,'ind',v][:,te],L[k,m,v][:,te]); gb=A.ganho(L[k,'ind',v][:,te],L[k,m,v][:,te],cid=range(4)); out[f'{k}h_{m}_contra_ind_{v}']=[g['ganho'],g['ic95'],gb['ganho'],gb['ic95'],g['cidades_melhoram'],g['blocos_melhoram']]; print(f'   {v} {m} contra independencia',out[f'{k}h_{m}_contra_ind_{v}'])
        g=A.ganho(L[k,'tab',v][:,te],L[k,'traj',v][:,te]); out[f'{k}h_traj_contra_tab_{v}']=[g['ganho'],g['ic95']]; print(f'   {v} traj contra tab',g['ganho'],g['ic95'])
    print('   largura independencia / tabela',[round(porcidade(L[k,'ind','w80'][:,te,l])/porcidade(L[k,'tab','w80'][:,te,l]),3) if np.isfinite(L[k,'tab','w80'][:,te,l]).any() else None for l in range(3)])
np.save(f'{DIR}/ev_dia2.npy',np.stack([EV[v] for v in sorted(EV)])); json.dump(out,open(f'{DIR}/mudanca.json','w'),default=float)
