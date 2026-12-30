"""Probability of 'at least 5 C colder (warmer) at the same hour tomorrow than today'. Issue time = the hour of today's observation; forecast lead 1.
tab = CDF of z=r/s (one pooled vector, 31 levels) at (threshold - forecast)/s, threshold moved by half a rounding cell; tab_sem = without that correction; fixo = city table of r, no scale (today's kind of band); clima = frequency at the station in the same season (+-45 days) and 3-h solar block, before the test block, shrunk to its yearly frequency; voto = share of the 7 raw models whose own change passes; media/v3 = yes/no from the raw mean / from the corrected forecast.
Days 2 and 3 against the day before: mudanca.py (tab, traj, ind)."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/i1')
from caminhos import *; import json
PS2=np.array([.0005,.001,.0025,.005,.01,.025,*np.round(np.arange(.05,.951,.05),2),.975,.99,.995,.9975,.999,.9995]); T=np.load(f'{A.R}/explora/T.npy')[:,:,0]; mu=np.nanmean(T,-1); y0=A.atras(OB,24); d_obs=OB-y0; cc=(CEL_ARR/2)[:,None]; te=slice(T0,FIM); doy=es%1; tol=.05
EVT={'frio':np.where(np.isfinite(d_obs),(d_obs<=-5+tol).astype(np.float32),np.nan),'quente':np.where(np.isfinite(d_obs),(d_obs>=5-tol).astype(np.float32),np.nan)}; P={k:{v:np.full((14,n),np.nan,np.float32) for v in('tab','tab_sem','fixo','clima','voto','media','v3')} for k in EVT}
dm=T-A.atras(T,24); dmu=mu-A.atras(mu,24); f=F[...,0]
for a,b in BL:
    s=np.load(f'{DIR}/sfull_{a}.npy')[...,0]; tr=a-A.EMBARGO; Q1=np.quantile(((OB[...,None]-F)/np.load(f'{DIR}/sfull_{a}.npy'))[:,H0:tr][np.isfinite(r[:,H0:tr])],PS2); cdf=lambda u,q=Q1:np.interp(u,q,PS2,left=.0002,right=.9998); x=slice(a,b)
    for nome,sg in(('frio',-1),('quente',1)):
        for v,c0 in(('tab',cc),('tab_sem',0*cc)): lim=y0+sg*5-sg*c0; p=cdf(((lim-f)/s)[:,x]); P[nome][v][:,x]=p if sg<0 else 1-p
        for c in range(14):
            q=np.quantile(r[c,H0:tr,0][np.isfinite(r[c,H0:tr,0])],PS2); p=np.interp((y0+sg*5-sg*cc-f)[c,x],q,PS2,left=.0002,right=.9998); P[nome]['fixo'][c,x]=p if sg<0 else 1-p
            e=EVT[nome][c,24:tr]; ok=np.isfinite(e); ano=np.nanmean(e); dd=doy[c,24:tr]; bb=cel[c,24:tr]; cache={}
            for h in range(a,b):
                k=(h//24,cel[c,h])
                if k not in cache: m=ok&(bb==cel[c,h])&(np.abs((dd-doy[c,h]+.5)%1-.5)*365.25<=45); cache[k]=(e[m].sum()+60*ano)/(m.sum()+60)
                P[nome]['clima'][c,h]=cache[k]
        g=lambda d:np.where(np.isfinite(d),(sg*d>=5-cc).astype(np.float32),np.nan); P[nome]['media'][:,x]=g(dmu)[:,x]; P[nome]['v3'][:,x]=g(f-y0)[:,x]; z=np.stack([np.where(np.isfinite(dm[...,m]),(sg*dm[...,m]>=5-cc).astype(np.float32),np.nan) for m in range(7)]); P[nome]['voto'][:,x]=np.nanmean(z,0)[:,x]
def hab(la,lb,cid):
    """pooled relative reduction of the Brier score (sum over cities) with weekly bootstrap"""
    ok=np.isfinite(la)&np.isfinite(lb); w=168; nw=la.shape[1]//w; q=lambda x:np.where(ok,x,0)[cid][:,:nw*w].reshape(len(cid),nw,-1).sum((0,2)); u,v=q(la),q(lb); rng=np.random.default_rng(1); i=rng.integers(0,nw,(2000,nw)); s=100*(1-v[i].sum(1)/u[i].sum(1)); return round(float(100*(1-v.sum()/u.sum())),2),[round(float(z),2) for z in np.percentile(s,[2.5,97.5])]
out={}
for nome in EVT:
    e=EVT[nome][:,te]; pp={k:v[:,te] for k,v in P[nome].items()}; ok=np.isfinite(e)&np.logical_and.reduce([np.isfinite(v) for v in pp.values()]); e=np.where(ok,e,np.nan); B={k:np.where(ok,(v-e)**2,np.nan) for k,v in pp.items()}
    for g,cid in(('todas',list(range(14))),('brasil',[0,1,2,3]))+tuple((A.CID[c],[c]) for c in range(4)):
        d=dict(frequencia=round(100*float(np.nanmean(e[cid])),2),n=int(ok[cid].sum()),brier100={k:round(100*float(np.nanmean(v[cid])),3) for k,v in B.items()},p_media={k:round(100*float(np.nanmean(np.where(ok,v,np.nan)[cid])),2) for k,v in pp.items()},habilidade_clima={k:hab(B['clima'],B[k],cid) for k in B if k!='clima'}); d['tab_contra_fixo']=hab(B['fixo'],B['tab'],cid); d['tab_contra_voto']=hab(B['voto'],B['tab'],cid); d['correcao_meia_celula']=hab(B['tab_sem'],B['tab'],cid); out[f'{nome}_{g}']=d
        if g in('todas','brasil'):
            bins=[0,.02,.05,.1,.2,.35,.5,.7,.9,1.001]; p=pp['tab'][cid]; q=e[cid]; o=np.isfinite(q); d['confiabilidade(p,freq,n)']=[(round(float(p[o&(p>=i)&(p<j)].mean()),3),round(float(q[o&(p>=i)&(p<j)].mean()),3),int((o&(p>=i)&(p<j)).sum())) for i,j in zip(bins,bins[1:]) if (o&(p>=i)&(p<j)).sum()>30]
        print(nome,g,json.dumps(d))
# days 2 and 3 against the previous day of the same issue
EV=np.load(f'{DIR}/ev_dia2.npy'); EN=['frio_ind','frio_tab','frio_traj','quente_ind','quente_tab','quente_traj']
for nome in EVT:
    for l in(1,2):
        e=EVT[nome][:,te]; c0=P[nome]['clima'][:,te]; pp={v:EV[EN.index(f'{nome}_{v}')][:,te,l] for v in('ind','tab','traj')}; Tl=np.load(f'{A.R}/explora/T.npy',mmap_mode='r'); dml=np.asarray(Tl[:,:,l]-A.atras(np.asarray(Tl[:,:,l-1]),24)); sg=-1 if nome=='frio' else 1; pp['voto']=np.nanmean(np.stack([np.where(np.isfinite(dml[...,m]),(sg*dml[...,m]>=5-cc).astype(np.float32),np.nan) for m in range(7)]),0)[:,te]; ok=np.isfinite(e)&np.isfinite(c0)&np.logical_and.reduce([np.isfinite(v) for v in pp.values()]); B={k:np.where(ok,(v-e)**2,np.nan) for k,v in {**pp,'clima':c0}.items()}
        for g,cid in(('todas',list(range(14))),('brasil',[0,1,2,3])): out[f'{nome}_dia{l+1}_{g}']=dict(frequencia=round(100*float(np.nanmean(np.where(ok,e,np.nan)[cid])),2),brier100={k:round(100*float(np.nanmean(v[cid])),3) for k,v in B.items()},habilidade_clima={k:hab(B['clima'],B[k],cid) for k in pp},p_media={k:round(100*float(np.nanmean(np.where(ok,v,np.nan)[cid])),2) for k,v in pp.items()}); print(nome,'dia',l+1,g,json.dumps(out[f'{nome}_dia{l+1}_{g}']))
json.dump(out,open(f'{DIR}/eventos.json','w'),default=float)
