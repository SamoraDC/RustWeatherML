"""Whole-day statements: P(whole day inside the hourly band), simultaneous band, trajectories; daily maximum, minimum and hour of the maximum."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/i1')
from caminhos import *; import json,time
FIXA=len(sys.argv)>1 and sys.argv[1]=='fixa'; SUF='_fixa' if FIXA else ''   # fixa: ONE stored set of 100 paths, any season, any city, used for every target of the block (what a port would ship)
N=100; res=[]; KS=[]; t0=time.time(); QN=(np.arange(N)+.5)/N
def horas_ok(y,c): return np.isfinite(y).sum()>=(NOBS['sjc'] if c==2 else NOBS['minimo'])
LAG={}
def pico(nome,f,y): m=np.isfinite(y); H=np.flatnonzero(m); return int(H[f[m].argmax() if nome=='max' else f[m].argmin()])
for a,b in BL:
    s,sp,z,Q,tr=bloco(a); lib=biblioteca(z,tr); rng=np.random.default_rng(a); FX=lib[0][np.random.default_rng(99+a).choice(len(lib[0]),N,replace=False)]
    lim={p:np.stack([Q[LEADP,CELP[c]][:,[i,j]] for c in range(14)]) for p,(i,j) in {'80':(I10,I90),'95':(I025,I975)}.items()}       # [city,72,2] pointwise limits in z units
    # daily maximum of the normalised error, training days, by lead
    M=np.full((14,ND,3),np.nan); q=lim['80']; zz=np.where(z>=0,z/q[:,None,:,1],z/q[:,None,:,0])
    for l in range(3): d=zz[:,:,24*l:24*l+24]; cont=np.isfinite(d).sum(2); M[:,:,l]=np.where(cont>=22,np.nanmax(np.where(np.isfinite(d),d,-9),2),np.nan)
    k80=[float(np.quantile(M[...,l][tr&np.isfinite(M[...,l])],.8)) for l in range(3)]; k95=[float(np.quantile(M[...,l][tr&np.isfinite(M[...,l])],.95)) for l in range(3)]; KS.append(dict(bloco=a,k80=k80,k95=k95,biblioteca=len(lib[0])))
    # today's way for the extremes: city x lead table of (observed extreme - extreme of the hourly forecast), training days
    ex={}; UZ={}
    for nome,f in(('max',np.nanmax),('min',np.nanmin)):
        for c in range(14):
            for l in range(3):
                g=slice(24*l,24*l+24); D=[d for d in np.flatnonzero(tr[c]) if horas_ok(YP[c,d,g],c)]; e=[f(YP[c,d,g])-f(np.where(np.isfinite(YP[c,d,g]),FP[c,d,g],np.nan)) for d in D]; ex[nome,c,l]=np.quantile(e,PS)
                # rival without trajectories: scale at the forecast's own peak (trough) hour, one pooled vector per extreme and lead
                hp=[pico(nome,FP[c,d,g],YP[c,d,g]) for d in D]; UZ.setdefault((nome,l),[]).extend([(ei-ex[nome,c,l][I50])/sp[c,d,g][hi] for ei,d,hi in zip(e,D,hp)])
        for l in range(3): UZ[nome,l]=np.quantile(UZ[nome,l],PS)
    zt=z[tr]; 
    for k in(1,3,6,12,24): u,v=zt[:,k:72].ravel(),zt[:,:72-k].ravel(); m=np.isfinite(u)&np.isfinite(v); LAG.setdefault(k,[]).append(round(float(np.corrcoef(u[m],v[m])[0,1]),3))
    C,DD=np.nonzero(alvos(a,b)); 
    for c,D in zip(C,DD):
        if not np.isfinite(FP[c,D]).all() or not np.isfinite(sp[c,D]).all(): continue
        Z=FX if FIXA else lib[0][sorteia(lib,ESP[c,D],N,rng)]; Zs=postos(Z,Q,c); Zi=np.take_along_axis(Zs,np.argsort(rng.random(Zs.shape),0),0); f,ss,y=FP[c,D],sp[c,D],YP[c,D]; X={'schaake':f+ss*Zs,'direto':f+ss*Z,'indep':f+ss*Zi}
        for l in range(3):
            g=slice(24*l,24*l+24); yy=y[g]; m=np.isfinite(yy)
            if not horas_ok(yy,c): continue
            e=dict(c=int(c),D=int(D),l=l,est=int(est[c,min(n-1,24*(D+l))])); zz1=(yy-f[g])[m]/ss[g][m]; L8,L9=lim['80'][c,g][m],lim['95'][c,g][m]
            for nome,L,k in(('p80',L8,1.),('p95',L9,1.),('s80',L8,k80[l]),('s95',L8,k95[l])): e[nome]=bool(((zz1>=k*L[:,0])&(zz1<=k*L[:,1])).all()); e['w_'+nome]=float((ss[g][m]*k*(L[:,1]-L[:,0])).mean())
            e['h80']=float(((zz1>=L8[:,0])&(zz1<=L8[:,1])).mean())
            for nome,fx in(('max',np.max),('min',np.min)):
                yo=float(fx(yy[m])); w=CEL_ARR[c]; fo=float(fx(f[g][m])); e[nome+'_obs']=yo; e[nome+'_ingenuo']=fo; t=fo+ex[nome,c,l]; T={'tabela':t}
                for v,x in X.items(): T[v]=np.quantile(fx(x[:,g][:,m],1),PS)
                T['escala']=t[I50]+ss[g][pico(nome,f[g],yy)]*UZ[nome,l]
                T['hibrido']=T['schaake']-T['schaake'][I50]+t[I50]
                for v,q in T.items(): e[f'{nome}_{v}_med']=float(q[I50]); e[f'{nome}_{v}_is80']=float(is_(yo,q[I10],q[I90],.2)); e[f'{nome}_{v}_is80d']=float(is_(yo,q[I10],q[I90],.2,w)); e[f'{nome}_{v}_c80']=float(q[I10]<=yo<=q[I90]); e[f'{nome}_{v}_c95']=float(q[I025]<=yo<=q[I975]); e[f'{nome}_{v}_crps']=float(crps(np.array([yo]),q[IQS][None])[0]); e[f'{nome}_{v}_w']=float(q[I90]-q[I10])
            if c!=2 or m.sum()>=17:
                H=np.flatnonzero(m); em=np.flatnonzero(yy[m]==yy[m].max()); hs=H[em]; e['tmax_obs']=float(hs.mean()); e['tmax_emp']=int(len(hs)); dist=lambda x:float(np.abs(hs-x).min())
                am=H[X['schaake'][:,g][:,m].argmax(1)]; q1,q5,q9=np.quantile(am,[.1,.5,.9]); e.update(tmax_ing=int(H[f[g][m].argmax()]),tmax_med=float(q5),tmax_lo=float(q1),tmax_hi=float(q9),tmax_d_ing=dist(H[f[g][m].argmax()]),tmax_d_med=dist(np.round(q5)),tmax_c80=float(((hs>=q1)&(hs<=q9)).any()),tmax_c80c=float(q1<=hs.mean()<=q9))
            res.append(e)
    print('bloco',a,f'{time.time()-t0:.0f}s',KS[-1],flush=True)
import polars as pl
T=pl.DataFrame(res); T.write_parquet(DIR+'/dia'+SUF+'.parquet'); json.dump(dict(k=KS,lag=LAG),open(DIR+'/dia_k'+SUF+'.json','w')); print('lag corr of z',LAG)
