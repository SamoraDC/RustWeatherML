"""H-I1 arms on a known city (v3_visto). Usage: bracos.py CD | P | E
A: city x lead x 3-h solar block residual quantiles (today). B: lead x block, pooled. C: tree model of |r| (squared loss, 300 trees of 15 leaves) x pooled quantiles of r/scale by lead x block.
C1: same scale, ONE pooled quantile vector. D: C x shrunk own-station factor (last 30 days). P: C with every non-calendar input permuted across days inside city and month. E: quantile trees 10/50/90, one conformal shift for the 80 % band, other levels from pooled quantiles of the error in half-width units.
Out-of-fold scales (4 contiguous folds, 7-day gap) feed every table; test blocks of 2 months from 2025-05; seeds 1..3 averaged."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/i1')
from comum import *; import time
quem=sys.argv[1]; F=base('v3_visto'); X=np.load(f'{DIR}/X_v3.npy'); obs=np.load(f'{A.R}/explora/obs.npy')[...,0]; r=obs[...,None]-F; nc,n,nl,nk=X.shape; h=np.arange(n); cel=celulas(); fino=ralo(n)
NOM=['lead','hour_sin','hour_cos','hour_sin2','hour_cos2','solar_hour','season_sin','season_cos']; NT=FIM-T0; ok=np.isfinite(r)
if quem=='P': X[...,8:]=A.permuta_dias(X[...,8:],semente=11)
if quem=='P0':   # second control: whole days shuffled over ALL cities and dates (training and test parts apart): nothing but the calendar survives
    rng=np.random.default_rng(12); nd=n//24; W=X[:,:nd*24,:,8:].reshape(nc*nd,24,nl,nk-8).copy(); dia=np.tile(np.arange(nd),nc); 
    for lo,hi in zip([0]+[a//24 for a,_ in BL],[a//24 for a,_ in BL]+[nd]): i=np.flatnonzero((dia>=lo)&(dia<hi)); W[i]=W[rng.permutation(i)]
    X[:,:nd*24,:,8:]=W.reshape(nc,nd*24,nl,nk-8)
def novo(): return np.full((nc,NT,nl,len(PS)),np.nan,np.float32)
def escala(par,seed,tr,a,b,alvo):
    """out-of-fold prediction on the training range, final-model prediction on [a-embargo,b)"""
    P=np.full((nc,n,nl),np.nan,np.float32); Z=X.reshape(-1,nk); y=alvo.reshape(-1); H=np.broadcast_to(h[None,:,None],(nc,n,nl)).reshape(-1); v=np.isfinite(y)&np.broadcast_to(fino[None,:,None],(nc,n,nl)).reshape(-1)&(H>=H0)&(H<tr)
    for i,j,g in dobras(H0,tr):
        m=ajusta(Z,y,v&((H<i-g)|(H>=j+g)),par,seed); s=(H>=i)&(H<j); P.reshape(-1)[s]=m.predict(Z[s],num_threads=NAC['num_threads'])
    m=ajusta(Z,y,v,par,seed); s=(H>=tr)&(H<b); P.reshape(-1)[s]=m.predict(Z[s],num_threads=NAC['num_threads']); return P,m
def fator(z,tr,kappa=None):
    """own-station factor g[city,hour,lead] from |z| of the last 30 days known at issue; kappa (hours) from the training period only"""
    az=np.abs(z); m=np.array([np.nanmean(az[:,H0:tr,l]) for l in range(nl)]); L=[janela(az[...,l]/m[l],24*(l+1),720,120) for l in range(nl)]; f=np.stack([x[0] for x in L],2); q=np.stack([x[1] for x in L],2)
    if kappa is None:
        t=np.zeros(z.shape,bool); t[:,H0+720:tr]=True; t&=np.isfinite(f)&np.isfinite(az); u=f[t]-1; b=float((u*((az/m)[t]-1)).sum()/(u*u).sum()); b=min(max(b,.05),.98); kappa=720*(1-b)/b
    return np.where(np.isfinite(f),(np.nan_to_num(f)*q+kappa)/(q+kappa),1.).astype(np.float32),kappa
t0=time.time(); R={k:novo() for k in({'CD':['A','B','C','C1','D'],'P':['P'],'P0':['P0'],'E':['E','E_cqr']}[quem])}; S=np.zeros((3,nc,n,nl),np.float32); info=[]; imp=np.zeros(nk)
for a,b in BL:
    tr=a-A.EMBARGO; tm=np.zeros((nc,n,nl),bool); tm[:,H0:tr]=True; tm&=ok; s_=slice(a-T0,b-T0); te=slice(a,b); cc=np.broadcast_to(cel[...,None],(nc,n,nl))
    if quem=='CD':
        for c in range(nc): R['A'][c,s_]=np.stack([np.stack([np.quantile(r[c,:,l][tm[c,:,l]&(cel[c]==q)],PS) if (tm[c,:,l]&(cel[c]==q)).sum()>=30 else np.full(len(PS),np.nan) for q in range(8)])[cel[c,te]] for l in range(nl)],1)
        QB=tabela(r,tm,cel); R['B'][:,s_]=aplica(QB,cel[:,te])
    for sd in(1,2,3):
        if quem in('CD','P','P0'):
            with A.vaga(): s,m=escala({},sd,tr,a,b,np.abs(r))
            s=np.maximum(s,.15); z=r/s; S[sd-1][:,te]=s[:,te]
            Qz=tabela(z,tm,cel); q=aplica(Qz,cel[:,te],s[:,te])/3; k='C' if quem=='CD' else quem; R[k][:,s_]=np.nan_to_num(R[k][:,s_])+q; imp+=m.feature_importance('gain')/15
            if quem=='CD':
                Q1=np.quantile(z[tm],PS); R['C1'][:,s_]=np.nan_to_num(R['C1'][:,s_])+(s[:,te][...,None]*Q1).astype(np.float32)/3
                g,ka=fator(z,tr); zg=z/g; QD=tabela(zg,tm,cel); R['D'][:,s_]=np.nan_to_num(R['D'][:,s_])+aplica(QD,cel[:,te],s[:,te]*g[:,te])/3; info.append(dict(bloco=a,seed=sd,kappa=round(ka,1),g_min=float(np.nanmin(g[:,te])),g_max=float(np.nanmax(g[:,te])),m_abs_z=round(float(np.abs(z[tm]).mean()),3),q80=[round(float(Q1[I10]),3),round(float(Q1[I90]),3)],q95=[round(float(Q1[I025]),3),round(float(Q1[I975]),3)])); np.save(f'{DIR}/Qz_{a}_{sd}.npy',Qz)
        else:
            with A.vaga(): L=[escala(dict(objective='quantile',alpha=al),sd,tr,a,b,r)[0] for al in(.1,.5,.9)]
            q1,q5,q9=L; q1=np.minimum(q1,q5-.1); q9=np.maximum(q9,q5+.1); e=np.maximum(q1-r,r-q9)[tm]; d=float(np.quantile(e,.8)); u=np.where(r>=q5,(r-q5)/(q9-q5),(r-q5)/(q5-q1)); U=np.quantile(u[tm],PS); hw=np.where(U>=0,(q9-q5)[:,te][...,None],(q5-q1)[:,te][...,None])
            qe=q5[:,te][...,None]+U*hw; R['E'][:,s_]=np.nan_to_num(R['E'][:,s_])+qe.astype(np.float32)/3; qc=qe.copy(); qc[...,I10]=q1[:,te]-d; qc[...,I90]=q9[:,te]+d; R['E_cqr'][:,s_]=np.nan_to_num(R['E_cqr'][:,s_])+qc.astype(np.float32)/3; info.append(dict(bloco=a,seed=sd,shift=round(d,3)))
        print(quem,a,sd,f'{time.time()-t0:.0f}s',info[-1] if info else '',flush=True)
for k,v in R.items(): np.save(f'{DIR}/q_{k}.npy',v)
if quem in('CD','P','P0'): np.save(f'{DIR}/s_{"C" if quem=="CD" else quem}.npy',S.mean(0)[:,T0:FIM]); np.save(f'{DIR}/s_{"C" if quem=="CD" else quem}_seeds.npy',S[:,:,T0:FIM])
import json; json.dump(dict(info=info,imp=[round(float(x),1) for x in imp]),open(f'{DIR}/bracos_{quem}.json','w')); print('fim',quem,flush=True)
