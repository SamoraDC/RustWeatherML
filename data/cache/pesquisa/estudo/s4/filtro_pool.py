"""H-A8 with the full prior (618 stations, 0-6 h series, before Feb 2025). Test: 14 cities, leads 1-3, Feb 2025..Jan 2026. The prior never sees stations within 150 km of the group of the city tested.
arms: p23 = provisional prior | p618 | p618+lead = prior mean moved to each lead with the OTHER cities' fixed-lead data before Feb 2025 | auto = same with self-normalised members (H-A9)"""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,piscina as Q,piscina2 as Q2,kalman as K,numpy as np,pickle
MV=float(sys.argv[1]) if len(sys.argv)>1 else 270.; D=Q.cidades_ms(); S=Q2.somas_pool(); J=Q.info(); a=A.hora(2025,2,1); h1=a-A.EMBARGO; y=D['obs'][...,0]; X,e,mu=K.regressores(D,A.LAT,A.LON); p23=pickle.load(open('s4/prior23.pkl','rb')); P={k:np.full((14,y.shape[1],3),np.nan,np.float32) for k in('p23','p618','p618+lead')}; f=lambda x:x.reshape(-1,*x.shape[2:]); PR={}
s14=[K.somas(X[:,:h1,l],e[:,:h1,l]) for l in range(3)]
for g,fora in Q.FORA:
    pr=Q2.prior_pool(S,J['usa']&Q.longe(fora,J),h1); resto=[c for c in range(14) if c not in fora]
    for l in range(3):
        ad=K.adapta(pr,*(f(z[resto]) for z in s14[l][:4])); PR[tuple(g),l]=(pr,ad)
        for k,q in(('p23',p23),('p618',pr),('p618+lead',ad)): P[k][g,:,l]=mu[g,:,l]+K.filtra(X[g][:,:,l],e[g][:,:,l],q,24*(l+1),MV)[0]
print('prior',pr['unidades'],'unidades; R0',round(pr['R0'],2),{n:(float(round(u,2)),float(round(v,2))) for n,u,v in zip(K.NOMES,pr['b0'],np.sqrt(np.diag(pr['S0'])))})
pe=lambda Z:np.where(np.arange(y.shape[1])[None,:,None]>=a,np.abs(y[...,None]-Z),np.nan); v3=pe(np.load('base/v3_visto.npy')); b0=pe(P['p23'])
for k,Z in P.items():
    l=pe(Z); u,h=A.ganho(v3,l),A.ganho(v3,l,cid=range(4)); w=A.ganho(b0,l); print(f"{k:10} MAE {np.nanmean(l,(0,1)).round(4)} | contra v3 (cidade vista) {u['ganho']:+.2f}% {u['ic95']} Brasil {h['ganho']:+.2f}% {h['ic95']} | contra p23 {w['ganho']:+.2f}% {w['ic95']} | {list(u['por_cidade'].values())}"); A.registra('s4_filtro_'+k,tipo='H-A8',meia=MV,contra_v3=u['ganho'],ic=u['ic95'],brasil=h['ganho'],contra_p23=w['ganho'])
    np.save(f's4/filtro_{k}.npy',Z)
PR['geral']=Q2.prior_pool(S,J['usa'],h1); pickle.dump(PR,open('s4/priors618.pkl','wb'))
