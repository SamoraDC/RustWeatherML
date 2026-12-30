"""First look at H-A8 with a provisional prior (23 external points, 0-6 h series, before Feb 2025). Test: 14 cities at leads 1-3, Feb 2025..Jan 2026. No trees."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,piscina as Q,kalman as K,numpy as np,json,time
t=time.time(); D=Q.cidades_ms(); X,e,mu=K.regressores(D,A.LAT,A.LON); Z=A.carrega(chaves=['Z_T','Z_RH','Z_U','Z_V','Z_C','OBS_todos']); j=json.load(open(A.R+'/explora/pontos.json')); la,lo=np.array(j['lat']),np.array(j['lon']); T=Z['Z_T']; rh=Z['Z_RH'][...,2]; g=np.log(np.clip(rh,1,100)/100)+17.625*T[...,2]/(243.04+T[...,2]); q=lambda x:x[:,:,None,None].astype(np.float32)
D0=dict(T=T[:,:,None,:],obs=Z['OBS_todos'],I_dew=q(243.04*g/(17.625-g)),I_cloud=q(Z['Z_C'][...,2]),I_ws=q(np.hypot(Z['Z_U'][...,2],Z['Z_V'][...,2])),I_wd=q(np.degrees(np.arctan2(-Z['Z_U'][...,2],-Z['Z_V'][...,2]))%360)); X0,e0,m0=K.regressores(D0,la,lo); print(f'{time.time()-t:.0f}s')
h1=A.hora(2025,2,1)-A.EMBARGO; ext=np.arange(14,37); pr=K.prior(X0[ext][:,:,0],e0[ext][:,:,0],h1=h1); print('unidades',pr['unidades'],'R0',round(pr['R0'],2),{n:(round(a,2),round(b,2)) for n,a,b in zip(K.NOMES,pr['b0'],np.sqrt(np.diag(pr['S0'])))})
y=D['obs'][...,0]; s=slice(A.hora(2025,2,1),None); anc=np.load('base/ancora.npy'); v3=np.load('base/v3_visto.npy'); f=lambda P:np.nanmean(np.abs(y[:,s]-P[:,s]),1)
for l in range(3):
    r={'bruto':mu[:,:,l],'ancora EW12':anc[:,:,l],'v3 (arvores, cidade vista)':v3[:,:,l]}
    for m in(30.,90.,270.): r[f'kalman {m:.0f} d']=mu[:,:,l]+K.filtra(X[:,:,l],e[:,:,l],pr,24*(l+1),meia=m)[0]
    for k,P in r.items(): q_=f(P); print(l+1,f'{k:28}{q_.mean():.4f} Brasil {q_[:4].mean():.4f} |',q_.round(2))
