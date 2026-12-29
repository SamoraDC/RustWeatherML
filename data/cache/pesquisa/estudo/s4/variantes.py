"""H-A9 (self-normalised members), H-A10 (rebuilt 3/6-hourly members), H-D1 (look-ahead audit). Filter only, provisional prior from 23 external points treated the same way, 14 cities, Feb 2025..Jan 2026."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,piscina as Q,kalman as K,numpy as np,json
D=Q.cidades_ms(); TL=A.carrega(chaves=['TL'])['TL']; Z=A.carrega(chaves=['Z_T','Z_RH','Z_U','Z_V','Z_C','OBS_todos']); j=json.load(open(A.R+'/explora/pontos.json')); i=np.arange(14,37); T=Z['Z_T'][i]; rh=Z['Z_RH'][i][...,2]; g=np.log(np.clip(rh,1,100)/100)+17.625*T[...,2]/(243.04+T[...,2]); q=lambda x:x[:,:,None,None].astype(np.float32); U,V=Z['Z_U'][i][...,2],Z['Z_V'][i][...,2]
D0=dict(T=T[:,:,None,:],obs=Z['OBS_todos'][i],I_dew=q(243.04*g/(17.625-g)),I_cloud=q(Z['Z_C'][i][...,2]),I_ws=q(np.hypot(U,V)),I_wd=q(np.degrees(np.arctan2(-U,-V))%360)); la,lo=np.array(j['lat'])[i],np.array(j['lon'])[i]; a=A.hora(2025,2,1); h1=a-A.EMBARGO; y=D['obs'][...,0]; hz=np.arange(y.shape[1])
T3=np.concatenate([D['T'],TL[:,:,:1]],2); arm={}
def roda(nome,Td,Tp,auto):
    X0,e0,_=K.regressores({**D0,'T':Tp},la,lo,auto); pr=K.prior(X0[:,:,0],e0[:,:,0],h1=h1); X,e,mu=K.regressores({**D,'T':Td},A.LAT,A.LON,auto); arm[nome]=np.stack([mu[:,:,l]+K.filtra(X[:,:,l],e[:,:,l],pr,24*(l+1),270.)[0] for l in range(3)],2),mu
roda('base',D['T'],D0['T'],False); roda('A9 auto',D['T'],D0['T'],True); r0=K.refaz_grossos(D0['T']); roda('A10 refeito',K.refaz_grossos(D['T']),r0,False); roda('A9+A10',K.refaz_grossos(D['T']),r0,True); roda('D1 pessimista',K.refaz_grossos(D['T'],T3[:,:,1:4]),r0,False)
pe=lambda P:np.where(hz[None,:,None]>=a,np.abs(y[...,None]-P),np.nan)
for n,(P,mu) in arm.items():
    ref=arm['A10 refeito' if n.startswith('D1') else 'base'][0]; g=A.ganho(pe(ref),pe(P)); b=A.ganho(pe(ref),pe(P),cid=range(4)); nat=(hz%6==0)[None,:,None]; f=lambda m:[round(100*float(1-np.nanmean(np.where(m,pe(P),np.nan)[:,:,l])/np.nanmean(np.where(m,pe(ref),np.nan)[:,:,l])),2) for l in range(3)]
    print(f"{n:15} MAE filtro {np.nanmean(pe(P),(0,1)).round(4)} media crua {np.nanmean(pe(mu),(0,1)).round(4)} | {'contra A10' if n.startswith('D1') else 'contra base'} {g['ganho']:+.2f}% {g['ic95']} Brasil {b['ganho']:+.2f}% {b['ic95']} cidades+ {g['cidades_melhoram']} | horas nativas {f(nat)} demais {f(~nat)}"); A.registra('s4_var_'+n,tipo='H-A9/A10/D1',ganho=g['ganho'],ic=g['ic95'],brasil=b['ganho'])
