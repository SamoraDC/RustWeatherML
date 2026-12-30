"""H-A8, second part: trees on top of the filter, trained on the 14 cities only (provisional prior from 23 external points). visto = city in training, fora = city and neighbours out. Same protocol as base/ (2-month blocks for visto, 4 for fora)."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,piscina as Q,kalman as K,agn2,numpy as np,json,time,pickle
modo,s=sys.argv[1],int(sys.argv[2]); t=time.time(); D=Q.cidades_ms(); f='s4/prior23.pkl'
if not os.path.exists(f):
    Z=A.carrega(chaves=['Z_T','Z_RH','Z_U','Z_V','Z_C','OBS_todos']); j=json.load(open(A.R+'/explora/pontos.json')); i=np.arange(14,37); T=Z['Z_T'][i]; rh=Z['Z_RH'][i][...,2]; g=np.log(np.clip(rh,1,100)/100)+17.625*T[...,2]/(243.04+T[...,2]); q=lambda x:x[:,:,None,None].astype(np.float32); U,V=Z['Z_U'][i][...,2],Z['Z_V'][i][...,2]
    X0,e0,_=K.regressores(dict(T=T[:,:,None,:],obs=Z['OBS_todos'][i],I_dew=q(243.04*g/(17.625-g)),I_cloud=q(Z['Z_C'][i][...,2]),I_ws=q(np.hypot(U,V)),I_wd=q(np.degrees(np.arctan2(-U,-V))%360)),np.array(j['lat'])[i],np.array(j['lon'])[i]); pickle.dump(K.prior(X0[:,:,0],e0[:,:,0],h1=A.hora(2025,2,1)-A.EMBARGO),open(f,'wb'))
pr=pickle.load(open(f,'rb')); X,N,an,mu=agn2.atributos(D,A.LAT,A.LON,pr); y=D['obs'][...,0][...,None]; al=y-an
if modo=='causal': S={k:v[:3,:5000] for k,v in D.items()}; g=lambda d:agn2.atributos(d,A.LAT[:3],A.LON[:3],pr); A.testa_causal(g,S); A.testa_causal(lambda d:g(d)[2][...,None],S); print('causal ok',X.shape,f'{time.time()-t:.0f}s'); np.save('s4/kal_ancora.npy',an); sys.exit()
B=A.blocos((2025,2,1),(2026,2,1),4 if modo=='fora' else 2); P=(A.deixa_fora if modo=='fora' else A.caminhada)(X,al,B,par=dict(seed=s),passo=2)+an; np.save(f's4/kal_{modo}_s{s}.npy',P); print(modo,s,'MAE',np.nanmean(np.abs(y-P)[:,A.hora(2025,2,1):],(0,1)).round(4),f'{time.time()-t:.0f}s',flush=True)
