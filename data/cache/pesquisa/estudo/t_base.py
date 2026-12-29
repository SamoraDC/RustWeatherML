import sys,os,time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import arnes as A,numpy as np
D=A.carrega(chaves=['T','obs','I_dew','I_cloud','I_ws','I_wd','I_gust','I_pres','I_rad','G_cape','G_cloud']); t=time.time(); X,N,mu=A.tabela_v3(D); print(X.shape,len(N),f'{time.time()-t:.1f}s'); assert len(N)==49
S={k:v[:3,:6000] for k,v in D.items()}; A.testa_causal(lambda d:A.tabela_v3(d,A.LAT[:3],A.LON[:3],A.ELEV[:3]),S); print('causal ok')
def ruim(d): X,_,_=A.tabela_v3(d,A.LAT[:3],A.LON[:3],A.ELEV[:3]); X=X.copy(); X[:,:-1,:,1]=X[:,1:,:,1]; return X
try: A.testa_causal(ruim,S); print('FALHOU: vazamento nao detectado')
except AssertionError as e: print('controle positivo detectado:',e)
y=D['obs'][...,0]; al=y[...,None]-mu; t=time.time(); P=A.caminhada(X,al,passo=2); print(f'caminhada {time.time()-t:.0f}s'); er=np.abs(al-P); e0=np.abs(np.where(np.isfinite(P),al,np.nan))
for l in range(3): print('lead',l+1,'media',np.nanmean(e0[:,:,l],1).mean().round(3),'v3',np.nanmean(er[:,:,l],1).mean().round(3),'Brasil',np.nanmean(e0[:4,:,l],1).mean().round(3),np.nanmean(er[:4,:,l],1).mean().round(3))
print(A.ganho(e0,er)); np.save('../dados/explora_v3.npy',P)
