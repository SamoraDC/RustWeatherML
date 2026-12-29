import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,agn,numpy as np,time
D=A.carrega(chaves=['T','obs','I_dew','I_cloud','I_ws','I_wd','I_gust','I_pres','I_rad','G_cape','G_cloud']); S={k:v[:3,:5000] for k,v in D.items()}; t=time.time()
f=lambda d:agn.atributos(d,A.LAT[:3],A.LON[:3]); X,N,an,mu=f(S); print(X.shape,len(N),N,f'{time.time()-t:.1f}s'); A.testa_causal(f,S); A.testa_causal(lambda d:np.concatenate([f(d)[2][...,None]],-1),S); print('causal ok (atributos e ancora)')
y=S['obs'][...,0][...,None]; h=slice(1500,5000)
for l in range(3): print(l+1,'bruto',np.nanmean(np.abs(y-mu)[:,h,l]).round(3),'ancora',np.nanmean(np.abs(y-an)[:,h,l]).round(3))
print({n:round(float(np.isfinite(X[...,i]).mean()),2) for i,n in enumerate(N) if np.isfinite(X[...,i]).mean()<.95})
