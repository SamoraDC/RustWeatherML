import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/l1')
from comum import *
for v in('v3','agn'):
    t=time.time(); X,N,b,y=tabela(v); print(v,X.shape,len(N),f'{time.time()-t:.0f}s'); print(N)
    print({n:round(float(np.isnan(X[...,i]).mean()),3) for i,n in enumerate(N) if np.isnan(X[...,i]).mean()>.005})
D=A.carrega(chaves=CH); S={k:v[:3,:5000] for k,v in D.items()}
A.testa_causal(lambda d:A.tabela_v3(d,A.LAT[:3],A.LON[:3],A.ELEV[:3]),S); A.testa_causal(lambda d:agn.atributos(d,A.LAT[:3],A.LON[:3]),S); print('causal ok: v3 and agn')
X,N,b,y=tabela('v3'); al=y-b; t=time.time(); P=anda(X,al,par=dict(seed=1),B=[A.blocos()[2]]); print(f'one training+pred, block 3: {time.time()-t:.1f}s'); a,bb=A.blocos()[2]; print('MAE',np.nanmean(np.abs(al-P)[:,a:bb],(0,1)))
np.save(f'{AQ}/arr/teste_b3_s1.npy',P)
