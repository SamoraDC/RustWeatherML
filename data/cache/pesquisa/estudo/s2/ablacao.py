"""Diagnostic ablations of v3 in explore: identity, physics, leave-one-city-out. Not candidates; they decide which data to buy with the API quota."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,numpy as np,warnings; warnings.simplefilter('ignore')
D=A.carrega(chaves=['T','obs','I_dew','I_cloud','I_ws','I_wd','I_gust','I_pres','I_rad','G_cape','G_cloud']); X,N,mu=A.tabela_v3(D); y=D['obs'][...,0]; al=y[...,None]-mu; B=A.blocos(meses=4)
ID=['lat','lon','elevation','city']; FI=['dew_gap','cloud','wind','wind_u','wind_v','gust','pressure','radiation','dp24','radiation_6h','cape','gfs_cloud']; i=lambda fora:[k for k,n in enumerate(N) if n not in fora]
qual=sys.argv[1]; V={'base':[], 'sem_id':ID,'sem_fisica':FI,'sem_ambos':ID+FI,'sem_vies':[n for n in N if n.startswith('bias')]}
if qual in V: P=A.caminhada(X[...,i(V[qual])],al,B,passo=3); np.save(f's2/{qual}.npy',P)
else:  # leave-one-city-out sem identidade: 4 grupos distantes entre si
    P=np.full(al.shape,np.nan,np.float32); G=[[0,4,9],[1,5,8],[2,3,6,13],[7,10],[11,12]]  # nenhum grupo deixa vizinho proximo no treino, salvo SP/SJC/Campinas (tratados abaixo)
    for g in G:
        fora=set(g)|({0,2,3} if set(g)&{0,2,3} else set())|({10,11,12} if set(g)&{10,12} else set())|({6,7} if False else set()); q=A.caminhada(X[...,i(ID)],al,B,passo=3,cidades=[c for c in range(14) if c not in fora]); P[g]=q[g]
    np.save('s2/fora.npy',P)
print(qual,'ok')
