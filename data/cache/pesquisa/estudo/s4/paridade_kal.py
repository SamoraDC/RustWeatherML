"""H-A5 first look with the filter alone (provisional prior): a city that starts from zero on many different dates. MAE as a function of days since the first observation, relative to the same hours with the full history."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,piscina as Q,kalman as K,numpy as np,pickle
D=Q.cidades_ms(); X,e,mu=K.regressores(D,A.LAT,A.LON); pr=pickle.load(open('s4/prior23.pkl','rb')); a0=A.hora(2024,8,1); n=X.shape[1]; faixas=[(0,1),(1,3),(3,7),(7,14),(14,30),(30,60),(60,90),(90,150)]
for l in(0,2):
    L=24*(l+1); cheio=np.abs(e[:,:,l]-K.filtra(X[:,:,l],e[:,:,l],pr,L,270.)[0]); br=np.abs(e[:,:,l]); S={f:[] for f in faixas}; C={f:[] for f in faixas}; B={f:[] for f in faixas}
    for ini in range(a0,n-150*24,24*30):
        p=np.abs(e[:,:,l]-K.filtra(X[:,:,l],e[:,:,l],pr,L,270.,inicio=np.full(14,ini))[0])
        for d0,d1 in faixas: s=slice(ini+L+24*d0,ini+L+24*d1); S[d0,d1].append(np.nanmean(p[:,s],1)); C[d0,d1].append(np.nanmean(cheio[:,s],1)); B[d0,d1].append(np.nanmean(br[:,s],1))
    print('dia',l+1,'inicios',len(S[0,1]))
    for f in faixas: s,c,b=(np.nanmean(np.stack(z[f]),0) for z in(S,C,B)); print(f'  {f[0]:3}-{f[1]:3} dias de historia: perda contra historico cheio {100*(s/c-1).mean():+6.2f}% | Brasil {100*(s[:4]/c[:4]-1).mean():+6.2f}% | previsao crua {100*(b/c-1).mean():+6.1f}%')
