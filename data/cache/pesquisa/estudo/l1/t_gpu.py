import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/l1')
from comum import *
X,N,b,y=tabela('v3'); al=y-b; a,bb=B[2]
for i in range(2):
    t=time.time(); P=anda(X,al,dict(seed=1),B=[B[2]],treinador=treina_gpu); print(f'xgb gpu, block 3: {time.time()-t:.1f}s','MAE',np.nanmean(np.abs(al-P)[:,a:bb],(0,1)).round(4),flush=True)
q=np.load(f'{EST}/base/v3_visto_s1.npy')-b; print('lightgbm seed 1 MAE',np.nanmean(np.abs(al-q)[:,a:bb],(0,1)).round(4),'corr of the two corrections',np.corrcoef(P[:,a:bb].ravel(),q[:,a:bb].ravel())[0,1].round(4))
