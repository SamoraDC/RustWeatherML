import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,motor2 as M2,numpy as np,lightgbm as lgb,time
R,N=M2.linhas('ws'); a=A.hora(2025,2,1); i=np.flatnonzero(R['h']<a-A.EMBARGO); j=np.flatnonzero(R['h']>=a)[::5]; X,y=np.asarray(R['X'][i]),R['y'][i]; Xt,yt=np.asarray(R['X'][j]),R['y'][j]; print(X.shape,'filtro',np.abs(yt).mean().round(4),flush=True)
for nome,par in(('gpu63',dict(device_type='gpu',max_bin=63,gpu_use_dp=False,num_threads=4)),('gpu255',dict(device_type='gpu',max_bin=255,gpu_use_dp=False,num_threads=4))):
    p={**A.GBDT,**par}; p.pop('force_row_wise',None); p.pop('deterministic',None); t=time.time()
    with A.vaga('gpu'): t0=time.time(); f=lgb.train(p,lgb.Dataset(X,y),500)
    print(nome,f'espera {t0-t:.0f}s treino {time.time()-t0:.0f}s','MAE',np.abs(yt-f.predict(Xt,num_threads=6)).mean().round(4),flush=True)
