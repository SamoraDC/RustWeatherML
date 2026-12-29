import sys,time; sys.path[:0]=['/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo','/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/o1']
from comum import *
import lightgbm as lgb,importlib.util as iu; print('lightgbm',lgb.__version__,'xgboost',bool(iu.find_spec('xgboost')),'catboost',bool(iu.find_spec('catboost')),flush=True)
rng=np.random.default_rng(0); X=rng.normal(size=(170000,46)).astype(np.float32); y=X[:,0]*.5+np.sin(X[:,1])*X[:,2]+rng.normal(size=170000)
for nome,ex in(('gpu',dict(device_type='gpu',max_bin=63,gpu_use_dp=False,num_threads=2)),('cuda',dict(device_type='cuda',num_threads=2)),('cpu1',dict(num_threads=1,force_row_wise=False,force_col_wise=True)),('cpu3',dict(num_threads=3,force_row_wise=True))):
    p={k:v for k,v in {**A.GBDT,**PAR}.items() if k not in('deterministic','force_row_wise','num_threads')}; p.update(ex); t=time.time()
    try:
        with (A.vaga('gpu') if nome in('gpu','cuda') else A.vaga()):
            t1=time.time(); g=lgb.train(p,lgb.Dataset(X,y),100); print(nome,'espera',round(t1-t,1),'100 arvores',round(time.time()-t1,1),'s, erro',round(float(np.abs(y-g.predict(X)).mean()),4),flush=True)
    except Exception as e: print(nome,'nao funciona:',str(e)[:140],flush=True)
