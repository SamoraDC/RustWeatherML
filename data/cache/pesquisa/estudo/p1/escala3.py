"""H-P3 upper bound: LightGBM gamma regression of |e| with hour, season, lead, city and the 13 candidates; 3 seeds; quantile factors from alternate-week cross-fitting (1 seed). One CPU slot is held per block."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/p1')
from tamanho import *
import lightgbm as lgb
J=lambda q:[NQ.index(x) for x in q]; R={}; e=o[...,None]-np.load(A.AQUI+'/base/v3_visto.npy'); X=np.load(P1+'/_x_v3_visto.npy'); B0=passeia(base_x(),None,e)[:2]; Bs=passeia(base_x(False),X[...,J(['spread','timing','jump','cape','own20'])],e)[:2]
city=np.broadcast_to(np.arange(14)[:,None,None],e.shape); le=np.broadcast_to(np.arange(3),e.shape); f3=lambda x:np.broadcast_to(x[:,:,None],e.shape); V=np.concatenate([np.stack([f3(np.sin(w*so/24)),f3(np.cos(w*so/24)),f3(so),f3(np.sin(w*es)),f3(np.cos(w*es)),le,city],-1).astype(np.float32),X],-1); par={**A.GBDT,'objective':'gamma','num_leaves':31,'min_data_in_leaf':500,'metric':'None','num_threads':6}
s=np.zeros(e.shape); Q=np.zeros((*e.shape,len(QL)),np.float32); ok=np.isfinite(e); ae=np.abs(e)+.02; hw=np.broadcast_to((hh//168)[None,:,None],e.shape); imp=0
for a,b in Bt:
    tr=ok&((hh>=H0)&(hh<a-A.EMBARGO)&(hh%3==0))[None,:,None]; te=ok&((hh>=a)&(hh<b))[None,:,None]; z=[]; lz=[]
    with A.vaga():
        fit=lambda m,sd:lgb.train({**par,'seed':sd},lgb.Dataset(V[m],ae[m]),250); ms=[fit(tr,k) for k in(1,2,3)]; st=np.mean([m.predict(V[te],num_threads=6) for m in ms],0); imp=imp+ms[0].feature_importance('gain')
        for k in(0,1): t1=tr&(hw%2==k); t2=tr&(hw%2!=k); z.append(e[t2]/fit(t1,1).predict(V[t2],num_threads=6)); lz.append(le[t2])
    z=np.concatenate(z); lz=np.concatenate(lz); qz=np.stack([np.quantile(z[lz==l],QL) for l in range(3)]); s[te]=st; Q[te]=qz[le[te]]*st[:,None]; print('block',a,flush=True)
m=np.zeros(e.shape,bool); m[:,H1:]=ok[:,H1:]; T1=(np.where(m,s,np.nan),np.where(m[...,None],Q,np.nan)); R['trees_all']=compara('TREES + 13 candidates',e,B0,T1); R['trees_vs_small']=compara('TREES all against station-free GLM',e,Bs,T1); nn=['h_sin','h_cos','hour','s_sin','s_cos','lead','city']+NQ; R['gain_share']={nn[i]:round(float(imp[i]/imp.sum()),3) for i in np.argsort(-imp)}; print(R['gain_share']); json.dump(R,open(P1+'/escala3.json','w'),indent=1)
