"""Common code of angle L1 (learning set-ups). Everything trained is walk-forward: rows with hour < a-EMBARGO, 1 hour in 2 (same as base/gera.py), 500 trees, test blocks of 2 months 2025-02..2026-01."""
import sys,os,time,json,contextlib; EST='/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo'; sys.path.insert(0,EST)
import arnes as A,agn,numpy as np
AQ=f'{EST}/l1'; CH=['T','obs','I_dew','I_cloud','I_ws','I_wd','I_gust','I_pres','I_rad','G_cape','G_cloud']; B=A.blocos(); PASSO=2; os.makedirs(f'{AQ}/arr',exist_ok=True)
def tabela(v):
    """v in ('v3','agn') -> X[c,h,l,k] float32, names, reference b[c,h,l] (target = obs - b), y[c,h,1]. Cached in my directory."""
    f=f'{AQ}/arr/X_{v}.npy'
    if not os.path.exists(f):
        D=A.carrega(chaves=CH); X,N,b=(A.tabela_v3(D) if v=='v3' else agn.atributos(D,A.LAT,A.LON)[:3]); np.save(f,X.astype(np.float32)); np.save(f'{AQ}/arr/b_{v}.npy',b.astype(np.float32)); json.dump(N,open(f'{AQ}/arr/N_{v}.json','w')); np.save(f'{AQ}/arr/y.npy',D['obs'][...,0].astype(np.float32))
    return np.load(f),json.load(open(f'{AQ}/arr/N_{v}.json')),np.load(f'{AQ}/arr/b_{v}.npy'),np.load(f'{AQ}/arr/y.npy')[...,None]
def linhas(nc,n,nl,y,passo=PASSO):
    h=np.broadcast_to(np.arange(n)[None,:,None],(nc,n,nl)).reshape(-1); c=np.broadcast_to(np.arange(nc)[:,None,None],(nc,n,nl)).reshape(-1); return h,c,np.isfinite(y)&(h>=28*24)&(h%passo==0)
def anda(X,alvo,par=None,arvores=500,peso=None,alvo_treino=None,grupos=None,B=B,passo=PASSO,guarda=None,treinador=None):
    """Walk-forward like A.caminhada, plus: peso(h,a)->weights normalised to mean 1; alvo_treino(ib)->flat target for block ib (soft labels); grupos=list of city lists, one model each (None = pooled); guarda(ib,ig,model)."""
    nc,n,nl,k=X.shape; Z=X.reshape(-1,k); y=alvo.reshape(-1); h,c,base=linhas(nc,n,nl,y,passo); P=np.full(nc*n*nl,np.nan,np.float32)
    with (A.vaga('gpu') if treinador else contextlib.nullcontext()):
        for ib,(a,b) in enumerate(B):
            yy=y if alvo_treino is None else alvo_treino(ib)
            for ig,g in enumerate(grupos or [None]):
                dentro=np.ones_like(base) if g is None else np.isin(c,g); ok=base&dentro&(h<a-A.EMBARGO)&np.isfinite(yy); w=None
                if peso is not None: w=peso(h,a).astype(np.float32); w/=w[ok].mean()
                m=(treinador or A.treina)(Z,yy,ok,par,arvores,w); s=dentro&(h>=a)&(h<b); P[s]=m.predict(Z[s],num_threads=A.GBDT['num_threads'])
                if guarda: guarda(ib,ig,m)
    return P.reshape(nc,n,nl)
def janela(P):
    """keep only the test year"""
    Q=np.full_like(P,np.nan); a,b=B[0][0],B[-1][1]; Q[:,a:b]=P[:,a:b]; return Q
def compara(nome,la,lb,tipo,imprime=True,**extra):
    g=A.ganho(la,lb); br=A.ganho(la,lb,cid=range(4)); pl=[A.ganho(la[...,l],lb[...,l])['ganho'] for l in range(la.shape[2])]
    r=dict(todas=g['ganho'],ic=g['ic95'],p=g['p'],cidades=g['cidades_melhoram'],blocos=g['blocos_melhoram'],mae_a=g['perda_a'],mae_b=g['perda_b'],brasil=br['ganho'],ic_br=br['ic95'],blocos_br=br['blocos_melhoram'],mae_br_a=br['perda_a'],mae_br_b=br['perda_b'],por_lead=pl,por_cidade=g['por_cidade'],**extra)
    if imprime: print(f"{nome:34} MAE {r['mae_a']:.4f}->{r['mae_b']:.4f} | all {r['todas']:+.2f}% {r['ic']} p={r['p']} cid {r['cidades']} blk {r['blocos']} | BR {r['brasil']:+.2f}% {r['ic_br']} blk {r['blocos_br']} | lead {pl} | {list(r['por_cidade'].values())}",flush=True)
    A.registra(nome,tipo=tipo,**r); return r
class _X:
    """XGBoost booster with a LightGBM-like predict"""
    def __init__(s,m): s.m=m
    def predict(s,Z,num_threads=None):
        import xgboost as xgb
        return s.m.predict(xgb.DMatrix(Z,nthread=6))
def treina_gpu(X,y,ok,par=None,arvores=500,peso=None):
    """same recipe as A.GBDT (63 leaves, 300 rows per leaf, L2 5, 70 % rows and columns, step 0.05) in XGBoost on the GPU; used for the many models of this angle, always against its own baseline. The caller holds A.vaga('gpu')."""
    import xgboost as xgb
    p=dict(objective='reg:squarederror',tree_method='hist',device='cuda',grow_policy='lossguide',max_leaves=63,max_depth=0,min_child_weight=300,reg_lambda=5.,eta=.05,subsample=.7,colsample_bytree=.7,max_bin=255,seed=7,nthread=6,verbosity=0); q=dict(par or {})
    if 'learning_rate' in q: q['eta']=q.pop('learning_rate')
    if q.get('objective')=='regression_l1': q['objective']='reg:absoluteerror'
    if 'monotone_constraints' in q: q['monotone_constraints']=tuple(q['monotone_constraints']); q.pop('monotone_constraints_method',None)
    p.update(q); d=xgb.QuantileDMatrix(X[ok],y[ok],weight=None if peso is None else peso[ok],max_bin=255,nthread=6); return _X(xgb.train(p,d,arvores))
