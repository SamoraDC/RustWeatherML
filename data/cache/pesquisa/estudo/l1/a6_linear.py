"""Extra (not pre-registered), the simple competitor of the network: ridge first, trees on what is left. usage: a6_linear.py features seeds
ridge: standardised tree features (training rows, clip +-5, missing -> 0) + products of every deviation/recent-error feature with sin and cos of the solar hour + one-hot city for v3; penalty 1e-3 of the row count; closed form."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/l1')
from comum import *
v=sys.argv[1]
if v=='agn': sys.exit('dropped: seed 1 on v3 showed no gain, the agnostic run is not worth the slot time')
GPU=os.environ.get('MOTOR')=='gpu'; PX='x' if GPU else ''; X,N,b,y=tabela(v); al=(y-b).astype(np.float32); nc,n,nl,k=X.shape; h,c,base=linhas(nc,n,nl,al.reshape(-1)); Z=X.reshape(-1,k); ya=al.reshape(-1); del X
cont=[i for i,q in enumerate(N) if q!='city']; inter=[i for i,q in enumerate(N) if q.startswith(('d_','bias','dc_','mem_','anchor','err_day'))]; hs,hc=N.index('hour_sin'),N.index('hour_cos'); lead=N.index('lead')
def matriz(s,me,dp):
    q=np.nan_to_num(np.clip((Z[s]-me)/dp,-5,5),nan=0.); G=[q[:,cont],q[:,inter]*Z[s,hs][:,None],q[:,inter]*Z[s,hc][:,None],q[:,inter]*(Z[s,lead][:,None]-2)]
    if 'city' in N: G.append(np.eye(nc,dtype=np.float32)[c[s]])
    return np.concatenate(G+[np.ones((len(q),1),np.float32)],1).astype(np.float32)
for sem in map(int,sys.argv[2].split(',')):
    f=f'{AQ}/arr/{PX}lin_{v}_s{sem}.npy'
    if os.path.exists(f): continue
    P=np.full(len(ya),np.nan,np.float32); Pl=P.copy(); t=time.time()
    for ib,(a,e) in enumerate(B):
        tr=np.flatnonzero(base&(h<a-A.EMBARGO)); te=np.flatnonzero((h>=a)&(h<e)); me,dp=np.nanmean(Z[tr],0),np.nanstd(Z[tr],0)+1e-6; M=matriz(tr,me,dp); G=(M.T@M).astype(np.float64); G[np.diag_indices(len(G))]+=1e-3*len(tr); w=np.linalg.solve(G,(M.T@ya[tr]).astype(np.float64)).astype(np.float32); r=ya.copy(); r[tr]=ya[tr]-M@w; lt=matriz(te,me,dp)@w; Pl[te]=lt; ok=np.zeros(len(ya),bool); ok[tr]=True
        with (A.vaga('gpu') if GPU else contextlib.nullcontext()): m=(treina_gpu if GPU else A.treina)(Z,r,ok,dict(seed=sem),500); P[te]=lt+m.predict(Z[te],num_threads=A.GBDT['num_threads'])
    P=P.reshape(nc,n,nl)+b; Pl=Pl.reshape(nc,n,nl)+b; np.save(f,P.astype(np.float32)); np.save(f'{AQ}/arr/ridge_{v}.npy',Pl.astype(np.float32)); print('ridge',v,np.nanmean(np.abs(y-Pl),(0,1)).round(4),f'ridge+trees s{sem}',np.nanmean(np.abs(y-P),(0,1)).round(4),f'{time.time()-t:.0f}s',flush=True)
