"""usage: a4c_variantes.py what seeds.  what = fixo:v3 | fixo:agn | fixo:uniao : the network with the simple rule (3000 steps, cosine) on the walk-forward blocks of the test year;
fixofalso:v3 : control, whole days of the features shuffled inside city and month;
fora:agn : city and its neighbours never in training, 4-month blocks like base/agn_fora (rule 'fixo'); arvfora:agn : the trees of the same design in XGBoost, same seeds."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/l1')
from comum import *
que,sems=sys.argv[1],list(map(int,sys.argv[2].split(','))); modo,v=que.split(':')
import rede_lib as L
D=L.Dados(v,modo=='fixofalso'); nc,n,nl=D.f; BF=[x for x in A.blocos((2024,8,1),(2026,2,1),4) if x[1]>B[0][0]]
for sem in sems:
    f=f'{AQ}/arr/rede_{modo}_{v}_s{sem}'; t=time.time()
    if os.path.exists(f+'.npy'): continue
    P=np.full(len(D.ya),np.nan,np.float32); S=P.copy()
    with A.vaga('gpu'):
        if modo.startswith('fixo'):
            for ib,(a,e) in enumerate(B):
                te=(D.h>=a)&(D.h<e); P[te],S[te],r=L.bloco(D,D.base&(D.h<a-A.EMBARGO),te,a,sem,'fixo')
                if ib in(2,4) and modo=='fixo': L.torch.save(dict(sd=r.state_dict(),me=D.me,dp=D.dp,sy=D.sy,falta=D.falta),f'{f}_b{ib}.pt')
        else:
            for g in A.GRUPOS:
                fo=set(g)|({0,2,3} if set(g)&{0,2,3} else set())|({10,11,12} if set(g)&{10,12} else set()); dentro=np.isin(D.c,[c for c in range(nc) if c not in fo])
                for a,e in BF:
                    te=np.isin(D.c,g)&(D.h>=a)&(D.h<e); tr=D.base&dentro&(D.h<a-A.EMBARGO)
                    if modo=='fora': P[te],S[te],_=L.bloco(D,tr,te,a,sem,'fixo')
                    else: P[te]=treina_gpu(D.Z,D.ya,tr,dict(seed=sem),500).predict(D.Z[te])
    P=P.reshape(nc,n,nl)+D.b; np.save(f+'.npy',P.astype(np.float32)); 
    if modo!='arvfora': np.save(f+'_dp.npy',S.reshape(nc,n,nl))
    print(que,sem,'MAE test year',np.nanmean(np.abs(D.y-janela(P)),(0,1)).round(4),f'{time.time()-t:.0f}s',flush=True)
