"""Coverage of the 80 % interval by quintile of predicted width (H-I1's own criterion), station-free scale model with 5 inputs; seen (v3_visto) and unseen (agn_fora, group left out)."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/p1')
from tamanho import *
J=lambda q:[NQ.index(x) for x in q]; v5=['spread','timing','jump','cape','own20']; R={}; Xa=base_x(False)
def tab(nome,e,s,Q):
    c=notas(e,s,Q)[2]; wd=Q[...,20]-Q[...,19]
    for gn,cs in(('BR',BR),('OUT',OUT)):
        q=[]; ww=[]; er=[]
        for x in cs:
            m=np.isfinite(s[x])&(hh>=H1)[:,None]; k=np.digitize(wd[x][m],np.quantile(wd[x][m],[.2,.4,.6,.8])); q.append([c[x][m][k==i].mean() for i in range(5)]); ww.append([wd[x][m][k==i].mean() for i in range(5)]); er.append([np.abs(e[x][m][k==i]).mean() for i in range(5)])
        R[f'{nome}|{gn}']=dict(coverage=np.mean(q,0).round(3).tolist(),width_C=np.mean(ww,0).round(2).tolist(),mae_C=np.mean(er,0).round(2).tolist()); print(nome,gn,R[f'{nome}|{gn}'])
e=o[...,None]-np.load(A.AQUI+'/base/v3_visto.npy'); X=np.load(P1+'/_x_v3_visto.npy'); B0=passeia(base_x(),None,e)[:2]; tab('no candidates, seen',e,*B0); tab('5 inputs, seen',e,*passeia(Xa,X[...,J(v5)],e)[:2])
ef=o[...,None]-np.load(A.AQUI+'/base/agn_fora.npy'); Xf=np.load(P1+'/_x_agn_fora.npy'); s=np.full(ef.shape,np.nan,np.float32); Q=np.full((*ef.shape,len(QL)),np.nan,np.float32)
for g in A.GRUPOS: f=set(g)|({0,2,3} if set(g)&{0,2,3} else set())|({10,11,12} if set(g)&{10,12} else set()); q=passeia(Xa,Xf[...,J(v5)],ef,treino_c=[c for c in range(14) if c not in f]); s[g]=q[0][g]; Q[g]=q[1][g]
tab('5 inputs, unseen',ef,s,Q); json.dump(R,open(P1+'/quintis.json','w'),indent=1)
