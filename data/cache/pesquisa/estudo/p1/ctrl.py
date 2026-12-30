"""H-P3 part 4: a cleaner control. The month-wise permutation keeps each candidate's own station-hour-season climatology, which the harmonic baseline only partly has, so the permuted candidates still 'gain'.
Each candidate = slow part (same-hour mean of the 30 rows known at issue: days 1..30 before the row at the same lead) + fast part (today minus slow). Baseline+ = baseline + slow parts. Day-to-day skill = fast parts over baseline+; control = fast parts permuted inside month (3 draws); own error size: control = the same quantity 35 days earlier."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/p1')
from tamanho import *
R={}; J=lambda q:[NQ.index(x) for x in q]; e=o[...,None]-np.load(A.AQUI+'/base/v3_visto.npy'); X=np.load(P1+'/_x_v3_visto.npy'); Xb=base_x(); q4=J(['spread','timing','jump','cape']); Z=X[...,q4]; S=lenta(Z,1,30,8); F=Z-S; own=X[...,J(['own3'])]; ow35=np.stack([A.atras(own[:,:,l],35*24) for l in range(3)],2)
Bm=passeia(Xb,S,e)[:2]; B0=passeia(Xb,None,e)[:2]; R['slow_over_baseline']=compara('slow parts over baseline',e,B0,Bm,reg=False)
ful=passeia(Xb,np.concatenate([S,F],-1),e)
R['fast_over_slow']=compara('FAST parts (day-to-day)',e,Bm,ful[:2]); print('coef slow|fast last block',ful[2][-1])
for k in range(3): R[f'control{k}']=compara(f'CONTROL fast permuted {k}',e,Bm,passeia(Xb,np.concatenate([S,A.permuta_dias(F,20+k)],-1),e)[:2])
fo=passeia(Xb,np.concatenate([S,F,own],-1),e)[:2]; R['own3_added']=compara('own3 on top',e,ful[:2],fo); R['own3_control']=compara('CONTROL own3 35 d old',e,ful[:2],passeia(Xb,np.concatenate([S,F,ow35],-1),e)[:2])
for j,qn in enumerate(['spread','timing','jump','cape']): ix=[i for i in range(4) if i!=j]; R['drop_'+qn]=compara('without '+qn,e,ful[:2],passeia(Xb,np.concatenate([S,F[...,ix]],-1),e)[:2],reg=False)
json.dump(R,open(P1+'/ctrl.json','w'),indent=1)
