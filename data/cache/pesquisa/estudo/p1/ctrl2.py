"""Why did the plain month-wise permutation of tamanho.py still 'gain'? Permute separately the two own-error sizes and the four model quantities."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/p1')
from tamanho import *
J=lambda q:[NQ.index(x) for x in q]; e=o[...,None]-np.load(A.AQUI+'/base/v3_visto.npy'); X=np.load(P1+'/_x_v3_visto.npy'); Xb=base_x(); B0=passeia(Xb,None,e)[:2]; R={}
for nome,v in(('own error sizes',['own3','own20']),('4 model quantities',['spread','timing','jump','cape'])): R[nome]=compara('PERMUTED '+nome,e,B0,passeia(Xb,A.permuta_dias(X[...,J(v)],33),e)[:2])
R['4 model quantities real']=compara('REAL 4 model quantities',e,B0,passeia(Xb,X[...,J(['spread','timing','jump','cape'])],e)[:2],reg=False); json.dump(R,open(P1+'/ctrl2.json','w'),indent=1)
