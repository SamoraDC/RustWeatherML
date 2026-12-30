# teste seco com 3 estacoes falsas: as linhas do conjunto ampliado sao identicas a agn.atributos? peso e formas batem?
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')); import arnes as A,agn,piscina as Q,numpy as np,json
p=A.R+'/_teste_pool'; os.makedirs(p,exist_ok=True); rng=np.random.default_rng(0); D=A.carrega(chaves=['Z_T','Z_RH','Z_U','Z_V','Z_C','Z_G','Z_PR','OBS_todos'])
for k in D:
    if k!='OBS_todos': np.save(f'{p}/{k}.npy',D[k][:3,:4000])
np.save(p+'/obs.npy',D['OBS_todos'][:3,:4000]); np.save(p+'/Z_SR.npy',np.zeros((3,4000,1),np.float32)); np.save(p+'/Z_CAPE.npy',np.zeros((3,4000,1),np.float32)); json.dump(dict(nomes=['a','b','c'],lat=A.LAT[:3].tolist(),lon=A.LON[:3].tolist(),elev=[1,2,3],rede=['x']*3,usa=[True,True,True],qc=[]),open(p+'/pool.json','w'))
L,N=Q.linhas('_teste_pool'); M=Q.mini('_teste_pool',np.arange(3)); X,N2,an,mu=agn.atributos(M,A.LAT[:3],A.LON[:3],lead0=True); print(L['X'].shape,len(L['y'])); i=rng.integers(0,len(L['y']),2000); a=np.asarray(L['X'][i]); b=X[L['s'][i],L['h'][i],0]; print('iguais',bool(np.array_equal(a,b,equal_nan=True)),'| MAE bruto dia 0',np.nanmean(np.abs(M['obs'][...,0]-mu[...,0])).round(3),'ancora',np.abs(L['y']).mean().round(3)); A.testa_causal(lambda d:agn.atributos({**d,'T':d['T']},A.LAT[:3],A.LON[:3],lead0=True),M); print('causal (atraso de 24 h) ok')
import shutil; shutil.rmtree(p); shutil.rmtree(A.R+'/linhas_pool/_teste_pool_p3')
