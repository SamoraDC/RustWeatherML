"""H-I2 evaluation: coverage and scores at cities never seen, calibration from the other cities only."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/i1')
from medidas import *; import json
F=base('agn_fora')[:,T0:FIM]; y=np.load(f'{A.R}/explora/obs.npy')[:,T0:FIM,0][...,None]; cel=celulas()[:,T0:FIM]; est=estacao()[:,T0:FIM]; LL={}; out={}
for cal in('seen','loo'):
    for k in('B','B+f','C0','C0+f','C','C+f','E'):
        p=f'{DIR}/q_nv_{cal}_{k}.npy'
        if os.path.exists(p): LL[f'{cal}|{k}']=resumo(np.sort(np.load(p)+F[...,None],-1),y,F)
com=np.logical_and.reduce([np.isfinite(L['is80']) for L in LL.values()])
for L in LL.values():
    for v in L: L[v]=np.where(com,L[v],np.nan)
print('linhas',int(com.sum()),'MAE',round(porcidade(np.where(com,abs(y-F),np.nan)),4))
for k,L in LL.items():
    f=fatias(L,F,cel,est); cc=np.array(list(f['cidade'].values())); d=dict(is80=round(porcidade(L['is80']),4),is95=round(porcidade(L['is95']),4),crps=round(porcidade(L['crps']),4),c80=round(100*porcidade(L['c80']),2),c95=round(100*porcidade(L['c95']),2),w80=round(porcidade(L['w80']),3),c80_br=round(100*porcidade(L['c80'][:4]),2),c80_cidades=list(f['cidade'].values()),dp_cidades=round(float(cc.std()),2),fora_75_85=int(((cc<75)|(cc>85)).sum()),quintis=f['quintil'],c80_antecedencia=f['antecedencia'],quente=f['quente5'],frio=f['frio5'],is80_br=round(porcidade(L['is80'][:4]),4)); rng=np.random.default_rng(1); nw=L['c80'].shape[1]//168; c=L['c80'][:,:nw*168].reshape(14,nw,-1); bs=[100*np.nanmean(np.nanmean(c[:,i],(1,2))) for i in rng.integers(0,nw,(500,nw))]; d['c80_ic']=[round(float(x),2) for x in np.percentile(bs,[2.5,97.5])]
    ref=k.replace('+f','') if '+f' in k else (k.split('|')[0]+'|B' if not k.endswith('|B') else None)
    if ref: g=A.ganho(LL[ref]['is80'],L['is80']); gb=A.ganho(LL[ref]['is80'],L['is80'],cid=range(4)); g9=A.ganho(LL[ref]['is95'],L['is95']); d['ganho_contra_'+ref]=[g['ganho'],g['ic95'],gb['ganho'],gb['ic95'],g['cidades_melhoram'],g['blocos_melhoram'],'is95',g9['ganho'],g9['ic95']]
    out[k]=d; print(k,json.dumps(d))
json.dump(out,open(f'{DIR}/avalia_nv.json','w'),default=float)
