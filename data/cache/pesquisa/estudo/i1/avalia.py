import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/i1')
from medidas import *; import json
F=base('v3_visto')[:,T0:FIM]; y=np.load(f'{A.R}/explora/obs.npy')[:,T0:FIM,0][...,None]; cel=celulas()[:,T0:FIM]; est=estacao()[:,T0:FIM]; nomes=[a for a in sys.argv[1].split(',') if os.path.exists(f'{DIR}/q_{a}.npy')]; ref=sys.argv[2] if len(sys.argv)>2 else 'A'; LL={}; out={}
for k in nomes: LL[k]=resumo(np.sort(np.load(f'{DIR}/q_{k}.npy')+F[...,None],-1),y,F)
com=np.ones(y.shape,bool); com=np.isfinite(y)&np.isfinite(F)
com=np.logical_and.reduce([np.isfinite(L['is80']) for L in LL.values()])
for L in LL.values():
    for v in L: L[v]=np.where(com,L[v],np.nan)
print('rows scored',int(com.sum()),'| MAE',round(porcidade(np.where(com,abs(y-F),np.nan)),4)); br=range(4)
for k,L in LL.items():
    d={v:round(porcidade(L[v]),4) for v in L}; d['br']={v:round(porcidade(L[v][:4]),4) for v in('is80','is95','crps','c80','c95','w80')}; d['por_antecedencia']={v:[round(porcidade(L[v][:,:,l]),4) for l in range(3)] for v in('is80','is95','crps','w80','w95','c80','c95')}; d['fatias']=fatias(L,F,cel,est); g={}
    for v in('is80','is95','crps','is80_d','is95_d','crps_d'):
        x=A.ganho(LL[ref][v],L[v]) if k!=ref else None
        if x: z=A.ganho(LL[ref][v],L[v],cid=br); g[v]=dict(todas=x['ganho'],ic=x['ic95'],p=x['p'],cid=x['cidades_melhoram'],blocos=x['blocos_melhoram'],brasil=z['ganho'],ic_br=z['ic95'],p_br=z['p'],blocos_br=z['blocos_melhoram'],por_cidade=x['por_cidade'])
    if k!=ref: g['is80_por_antecedencia']=[(lambda x:[x['ganho'],*x['ic95']])(A.ganho(LL[ref]['is80'][:,:,l:l+1],L['is80'][:,:,l:l+1])) for l in range(3)]
    d['ganho']=g; out[k]=d; f=d['fatias']
    print(f"\n{k:6} IS80 {d['is80']} IS95 {d['is95']} CRPS {d['crps']} | cob80 {100*d['c80']:.1f} cob95 {100*d['c95']:.1f} | larg80 {d['w80']} larg95 {d['w95']} | BR IS80 {d['br']['is80']} cob {100*d['br']['c80']:.1f} larg {d['br']['w80']}")
    if g: print('   ganho% contra',ref,{v:(g[v]['todas'],g[v]['ic'],'BR',g[v]['brasil'],g[v]['ic_br'],'cid',g[v]['cid'],'blc',g[v]['blocos']) for v in('is80','is95','crps')}); print('   IS80 por antecedencia',g['is80_por_antecedencia'],'| por cidade',list(g['is80']['por_cidade'].values()))
    print('   cob80: quintil',f['quintil'],'larg',f['largura_quintil'],'| quintil na cidade',f['quintil_na_cidade'],'| hora',f['bloco_hora'],'| estacao',f['estacao(inv,pri,ver,out)'],'| quente',f['quente5'],'frio',f['frio5'],'| antec',f['antecedencia'],'\n   cob80 cidade',list(f['cidade'].values()),'| cob95 quintil',f['quintil95'],'quente',f['quente5_95'],'frio',f['frio5_95'])
json.dump(out,open(f'{DIR}/avalia_{sys.argv[3] if len(sys.argv)>3 else "h_i1"}.json','w'),ensure_ascii=False,indent=0,default=float)
