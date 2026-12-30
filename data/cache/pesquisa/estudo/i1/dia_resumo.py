import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/i1')
from caminhos import *; import polars as pl,json
SUF='_fixa' if len(sys.argv)>1 and sys.argv[1]=='fixa' else ''; T=pl.read_parquet(f'{DIR}/dia{SUF}.parquet'); K=json.load(open(f'{DIR}/dia_k{SUF}.json')); out={}; c,D,l=[T[x].to_numpy() for x in('c','D','l')]; g=lambda k:T[k].to_numpy().astype(np.float64)
def med(x,m=None):
    """equal weight to cities"""
    m=np.ones(len(x),bool) if m is None else m; return float(np.mean([np.nanmean(x[m&(c==i)]) for i in range(14) if (m&(c==i)).any()]))
def ganho(a,b,cid=None,m=None):
    m=np.ones(len(a),bool) if m is None else m; X=np.full((2,14,FIM-T0+24*4,3),np.nan); from caminhos import OFF
    i=24*D-OFF[c]-T0; X[0,c[m],i[m],l[m]]=a[m]; X[1,c[m],i[m],l[m]]=b[m]; z=A.ganho(X[0],X[1],cid=cid); return dict(ganho=z['ganho'],ic=z['ic95'],cid=z['cidades_melhoram'],blocos=z['blocos_melhoram'],a=z['perda_a'],b=z['perda_b'])
print('dias-cidade-antecedencia',len(T),'| fatores',K['k'],'| autocorrelacao de z',K['lag'])
out['dia_inteiro']={n:dict(por_antecedencia=[round(100*med(g(n),l==i),1) for i in range(3)],brasil=[round(100*med(g(n),(l==i)&(c<4)),1) for i in range(3)],largura=[round(med(g('w_'+n),l==i),2) for i in range(3)],por_cidade=[round(100*float(np.nanmean(g(n)[c==i])),1) for i in range(14)],por_estacao=[round(100*med(g(n),T['est'].to_numpy()==e),1) for e in range(4)]) for n in('p80','p95','s80','s95')}; out['hora_em_p80']=[round(100*med(g('h80'),l==i),1) for i in range(3)]
for n,v in out['dia_inteiro'].items(): print(n,v)
for nome in('max','min'):
    o=g(nome+'_obs'); R={}
    R['ingenuo']=dict(vies=[round(med(g(nome+'_ingenuo')-o,l==i),3) for i in range(3)],mae=[round(med(abs(g(nome+'_ingenuo')-o),l==i),3) for i in range(3)])
    for v in('tabela','schaake','direto','indep','hibrido','escala'):
        R[v]=dict(vies=[round(med(g(f'{nome}_{v}_med')-o,l==i),3) for i in range(3)],mae=[round(med(abs(g(f'{nome}_{v}_med')-o),l==i),3) for i in range(3)],**{q:[round(med(g(f'{nome}_{v}_{q}'),l==i),4) for i in range(3)] for q in('is80','c80','c95','crps','w')},c80_brasil=round(med(g(f'{nome}_{v}_c80'),c<4),3))
    for v in('schaake','direto','indep','hibrido','escala'): R[v]['contra_tabela']={q:(ganho(g(f'{nome}_tabela_{q}'),g(f'{nome}_{v}_{q}')),ganho(g(f'{nome}_tabela_{q}'),g(f'{nome}_{v}_{q}'),cid=range(4))) for q in('is80','is80d','crps')}
    R['schaake']['mae_contra_tabela']=[ganho(abs(g(f'{nome}_tabela_med')-o),abs(g(f'{nome}_schaake_med')-o)),ganho(abs(g(f'{nome}_tabela_med')-o),abs(g(f'{nome}_schaake_med')-o),cid=range(4))]; out[nome]=R
    for v,x in R.items(): print(nome,v,json.dumps(x))
t=np.isfinite(g('tmax_obs')); H=dict(empates_medios=round(float(g('tmax_emp')[t].mean()),2)); 
for v in('ing','med'): H['dist_'+v]=[round(med(g(f'tmax_d_{v}'),t&(l==i)),3) for i in range(3)]; H['ate_1h_'+v]=[round(100*med((g(f'tmax_d_{v}')<=1).astype(float),t&(l==i)),1) for i in range(3)]; H['abs_centro_'+v]=[round(med(abs(g('tmax_'+v)-g('tmax_obs')),t&(l==i)),3) for i in range(3)]
# climatology of the hour: median hour of the city's own days in the other half of the sample is not allowed; use days before the test period only
from caminhos import YP; cl=[]
for i in range(14): dd=[YP[i,d,:24] for d in range((T0-A.EMBARGO)//24)]; cl.append(np.median([np.mean(np.flatnonzero(x==np.nanmax(x))) for x in dd if np.isfinite(x).sum()>=(17 if i==2 else 22)]))
cl=np.array(cl); H['abs_centro_clima']=[round(med(abs(cl[c]-g('tmax_obs')),t&(l==i)),3) for i in range(3)]; H['c80_toca']=[round(100*med(g('tmax_c80'),t&(l==i)),1) for i in range(3)]; H['c80_centro']=[round(100*med(g('tmax_c80c'),t&(l==i)),1) for i in range(3)]; H['largura_h']=[round(med(g('tmax_hi')-g('tmax_lo'),t&(l==i)),2) for i in range(3)]; H['brasil_abs_centro(ing,med,clima)']=[round(med(abs(x-g('tmax_obs')),t&(c<4)),3) for x in(g('tmax_ing'),g('tmax_med'),cl[c])]; out['hora_max']=H; print('hora do maximo',json.dumps(H)); json.dump(out,open(f'{DIR}/dia_resumo{SUF}.json','w'),default=float)
