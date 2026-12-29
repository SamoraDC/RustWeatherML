"""Scores the own-station and neighbour arms (3-seed means) at issue hours 00,03,...,21 UTC, 2025-02..2026-01. usage: avalia.py [propria|viz]"""
import sys; sys.path[:0]=['/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo','/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/o1']
from comum import *
D=dados(); quem=sys.argv[1]; R={}
def media(k,dl): F=[f'{AQ}/p_{k}_s{s}_d{dl}.npy' for s in(1,2,3)]; return np.mean([np.load(f) for f in F],0) if all(map(os.path.exists,F)) else None
for dl in [int(x) for x in sys.argv[2].split(",")]:
    P=prepara(D,dl); L={k:perdas(P,np.load(f'{AQ}/p_{k}_d{dl}.npy')) for k in('prod','raft5')}; L['sem']=perdas(P,np.zeros((14,P['n']-T0,H),np.float32))
    for k in('arv','err','perm','bpro','bviz','bvizp','aviz','avizp'):
        x=media(k,dl); 
        if x is not None: L[k]=perdas(P,x); um=[perdas(P,np.load(f'{AQ}/p_{k}_s{s}_d{dl}.npy')) for s in(1,2,3)]; print(f'd{dl} {k} MAE +1..+6 de cada semente',[round(float(np.nanmean(np.nanmean(q[...,:6].reshape(len(q),-1),1)[BR])),4) for q in um])
    ok=np.isfinite(L['prod'])&np.isfinite(L['raft5'])&np.isfinite(L['sem']); L={k:np.where(ok,x,np.nan) for k,x in L.items()}
    pares=[('arv','prod'),('arv','raft5'),('arv','sem'),('arv','err'),('err','raft5'),('perm','err')] if quem=='propria' else [('bviz','bpro'),('bvizp','bpro'),('bpro','arv'),('bviz','arv'),('bviz','prod'),('aviz','arv'),('avizp','arv')]
    if quem=='propria':
        for nome,cs in(('todas',list(range(14))),('Brasil',BR)): print(f'd{dl} {nome} MAE +1,2,3,4,6,9,12,18,24 h'); [print(f'   {k:6}',np.nanmean(np.nanmean(L[k][cs].reshape(len(cs),-1,H),1),0)[[0,1,2,3,5,8,11,17,23]].round(3)) for k in('sem','prod','raft5','arv') if k in L]
    if len(sys.argv)>3: pares=[tuple(x.split(':')) for x in sys.argv[3].split(',')]
    for a,b in pares:
        if a not in L or b not in L: continue
        for nome,cs in((('todas',None),('Brasil',BR)) if quem=='propria' else (('Brasil',BR),)):
            g=compara(L[b],L[a],cs); R[f'd{dl}_{nome}_{a}_vs_{b}']=g; print(f'd{dl} {nome:6} {a} contra {b}:',' | '.join(f'{f}: {curto(q)}' for f,q in g.items())); print('        +1..+6 por cidade',g['1-6']['por_cidade'] if nome=='Brasil' or quem=='propria' else '')
            A.registra(f'o1_{a}_vs_{b}_d{dl}_{nome}',tipo='H-O1',base='v3_visto',sementes=3,**{'h'+f:[q['ganho'],*q['ic95'],q['cidades_melhoram'],q['blocos_melhoram']] for f,q in g.items()})
json.dump(R,open(f'{AQ}/res_{quem}_d{sys.argv[2]}{'_ctl' if len(sys.argv)>3 else ''}.json','w'),default=float)
