import sys; sys.path[:0]=['/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo','/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/o1']
from comum import *
D=dados(); R={}
for dl in(0,1):
    P=prepara(D,dl); Z=lambda k:np.load(f'{AQ}/p_{k}_d{dl}.npy'); l0=perdas(P,arr()*0+0 if False else np.zeros((14,P['n']-T0,H),np.float32)); L={k:perdas(P,Z(k)) for k in('prod','raft1','raft5')}
    ok=np.isfinite(l0)&np.isfinite(L['prod'])&np.isfinite(L['raft5']); l0=np.where(ok,l0,np.nan); L={k:np.where(ok,x,np.nan) for k,x in L.items()}
    print(f'=== atraso {dl} h | linhas pontuadas {int(ok.sum())}'); m=lambda x,cs:np.nanmean(np.nanmean(x[cs].reshape(len(cs),-1,H),1),0)
    for nome,cs in(('todas',list(range(14))),('Brasil',BR)):
        print(nome,'MAE por hora a frente'); 
        for k,x in(('sem ajuste',l0),*L.items()): print(f'  {k:10}',m(x,cs)[[0,1,2,3,5,8,11,17,23]].round(3))
        for a,b,x,y in(('prod','sem ajuste',l0,L['prod']),('raft1','prod',L['prod'],L['raft1']),('raft5','prod',L['prod'],L['raft5']),('raft5','raft1',L['raft1'],L['raft5'])):
            g=compara(x,y,cs if nome=='Brasil' else None); R[f'd{dl}_{nome}_{a}_vs_{b}']=g; print(f'  {a} contra {b}:',' | '.join(f'{f}: {curto(q)}' for f,q in g.items()))
            A.registra(f'o1_{a}_vs_{b}_d{dl}_{nome}',tipo='H-O1',base='v3_visto',emissoes='00,03..21 UTC, 2025-02..2026-01',**{'h'+f:[q['ganho'],*q['ic95'],q['cidades_melhoram'],q['blocos_melhoram']] for f,q in g.items()})
    print('por cidade, raft5 contra prod, +1..+6:',R[f'd{dl}_todas_raft5_vs_prod']['1-6']['por_cidade'])
json.dump(R,open(f'{AQ}/res_tab.json','w'),default=float)
tb=np.load(f'{AQ}/tab_d0_b5.npz'); print('phi producao (treino ate 2025-11)',tb['prod'].round(3)); print('raft1: inclinacao por hora solar do ultimo erro (colunas 0,3,..21) para k=1,3,6,9,12,18,24'); 
for k in(1,3,6,9,12,18,24): print(k,tb['raft1'][k-1,::3].round(2))
