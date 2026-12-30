"""Multiple rank correlation of |e| inside strata (station x lead x month x 3-h block) for fixed sets, own error size left out (demeaning inside the month makes any memory of past errors look negative)."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/p1')
from parciais import *
R={}; w=pesos(NW,1000,3); S_={'spread':['spread'],'spread+timing':['spread','timing'],'+jump':['spread','timing','jump'],'+cape':['spread','timing','jump','cape'],'all 11 without own error':[q for q in NOMES if not q.startswith('own')]}
for b in('v3_visto','agn_fora'):
    z=np.load(f'{P1}/_mom_{b}.npz'); M,N=z['M'],z['N']
    for gn,cs in(('BR',BR),('OUT',OUT)):
        C=corr(M,N,w,cs)
        for nome,v in S_.items():
            ix=[NOMES.index(q)+1 for q in v]; G=C[...,ix,:][...,:,ix]; c=C[...,0,ix]; r=np.sqrt(np.clip(np.einsum('...i,...i',c,np.linalg.solve(G,c[...,None])[...,0]),0,1)); R[f'{b}|{gn}|{nome}']=dict(by_lead=r[0].round(3).tolist(),mean=pt(r.mean(1))); print(b,gn,nome.ljust(26),R[f'{b}|{gn}|{nome}'])
json.dump(R,open(P1+'/estratos.json','w'),indent=1)
