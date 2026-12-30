"""Follow-ups (light): 1) neighbour gain split by the age of the city's own newest observation, by day/night and with/without rain; 2) same table recipe on a base fed with 0-6 h forecasts (bracket for production, whose runs are 6-12 h old instead of 24-29 h)."""
import sys; sys.path[:0]=['/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo','/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/o1']
from comum import *; import comum
R={}; D=dados(viz=True); med=lambda k,dl:np.mean([np.load(f'{AQ}/p_{k}_s{s}_d{dl}.npy') for s in(1,2,3)],0)
for dl in [int(x) for x in sys.argv[1].split(',')]:
    if not os.path.exists(f'{AQ}/p_bviz_s3_d{dl}.npy') or not os.path.exists(f'{AQ}/p_arv_s3_d{dl}.npy'): continue
    P=prepara(D,dl); pr={'prod':np.load(f'{AQ}/p_prod_d{dl}.npy'),'raft5':np.load(f'{AQ}/p_raft5_d{dl}.npy'),'arv':med('arv',dl),'bpro':med('bpro',dl),'bviz':med('bviz',dl)}; ref='bpro' if np.nanmean(perdas(P,pr['bpro'],BR)[...,:6])<np.nanmean(perdas(P,pr['arv'],BR)[...,:6]) else 'arv'; L={k:perdas(P,x)[BR] for k,x in pr.items()}
    id_=(np.arange(P['n'])[None]-P['j'])[BR][:,T0:]; idade=np.where(P['j'][BR][:,T0:]>=0,id_,99); so=P['so'][BR][:,T0:]; noite=(so<6)|(so>=18); ch=np.nanmax(np.stack([A.atras(D['obs'][:4,:,6],i) for i in range(3)]),0)[:,T0:]>0; print(f'atraso {dl}: melhor modelo proprio no Brasil a +1..+6 h =',ref,{k:round(float(np.nanmean(np.nanmean(x[...,:6].reshape(4,-1),1))),4) for k,x in L.items()})
    for nome,m in(('tudo',np.ones_like(noite)),('obs propria fresca (idade<=atraso)',idade<=dl),('obs propria velha',idade>dl),('emissao de dia',~noite),('emissao de noite',noite),('chuva nas ultimas 3 h',ch),('sem chuva',~ch)):
        a,b=(np.where(m[...,None],L[k],np.nan)[...,:6] for k in(ref,'bviz')); g=A.ganho(a,b); R[f'd{dl}_{nome}']=g; print(f'   {nome:38} n={int(np.isfinite(a).sum()):6d} bviz contra {ref} +1..+6: {curto(g)}',{A.CID[k]:v for k,v in g['por_cidade'].items()})
    for h in(1,2,3,4,5,6,8,12): g=A.ganho(L[ref][...,h-1:h],L['bviz'][...,h-1:h]); print(f'   +{h} h: {curto(g)}')
# 2) fresher runs
if sys.argv[1]!='0': json.dump(R,open(f'{AQ}/res_extra_d{sys.argv[1]}.json','w'),default=float); sys.exit()
Z=np.nanmean(np.load(f'{PD}/Z_T.npy')[:14],-1)+np.load(f'{EST}/../dados/explora_v3_lead0.npy')[...,0]; B1=D['BASE'].copy(); v=np.isfinite(Z); comum.N0=A.hora(2025,2,1); BB=A.blocos((2025,8,1),(2026,2,1))
for nome,base in(('dia 1 (24-29 h)',np.where(v,B1[:,:,0,0],np.nan)),('0-6 h',np.where(v,Z,np.nan))):
    D['BASE']=np.repeat(base[:,:,None,None],3,2); P=prepara(D,0); S={k:arr() for k in('prod','raft5')}; phi=[]
    for a,b in BB:
        tb=tabelas(P,a-A.EMBARGO); c,t,h=grade(P,a,b); m=memoria(P,tb,c,t,h); phi.append(tb['prod'])
        for k in S: S[k][c,t-T0,h-1]=m[k]
    s=np.full((14,P['n']-T0,H),np.nan,np.float32); q=slice(BB[0][0]-T0,None); s[:,q]=0; L={'sem':perdas(P,s),**{k:perdas(P,x) for k,x in S.items()}}; print(nome,'| inclinacao a 1,3,6,12,24 h',phi[-1][[0,2,5,11,23]].round(3))
    for cn,cs in(('todas',None),('Brasil',BR)):
        for a_,b_ in(('prod','sem'),('raft5','prod')): g=compara(L[b_],L[a_],cs,('1-3','1-6','7-12')); R[f'base {nome} {cn} {a_}_vs_{b_}']=g; print(f'   {cn} {a_} contra {b_}:',' | '.join(f'{f}: {curto(x)}' for f,x in g.items())); A.registra(f'o1_base_{nome}_{a_}_vs_{b_}_{cn}',tipo='H-O1',**{'h'+f:[x['ganho'],*x['ic95']] for f,x in g.items()})
# 3) places never seen: base agn_fora (city and neighbours out of training) and tables fitted without the city and its neighbours
comum.N0=A.hora(2024,8,1); D['BASE']=np.load(f'{EST}/base/agn_fora.npy')[...,None]
for dl in(0,1):
    P=prepara(D,dl); S={k:arr() for k in('prod','raft5')}
    for g in A.GRUPOS:
        f=set(g)|({0,2,3} if set(g)&{0,2,3} else set())|({10,11,12} if set(g)&{10,12} else set()); dentro=[c for c in range(14) if c not in f]
        for a,b in BL:
            tb=tabelas(P,a-A.EMBARGO,dentro); c,t,h=grade(P,a,b,g); m=memoria(P,tb,c,t,h)
            for k in S: S[k][c,t-T0,h-1]=m[k]
    L={'sem':perdas(P,np.zeros((14,P['n']-T0,H),np.float32)),**{k:perdas(P,x) for k,x in S.items()}}
    for cn,cs in(('todas',None),('Brasil',BR)):
        for a_,b_ in(('prod','sem'),('raft5','prod'),('raft5','sem')): g=compara(L[b_],L[a_],cs,('1-3','1-6','7-12','13-24')); R[f'nunca vista d{dl} {cn} {a_}_vs_{b_}']=g; print(f'cidade nunca vista, atraso {dl}, {cn}: {a_} contra {b_}:',' | '.join(f'{f}: {curto(x)}' for f,x in g.items())); A.registra(f'o1_nuncavista_{a_}_vs_{b_}_{cn}_d{dl}',tipo='H-O1',base='agn_fora',**{'h'+f:[x['ganho'],*x['ic95']] for f,x in g.items()})
json.dump(R,open(f'{AQ}/res_extra_d{sys.argv[1]}.json','w'),default=float)
