"""Wind at fixed leads 1-3 for the 14 cities (never in the prior, nor stations within 150 km), Feb 2025..Jan 2026. cru = mean of the models | mem = + decaying same-hour bias (12 d) | fil = filter 270 d. Then the same for the 0-6 h series."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,piscina as Q,motor as M,kalman as K,vento as W,agn,numpy as np,pickle
D=A.carrega('explora_ms',chaves=['WS','WD','WG','I_ws','I_wd','I_gust','I_cloud','I_dew','T','RH','obs']); J=Q.info(); a=A.hora(2025,2,1); lim=a-A.EMBARGO; O=D['obs']; S={v:M.somas(v) for v in('ws','u','v')}; nh=O.shape[1]; hz=np.arange(nh); R={v:{n:np.full((14,nh,3),np.nan,np.float32) for n in('cru','mem','fil')} for v in S}; PR={}
for l in range(3):
    ws,wd=D['WS'][:,:,l,:7].copy(),D['WD'][:,:,l,:7].copy(); ws[...,2]=D['I_ws'][:,:,l,0]; wd[...,2]=D['I_wd'][:,:,l,0]; U,V=W.uv(ws,wd); G=D['WG'][:,:,l,:7].copy(); G[...,2]=D['I_gust'][:,:,l,0]; T=D['T'][:,:,l]; td=D['I_dew'][:,:,l,0]; RH=np.full_like(T,np.nan); RH[...,2]=100*np.exp(17.625*td/(243.04+td)-17.625*T[...,2]/(243.04+T[...,2])); Z=dict(T=T,RH=RH,U=U,V=V,G=G,C=D['I_cloud'][:,:,l,0],PR=T)
    for v in S:
        X,e,m,s=M.regs(v,Z,A.LAT,A.LON,O); mem=np.stack([agn.memoria(x,24*(l+1),12.)[0] for x in e*s]); R[v]['cru'][:,:,l]=m; R[v]['mem'][:,:,l]=m+mem
        for g,fora in Q.FORA:
            pr=PR.get((tuple(g),v)) or M.prior(S[v],J['usa']&Q.longe(fora,J),lim); PR[tuple(g),v]=pr; R[v]['fil'][g,:,l]=(m+s*0)[g]+s[g]*K.filtra(X[g],e[g],pr,24*(l+1),270.)[0]
pickle.dump(PR,open('s5/priors_vento.pkl','wb')); np.savez('s5/vento_fixo.npz',**{f'{v}_{n}':x for v,d in R.items() for n,x in d.items()}); te=(hz>=a)[None,:,None]
ew={n:np.where(te,np.abs(O[...,2][...,None]-np.maximum(x,0)),np.nan) for n,x in R['ws'].items()}; k=te&(O[...,2]>=2)[...,None]&np.isfinite(O[...,3])[...,None]; ed={n:np.where(k,W.erro_ang(O[...,3][...,None],W.direcao(R['u'][n],R['v'][n])),np.nan) for n in('cru','mem','fil')}
for nome,E in(('velocidade',ew),('direcao',ed)):
    for n in E: print(nome,n,'MAE por dia',np.nanmean(E[n],(0,1)).round(3),'Brasil',np.nanmean(E[n][:4],(0,1)).round(3))
    for ref in('cru','mem'): g,b=A.ganho(E[ref],E['fil']),A.ganho(E[ref],E['fil'],cid=range(4)); print(f"  filtro x {ref}: {g['ganho']:+.2f}% {g['ic95']} Brasil {b['ganho']:+.2f}% {b['ic95']} cidades+ {g['cidades_melhoram']} {list(g['por_cidade'].values())}"); A.registra(f's5_{nome}_fixo_x_{ref}',tipo='H-W1/W3',ganho=g['ganho'],ic=g['ic95'],brasil=b['ganho'],ic_br=b['ic95'])
