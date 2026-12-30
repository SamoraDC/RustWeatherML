"""H-L2 follow-up, fixed in advance: (1) null control and mechanism of the only aggregator that passed (MLpol, one weight vector per city and lead); (2) does it still help once the networks are in the pool? Start 2025-02-01 with equal weights, no warm-up, whole test year scored."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/l1')
from comum import *
import online; from a3_online import peritos,H0,NOMES
E,y=peritos(); y1=y[...,0].astype(np.float64); L=lambda P:np.abs(y-janela(P)); med=.5*(E[...,9]+E[...,10]); R={}; ml=online.VAR['mlpol_cid']
P,W=online.agrega(E,y1,H0,*ml); R['mlpol_cid']=compara('HL2b_mlpol_cid_contra_media2',L(med),L(P),'H-L2')
yf=A.permuta_dias(y1,7); Pf,_=online.agrega(E,yf,H0,*ml); 
# null control: the aggregator learns from observations of other days of the same month
R['controle_obs_trocadas']=compara('HL2b_CONTROLE_mlpol_observacoes_de_dias_trocados',L(med),L(Pf),'H-L2 controle')
G=np.where(np.isfinite(E),E,0)
def usa(W): W=np.where(np.isfinite(E)&np.isfinite(W),W,0); s=W.sum(-1); return np.where(np.isfinite(P)&(s>0),(W*G).sum(-1)/np.maximum(s,1e-9),np.nan)
R['pesos_dias_trocados']=compara('HL2b_mlpol_pesos_de_dias_trocados_contra_mlpol',L(P),L(usa(A.permuta_dias(W,3))),'H-L2 mecanismo')
Wm=W.mean(0,keepdims=True).repeat(14,0); R['pesos_medios_das_cidades']=compara('HL2b_mlpol_pesos_medios_de_todas_as_cidades_contra_mlpol',L(P),L(usa(Wm)),'H-L2 mecanismo')
a,b=B[0][0],B[-1][1]; print('mean weights in the test year per city (lead 1):'); 
for c in range(14): w=np.nanmean(W[c,a:b,0],0); print('  ',A.CID[c],{NOMES[i]:round(float(w[i]),2) for i in np.argsort(-w)[:5]})
q=np.abs(np.diff(W[:,a:b],axis=1)).sum(-1); print('mean absolute change of the weights per day',round(float(np.nanmean(q)*24),3)); 
ler=lambda p:np.mean([np.load(f'{AQ}/arr/{p}_s{s}.npy') for s in(1,2,3)],0)
rg='rede_fixo' if all(os.path.exists(f'{AQ}/arr/rede_fixo_{v}_s3.npy') for v in('v3','agn')) else 'rede_real'; n3,na=ler(rg+'_v3'),ler(rg+'_agn'); E2=np.concatenate([E,n3[...,None],na[...,None]],-1).astype(np.float64); m4=np.mean([E[...,9],E[...,10],n3,na],0); print('nets used:',rg)
for nome,X in(('13_peritos',E2),('so_4_finalistas',E2[...,[9,10,11,12]])):
    for k in('mlpol_cid','mlpol_pool','boa_cid'):
        Q,W2=online.agrega(X,y1,a,*online.VAR[k]); R[f'{k}_{nome}']=compara(f'HL2b_{k}_{nome}_contra_media_dos_4',L(m4),L(Q),'H-L2 com redes')
        if k=='mlpol_cid' and nome=='13_peritos': print('mean weights, 13 experts, all cities and leads',{n:round(float(x),2) for n,x in zip(NOMES+['net_v3','net_agn'],np.nanmean(W2[:,a:b],(0,1,2)))}); np.save(f'{AQ}/arr/mlpol13.npy',Q.astype(np.float32))
R['m4_contra_v3']=compara('HL2b_media_dos_4_contra_v3',L(E[...,9]),L(m4),'H-L2 com redes'); json.dump(R,open(f'{AQ}/online_rede.json','w'),indent=1)
