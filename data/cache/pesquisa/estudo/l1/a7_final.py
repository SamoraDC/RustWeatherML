"""Final table of angle L1: what each step adds to the production-like baseline (3 seeds everywhere), where the network helps, simplified training rule, unseen cities."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/l1')
from comum import *
y=np.load(f'{AQ}/arr/y.npy')[...,None]; S=(1,2,3); ab=lambda P:np.abs(y-P); R={}
def ler(p,suf='',S=S,dirr=f'{AQ}/arr'):
    f=[f'{dirr}/{p}_s{s}{suf}.npy' for s in S]; return janela(np.mean([np.load(x) for x in f],0)) if all(map(os.path.exists,f)) else None
base={v:ler(f'{v}_visto',dirr=f'{EST}/base') for v in('v3','agn')}; l1={v:ler(f'l1_{v}') for v in('v3','agn')}; rn={v:ler(f'rede_real_{v}') for v in('v3','agn')}; fx={v:ler(f'rede_fixo_{v}') for v in('v3','agn','uniao')}; t=base['v3']; med=lambda *x:np.mean(x,0)
C={'trees v3 L1':[l1['v3']],'trees v3+agn L2':[t,base['agn']],'trees v3+agn L1':[l1['v3'],l1['agn']],'net v3 (early stop)':[rn['v3']],'net v3 (fixed 3000 steps)':[fx['v3']],'net agn (fixed)':[fx['agn']],'net union (fixed)':[fx['uniao']],'trees v3 L2 + net v3 fixed':[t,fx['v3']],'trees v3 L1 + net v3 fixed':[l1['v3'],fx['v3']],'trees v3 L2 + net union fixed':[t,fx['uniao']],'trees v3 L1 + net union fixed':[l1['v3'],fx['uniao']],'2 trees L2 + 2 nets fixed':[t,base['agn'],fx['v3'],fx['agn']],'2 trees L1 + 2 nets fixed':[l1['v3'],l1['agn'],fx['v3'],fx['agn']],'2 trees L1 + net union fixed':[med(l1['v3'],l1['agn']) if l1['v3'] is not None and l1['agn'] is not None else None,fx['uniao']]}
for k,L in C.items():
    if all(x is not None for x in L): R[k]=compara('FINAL_'+k,ab(t),ab(med(*L)),'L1 tabela final')
if fx['v3'] is not None: R['fixo_contra_parada']=compara('FINAL_rede_v3_regra_fixa_contra_parada_antecipada',ab(rn['v3']),ab(fx['v3']),'H-N1 variante'); fa=ler('rede_fixofalso_v3'); 
if fx['v3'] is not None and fa is not None: R['controle_so']=compara('HN1_CONTROLE_rede_v3_dias_trocados_sozinha',ab(t),ab(fa),'H-N1 controle'); R['controle_mist']=compara('HN1_CONTROLE_mistura_rede_v3_dias_trocados',ab(t),ab(med(t,fa)),'H-N1 controle')
if fx['v3'] is not None:
    M=med(t,fx['v3']); so,es=A.sol(y.shape[1],A.LAT,A.LON); d=ab(t)-ab(M); q={}
    for nome,g in(('solar hour 0-6',(so<6)),('6-12',(so>=6)&(so<12)),('12-18',(so>=12)&(so<18)),('18-24',so>=18)): q[nome]=round(100*float(np.nansum(d[g])/np.nansum(ab(t)[g])),2)
    for i,nome in enumerate(('local winter-half (Feb-Apr N)','2','3','4')): g=(es%1>=i/4)&(es%1<(i+1)/4); q['season quarter '+str(i+1)]=round(100*float(np.nansum(d[g])/np.nansum(ab(t)[g])),2)
    e=np.abs(np.nan_to_num(t-M)); T=np.load(f'{A.R}/explora/T.npy'); sd=np.nanstd(T,-1); cor=np.nanpercentile(sd[np.isfinite(t)],[33.3,66.7]); 
    for i,(a,b) in enumerate(((-1,cor[0]),(cor[0],cor[1]),(cor[1],99))): g=(sd>a)&(sd<=b); q['model spread tercile '+str(i+1)]=round(100*float(np.nansum(d[g])/np.nansum(ab(t)[g])),2)
    print('where the 50/50 blend (trees v3 + net v3 fixed) gains, % of MAE:',q); R['onde']=q
# unseen cities: agnostic net against agnostic trees, both XGBoost/net with 3 seeds, same blocks
f0,f1=ler('rede_arvfora_agn'),ler('rede_fora_agn'); lg=janela(np.load(f'{EST}/base/agn_fora.npy')); an=janela(np.load(f'{EST}/base/ancora.npy'))
if f0 is not None and f1 is not None:
    R['fora_ancora']=compara('FORA_arvores_agn_contra_ancora',ab(an),ab(f0),'H-N1 fora'); R['fora_xgb_lgb']=compara('FORA_arvores_xgb_contra_lgb(1 semente)',ab(lg),ab(f0),'H-N1 fora'); R['fora_rede']=compara('FORA_rede_agn_contra_arvores_agn',ab(f0),ab(f1),'H-N1 fora'); R['fora_mist']=compara('FORA_mistura_contra_arvores_agn',ab(f0),ab(med(f0,f1)),'H-N1 fora'); R['fora_mist_v3']=compara('FORA_mistura_contra_v3_visto',ab(t),ab(med(f0,f1)),'H-N1 fora'); R['fora_3']=compara('FORA_media_ancora_arvores_rede_contra_arvores',ab(f0),ab(med(an,f0,f1)),'H-N1 fora')
json.dump(R,open(f'{AQ}/final.json','w'),indent=1)
