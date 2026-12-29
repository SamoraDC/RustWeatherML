"""H-N1 analysis. Trees = mean of 3 seeds (base/), nets = mean of 3 seeds; blends are fixed 50/50."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/l1')
from comum import *
y=np.load(f'{AQ}/arr/y.npy')[...,None]; S=(1,2,3); ab=lambda P:np.abs(y-P); R={}
def ler(p,suf='',S=S):
    f=[f'{AQ}/arr/{p}_s{s}{suf}.npy' for s in S]; return janela(np.mean([np.load(x) for x in f],0)) if all(map(os.path.exists,f)) else None
t={v:janela(np.load(f'{EST}/base/{v}_visto.npy')) for v in('v3','agn')}; n={v:ler(f'rede_real_{v}') for v in('v3','agn')}; fa={v:ler(f'rede_falso_{v}') for v in('v3','agn')}; seis={v:(janela(np.mean([np.load(f'{EST}/base/{v}_visto_s{s}.npy') for s in S]+[np.load(f'{AQ}/arr/xseed_{v}_s{s}.npy') for s in S],0)) if os.path.exists(f'{AQ}/arr/xseed_{v}_s3.npy') else None) for v in('v3','agn')}
for v in('v3','agn'):
    if n[v] is None: continue
    R[f'so_{v}']=compara(f'HN1_rede_{v}_contra_arvores_{v}',ab(t[v]),ab(n[v]),'H-N1'); R[f'mist_{v}']=compara(f'HN1_mistura_{v}_contra_arvores_{v}',ab(t[v]),ab(.5*(n[v]+t[v])),'H-N1')
    if seis[v] is not None: R[f'mist6_{v}']=compara(f'HN1_mistura_{v}_contra_6_arvores_{v}(3 lgb+3 xgb)',ab(seis[v]),ab(.5*(n[v]+t[v])),'H-N1')
    if fa[v] is not None: R[f'falso_{v}']=compara(f'HN1_CONTROLE_mistura_rede_dias_trocados_{v}',ab(t[v]),ab(.5*(fa[v]+t[v])),'H-N1 controle')
    e1,e2=y-t[v],y-n[v]; ok=np.isfinite(e1)&np.isfinite(e2); print(v,'correlation of the errors net/trees',np.corrcoef(e1[ok],e2[ok])[0,1].round(4)); R[f'corr_{v}']=float(np.corrcoef(e1[ok],e2[ok])[0,1])
m=.5*(t['v3']+t['agn'])
if n['v3'] is not None and n['agn'] is not None:
    q=.5*(n['v3']+n['agn']); R['duas_arvores']=compara('HN1_media_arvores_contra_v3',ab(t['v3']),ab(m),'H-N1'); R['duas_redes_contra_v3']=compara('HN1_media_redes_contra_v3',ab(t['v3']),ab(q),'H-N1'); R['tudo_contra_v3']=compara('HN1_arvores+redes_contra_v3',ab(t['v3']),ab(.5*(m+q)),'H-N1'); R['tudo_contra_media']=compara('HN1_arvores+redes_contra_media_arvores',ab(m),ab(.5*(m+q)),'H-N1')
    e1,e2=y-m,y-q; ok=np.isfinite(e1)&np.isfinite(e2); R['corr_medias']=float(np.corrcoef(e1[ok],e2[ok])[0,1]); print('error correlation mean trees / mean nets',round(R['corr_medias'],4))
    # CRPS: net scale against a table of past errors (city, lead, 3-hour block, expanding, known at issue)
    from collections import OrderedDict
    def tabela_dp(P):
        full=np.nan_to_num((y-P)**2),np.isfinite(y-P); nc,nn,nl=P.shape; O=np.full(P.shape,np.nan,np.float32); h=np.arange(nn); bl=(h%24)//3
        for l in range(nl):
            for k in range(8):
                i=np.flatnonzero(bl==k); s=np.cumsum(full[0][:,i,l],1); c=np.cumsum(full[1][:,i,l],1); j=np.searchsorted(i,i-24*(l+1),side='right')-1; ok=j>=0; O[:,i[ok],l]=np.sqrt(s[:,j[ok]]/np.maximum(c[:,j[ok]],1))
        return O
    tv,ta=np.load(f'{EST}/base/v3_visto.npy'),np.load(f'{EST}/base/agn_visto.npy'); sg=janela(tabela_dp(.5*(tv+ta))); sr=.5*(ler('rede_real_v3','_dp')+ler('rede_real_agn','_dp')); mist=.5*(m+q)
    c0,c1,c2=A.crps_normal(y,m,sg),A.crps_normal(y,mist,sg),A.crps_normal(y,mist,sr); c3=A.crps_normal(y,m,sr); R['crps_mistura_tabela']=compara('HN1_CRPS_mistura+tabela_contra_arvores+tabela',c0,c1,'H-N1 CRPS'); R['crps_mistura_escala_da_rede']=compara('HN1_CRPS_mistura+escala_da_rede_contra_mistura+tabela',c1,c2,'H-N1 CRPS'); R['crps_arvores_escala_da_rede']=compara('HN1_CRPS_arvores+escala_da_rede_contra_arvores+tabela',c0,c3,'H-N1 CRPS')
    for nome,M,s in(('table',mist,sg),('net',mist,sr)): z=np.abs(y-M)/s; ok=np.isfinite(z); print('coverage of the 80 % interval,',nome,round(float((z[ok]<1.2816).mean()),3),'mean width',round(float(np.nanmean(s[ok]*2*1.2816)),3)); R['cob80_'+nome]=float((z[ok]<1.2816).mean())
json.dump(R,open(f'{AQ}/rede.json','w'),indent=1)
