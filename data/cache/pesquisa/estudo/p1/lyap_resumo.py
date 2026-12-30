import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/p1')
from comum import *
L=json.load(open(P1+'/lyap.json')); S={}
G=dict(ros=lambda z:z['ros'],kan=lambda z:z['kan'],pe1=lambda z:z['pe'][0],pe3=lambda z:z['pe'][1],pe6=lambda z:z['pe'][2],pe12=lambda z:z['pe'][3],pe24=lambda z:z['pe'][4],pe48=lambda z:z['pe'][5])
for v in('anom','std'):
    ch=[k for k in L if k.startswith(v)]; 
    if not ch: continue
    r={}
    for q,g in G.items():
        d=np.array([g(L[k]['m6']['data']) for k in ch]); s=np.array([[g(z) for z in L[k]['m6']['sur']] for k in ch]); a=np.array([[g(z) for z in L[k]['m6']['ar']] for k in ch]); lo=(d<s.min(1)); hi=(d>s.max(1)); r[q]=dict(data=round(float(d.mean()),3),range=[round(float(d.min()),3),round(float(d.max()),3)],surrogate=round(float(s.mean()),3),ratio_data_to_surrogate=round(float((d/s.mean(1)).mean()),3),ratio_by_series=(d/s.mean(1)).round(3).tolist(),ar_ratio=round(float((d/a.mean(1)).mean()),3),below_all=int(lo.sum()),above_all=int(hi.sum()),n=len(ch),z_mean=round(float(((d-s.mean(1))/s.std(1)).mean()),2)); print(v,q,{k:x for k,x in r[q].items() if k!='ratio_by_series'})
    if v=='anom':
        ms={m:dict(ros=round(float(np.mean([L[k][m]['data']['ros'] for k in ch])),3),kan=round(float(np.mean([L[k][m]['data']['kan'] for k in ch])),3),ros_sur=round(float(np.mean([[z['ros'] for z in L[k][m]['sur']] for k in ch])),3),kan_sur=round(float(np.mean([[z['kan'] for z in L[k][m]['sur']] for k in ch])),3)) for m in('m4','m6','m8','m10')}; r['embedding']=ms; print('embedding',ms); print('doubling time days from ros',round(float(np.log(2)/ms['m6']['ros']),2)); print('skew of 3-h change data|surrogate',[tuple(np.round(L[k]['skew3h'],2)) for k in ch]); r['skew3h']=[L[k]['skew3h'] for k in ch]
        r['curve_ros_mean']=np.mean([L[k]['m6']['data']['cR'] for k in ch],0).round(3).tolist(); r['curve_ros_sur']=np.mean([[z['cR'] for z in L[k]['m6']['sur']] for k in ch],(0,1)).round(3).tolist(); print('ln divergence at 0,1,3,6,9,12,15,18,21,24,36,48,72 h data',r['curve_ros_mean'],'surrogate',r['curve_ros_sur'])
    r['series']=ch; S[v]=r
json.dump(S,open(P1+'/lyap_resumo.json','w'),indent=1)
if len(L)>=28 and '--reg' in sys.argv: A.registra('p1_lyapunov',tipo='H-P2',**{f'{v}_{q}':[S[v][q]['ratio_data_to_surrogate'],S[v][q]['below_all'],S[v][q]['above_all'],S[v][q]['n']] for v in S for q in('ros','kan','pe24')})
