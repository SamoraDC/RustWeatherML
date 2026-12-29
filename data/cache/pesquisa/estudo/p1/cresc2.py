"""H-P1, exploratory test C: the law on the run-to-run differences themselves. Shape (alpha,S/Dinf) learned in year 1 on ages 1..6 (Sao Paulo+Rio, 4 global physical models + their mean), level from ages 1,2 of year 2, prediction of ages 3..6 of year 2; line and saturating exponential get the same treatment. Also alpha by year."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/p1')
import io,contextlib
src=open('/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/p1/cresc.py').read(); a=src.index("logit=lambda y"); b=src.index("def ajusta"); c=src.index("al0=np.zeros_like(Mi1)"); f0=src.index("def forma"); f1=src.index("P={}; par={}"); r0=src.index("def reta(y,ks)"); r1=src.index("for est in T:\n    t=T[est]\n    for nome,ms in [('4 physical'")
exec(src[:a]); exec("logit=lambda y:np.log(y/(1-y))\n"+src[r0:r1]); exec(src[b:c]); exec(src[f0:f1])
ex=lambda a:np.repeat(a[:,None],Mi1.shape[1],1); R2={}
W1,W2=pesos(52,1000,11),pesos(52,1000,12); nb=1001; z=np.zeros((nb,52)); w1,w2=np.concatenate([W1,z],1),np.concatenate([z,W2],1); ms=[0,1,3,4,7]; ok=cheio(d,[0,1,2,3,4,5,6])[:2]
S=lambda w:np.moveaxis(bs(d[:2],ok,None,w)[...,ms],-1,2).reshape(nb,2*len(ms),7); D1,D2=S(w1),S(w2); I=lambda w:bs(sat[:2],np.isfinite(sat[:2]),None,w).mean(-1)[:,:,ms].reshape(nb,-1); Mi1=I(w1); Mi2=I(w2)
fi=[i for i in range(10) if i%5<4]
for nome,D_,M_ in(('year1',D1,Mi1),('year2',D2,Mi2)): al,s=reta((D_/M_[...,None])[:,fi].mean(1),[1,2,3,4,5]); R2[nome]=dict(alpha=pt(al),S_over_Dinf=pt(s,4),doubling=round(float(2*np.log(2)/al[0]),2),D=D_[0,fi].mean(0).round(3).tolist(),Dinf=round(float(M_[0,fi].mean()),2)); print(nome,R2[nome])
alvo=[3,4,5,6]; res={}; P={}; par={}
for n in('law','satexp','line'): al,g=forma(D1,Mi1,n,[1,2,3,4,5,6]); par[n]=dict(alpha=pt(al),g=pt(g)); P[n]=ajusta(D2,[1,2],ex(al),Mi1,'line' if n=='line' else 'law',ex(g))(alvo)
print(par); E_={}
for n,p in P.items(): q=np.log(p/D2[...,alvo]); E_[n]=np.nanmean(np.abs(q),(1,2)); res[n]=dict(abs_log_error=pt(E_[n],4),signed_by_age=np.nanmean(q[0],0).round(3).tolist()); print(n,res[n])
for n in('line','satexp'): x=E_[n]-E_['law']; res['law_minus_'+n]=dict(gain=pt(x,4),share=round(float((x[1:]>0).mean()),3)); print('law better than',n,res['law_minus_'+n])
R2['testC']=res; R2['shapes']=par; json.dump(R2,open(P1+'/cresc2.json','w'),indent=1); A.registra('p1_cresc_C',tipo='H-P1',**{k:v for k,v in res.items()})
