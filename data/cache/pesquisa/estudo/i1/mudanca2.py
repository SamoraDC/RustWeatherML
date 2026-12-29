"""Smaller tables for the interval of a temperature change. d = F(t)-F(t-k), s1,s2 = scales of the two hours.
tab  = quantiles of (r1-r2)/sqrt(s1^2+s2^2) by k x lead day x solar block (reference, 4*3*8 vectors)
tab1 = the same by k only (4 vectors)
rho  = the ONE quantile vector of z for temperature times sqrt(s1^2+s2^2-2 rho_k s1 s2), rho_k = pooled correlation of z at lag k (4 numbers, the kind of table production already keeps as 'persistence')
rho1 = quantiles of (r1-r2)/sqrt(s1^2+s2^2-2 rho_k s1 s2) by k only."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/i1')
from caminhos import *; import json
Ks=(1,3,6,24); ARM=('tab','tab1','rho','rho1'); L={(k,m,v):np.full((14,n,3),np.nan,np.float32) for k in Ks for m in ARM for v in('is80','is95','c80','c95','crps')}; TB={}
for a,b in BL:
    s,sp,z,Q,tr=bloco(a); al=alvos(a,b)&np.isfinite(FP).all(2)&np.isfinite(sp).all(2); C,DD=np.nonzero(al); Q1=np.quantile(z[tr][np.isfinite(z[tr])],PS)
    for k in Ks:
        t=np.arange(k,72); s1,s2=sp[:,:,t],sp[:,:,t-k]; e=RP[:,:,t]-RP[:,:,t-k]; u,v=z[tr][:,t].ravel(),z[tr][:,t-k].ravel(); m=np.isfinite(u)&np.isfinite(v); rho=float(np.corrcoef(u[m],v[m])[0,1]); q0=np.sqrt(s1**2+s2**2); q1=np.sqrt(np.maximum(s1**2+s2**2-2*rho*s1*s2,.02)); trm=tr[:,:,None]&np.isfinite(e); V0=np.quantile((e/q0)[trm],PS); V1=np.quantile((e/q1)[trm],PS); T3=np.zeros((3,8,len(PS)))
        for l in range(3):
            for bl in range(8): mm=trm&(LEADP[t]==l)[None,None]&(CELP[:,t]==bl)[:,None]; T3[l,bl]=np.quantile((e/q0)[mm],PS) if mm.sum()>200 else V0
        TB[f'{a}_{k}']=dict(rho=round(rho,3),V0=[round(float(V0[i]),3) for i in(I025,I10,I50,I90,I975)],V1=[round(float(V1[i]),3) for i in(I025,I10,I50,I90,I975)])
        y=(YP[:,:,t]-YP[:,:,t-k])[C,DD]; d=(FP[:,:,t]-FP[:,:,t-k])[C,DD]; w0,w1=q0[C,DD][...,None],q1[C,DD][...,None]; hh=24*(DD[:,None]+t//24)-OFF[C][:,None]+t%24; ll=np.broadcast_to(t//24,hh.shape); cc=np.broadcast_to(C[:,None],hh.shape); qt=np.stack([T3[LEADP[t],CELP[c,t]] for c in range(14)])[C]
        for m,qq in(('tab',d[...,None]+qt*w0),('tab1',d[...,None]+V0*w0),('rho',d[...,None]+Q1*w1),('rho1',d[...,None]+V1*w1)):
            for nm,val in(('is80',is_(y,qq[...,I10],qq[...,I90],.2)),('is95',is_(y,qq[...,I025],qq[...,I975],.05)),('c80',cob(y,qq[...,I10],qq[...,I90])),('c95',cob(y,qq[...,I025],qq[...,I975])),('crps',crps(y,qq[...,IQS]))): L[k,m,nm][cc,hh,ll]=val
out=dict(tabelas=TB); te=slice(T0,FIM)
for k in Ks:
    for m in ARM: out[f'{k}_{m}']={v:[round(porcidade(L[k,m,v][:,te,l]),4) if np.isfinite(L[k,m,v][:,te,l]).any() else None for l in range(3)] for v in('is80','is95','c80','c95','crps')}; print(k,m,out[f'{k}_{m}'])
    for m in ARM[1:]:
        g=A.ganho(L[k,'tab','is80'][:,te],L[k,m,'is80'][:,te]); g9=A.ganho(L[k,'tab','is95'][:,te],L[k,m,'is95'][:,te]); gb=A.ganho(L[k,'tab','is80'][:,te],L[k,m,'is80'][:,te],cid=range(4)); out[f'{k}_{m}_contra_tab']=[g['ganho'],g['ic95'],gb['ganho'],gb['ic95'],g9['ganho'],g9['ic95']]; print('   ',m,'contra tab: is80',g['ganho'],g['ic95'],'BR',gb['ganho'],'is95',g9['ganho'])
print({k:v for k,v in TB.items() if k.startswith(str(BL[-1][0]))}); json.dump(out,open(f'{DIR}/mudanca2.json','w'),default=float)
