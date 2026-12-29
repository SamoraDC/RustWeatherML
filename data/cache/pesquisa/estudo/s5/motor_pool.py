"""H-V1: the one-engine filter at held-out POOL stations (5 folds), 0-6 h series, scored Feb 2025..Jan 2026. Priors: other stations, before Feb 2025.
cru = mean of the models | mem = mean + decaying same-hour bias memory (half-life 12 d, the plain correction) | fil = filter 270 d"""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,piscina as Q,motor as M,kalman as K,vento as W,agn,numpy as np,time
k=int(sys.argv[1]); t=time.time(); J=Q.info(); U=np.flatnonzero(J['usa']); rng=np.random.default_rng(20261225); fold=np.full(len(J['usa']),-1); fold[U]=rng.permutation(len(U))%5; a=A.hora(2025,2,1); lim=a-A.EMBARGO; tr=(fold>=0)&(fold!=k); PR={v:M.prior(M.somas(v),tr,lim) for v in('dew','ws','u','v','gust','pres')}
ix=np.flatnonzero(fold==k); S={}; nh=A.hora(2026,2,1); sem=(np.arange(nh)[a:]-a)//168; ns=sem.max()+1; soma=lambda x:np.stack([np.nansum(np.where(sem==s,x[:,a:],0),1) for s in range(ns)],1)
def guarda(nome,x): S.setdefault(nome,[]).append(soma(x)); S.setdefault(nome+'_n',[]).append(soma(np.isfinite(x).astype(float)))
for b in np.array_split(ix,3):
    la,lo=J['lat'][b],J['lon'][b]; Z,O=M.camada('explora_pool',b); P={}
    for v in PR:
        X,e,m,s=M.regs(v,Z,la,lo,O); c,sd,rv=K.filtra(X,e,PR[v],24,270.); mem=np.stack([agn.memoria(x,24,12.)[0] for x in e*s]); f0=lambda x:np.maximum(x,0) if v in('ws','gust') else x; P[v]={'cru':m,'mem':f0(m+mem),'fil':f0(m+s*c)}
        if v not in('u','v'):
            o=e*s+m; ok=np.isfinite(o)&np.isfinite(P[v]['fil']); [guarda(f'{v}|{n}',np.where(ok,np.abs(o-x),np.nan)) for n,x in P[v].items()]
        guarda(f'{v}|z2',np.where(np.isfinite(e),(e-c)**2/(sd**2+rv),np.nan))
    o=O[...,3]; ok=np.isfinite(o)&(O[...,2]>=2)&np.isfinite(P['u']['cru'])
    for n in('cru','mem','fil'): guarda('dir|'+n,np.where(ok,W.erro_ang(o,W.direcao(P['u'][n],P['v'][n])),np.nan))
    print(k,len(b),f'{time.time()-t:.0f}s',flush=True)
np.savez(f's5/motor_f{k}.npz',ix=ix,**{n.replace('|','__'):np.concatenate(v) for n,v in S.items()})
