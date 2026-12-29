"""Leakage lens, 3b: the same end-to-end corruption for the version ON THE FILTER. pool: motor2.atributos + saved network of the fold where the station is held out; cities: s5/cid_temp.npz rebuilt, leads 1-3."""
from common import *; import time; t0=time.time(); rng=np.random.default_rng(21); F,cel=D.folds(U); S=M.somas('temp'); lim=A0-A.EMBARGO; g0=M.prior(S,J['usa'],lim); me,dp,ey,N,ix=scale('temp'); eq=lambda a,b:(a==b)|(np.isnan(a)&np.isnan(b))
if sys.argv[1]=='pool':
    pick=[(k,int(rng.choice(F[k][1]))) for k in range(5)]; st=np.array([U[i] for _,i in pick]); pos=np.array([i%20 for _,i in pick]); Z,O=M2.camada('explora_pool',st); Z={k:np.array(v) for k,v in Z.items()}; nets=[net(f's8/m_temp_base_s1_k{k}.pt')[0] for k in range(5)]
    def chain(Z,O): X,n,an,esc,sd,rv=M2.atributos('temp',Z,J['lat'][st],J['lon'][st],O,g0,24,0.); r=(O[...,0]-an)/esc; Zd,Y,Mk=rows(X[...,ix],r,pos); Zn=norm(Zd,me,dp)*Mk[...,None]; return X,np.stack([run(nets[k],Zn[j:j+1],Y[j:j+1]/ey,Mk[j:j+1])[0][0] for j,(k,_) in enumerate(pick)]),Mk
    X,P,Mk=chain(Z,O); z=np.load('s8/p_temp_base_s1.npz'); q=np.stack([z['P'][i][...,0] for _,i in pick]); k=np.stack([z['M'][i] for _,i in pick]); print('saved forecasts reproduced: max |difference|',f'{np.abs(q-P[:,a2:])[k].max():.1e} units of ey',f'{time.time()-t0:.0f}s',flush=True); H_=24*np.arange(P.shape[1])[None,:,None]+3*np.arange(8)[None,None]+(pos%3)[:,None,None]
    for c in (9100,12001,16222):
        O2=O.copy(); O2[:,c+1:]=rng.normal(50,30,O2[:,c+1:].shape); X2,P2,_=chain(Z,O2); ch=(P2!=P)&(Mk>0); Z2={k:v.copy() for k,v in Z.items()}; [v.__setitem__((slice(None),slice(c+1,None)),rng.normal(50,30,v[:,c+1:].shape)) for v in Z2.values()]; X3,P3,_=chain(Z2,O); c3=(P3!=P)&(Mk>0)
        print(f'c={c} observations: {int((ch&(H_<=c+24)).sum())} of {int(((Mk>0)&(H_<=c+24)).sum())} earlier forecasts changed, first c+{int(np.where(ch,H_,10**9).min()-c)} | forecast fields: {int((c3&(H_<=c)).sum())} changed, first c+{int(np.where(c3,H_,10**9).min()-c)}',f'{time.time()-t0:.0f}s',flush=True)
else:
    C=np.load('s5/cid_temp.npz'); G=[(1,5,8),(7,10)]; PR={g:M.prior(S,J['usa']&Q.longe(f,J),lim) for g,f in((tuple(a),b) for a,b in Q.FORA) if g in G}
    for l in range(3):
        Z,O=M2.cidades(l)
        for g in G:
            g_=list(g); z={k:v[g_] for k,v in Z.items()}; f=lambda z,o:M2.atributos('temp',z,A.LAT[g_],A.LON[g_],o,PR[g],24*(l+1),l+1.); X,n,an,*_=f(z,O[g_]); c=13000+100*l; o2=O[g_].copy(); o2[:,c+1:]=rng.normal(50,30,o2[:,c+1:].shape); X2,_,an2,*_=f(z,o2); L=24*(l+1); m=(~eq(X,X2)).any((0,2))|(~eq(an,an2)).any(0); i0=int(np.flatnonzero(m)[0]-c); print(f'lead {l+1} cities {g}: table rebuilt, {int((~eq(X,C["X"][g_][:,:,l])).sum())} of {X.size} values differ | observations after c: first moved input row c+{i0} (allowed c+{L+1})',f'{time.time()-t0:.0f}s',flush=True)
