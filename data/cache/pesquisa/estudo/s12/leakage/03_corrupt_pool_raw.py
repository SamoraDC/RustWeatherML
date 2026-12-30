"""Leakage lens, 3: end-to-end corruption of the RAW version on real pool stations: raw arrays -> crua.atributos_crus -> scaling -> saved network of the fold where the station is held out -> forecast.
Step 0 proves that the rebuilt chain is the one that produced the saved files (table X bit for bit, forecasts P to rounding).
Step 1: every observation after hour c is replaced by garbage. A forecast for hour h may use observations up to h-24 only, so forecasts for h <= c+24 must be bit-identical.
Step 2: every forecast field valid after hour c is replaced by garbage: outputs for h <= c must be bit-identical. Positive controls: later outputs must change."""
from common import *; import time; t0=time.time(); rng=np.random.default_rng(12); F,cel=D.folds(U); var='cru_temp'; me,dp,ey,N,ix=scale(var); d=dtab(var); s_,h_=np.load(d+'s.npy'),np.load(d+'h.npy'); Xt=np.load(d+'X.npy',mmap_mode='r'); print('scales',f'{time.time()-t0:.0f}s ey {ey:.4f}',flush=True)
pick=[(k,int(i)) for k in range(5) for i in rng.choice(F[k][1],2,replace=False)]; st=np.array([U[i] for _,i in pick]); pos=np.array([i%20 for _,i in pick]); print('stations',[J['nomes'][x] for x in st])
Z,O=M2.camada('explora_pool',st); Z={k:np.array(v) for k,v in Z.items()}; la,lo=J['lat'][st],J['lon'][st]; nets={l:[net(f's8/m_cru_temp_{l}_s1_k{k}.pt')[0] for k in range(5)] for l in('base','longo')}
def chain(Z,O):
    X,n,m,esc,y=crua.atributos_crus('temp',Z,la,lo,O,24); r=(y-m)/esc; Zd,Y,Mk=rows(X,r,pos); Zn=norm(Zd[...,ix],me,dp)*Mk[...,None]; P={l:np.stack([run(nets[l][k],Zn[j:j+1],Y[j:j+1]/ey,Mk[j:j+1])[0][0] for j,(k,_) in enumerate(pick)]) for l in nets}; return X,P,Mk,m
X,P,Mk,m=chain(Z,O); w=0; tot=0
for j,x in enumerate(st): i=np.flatnonzero(s_==x); a=np.asarray(Xt[i]); b=X[j,h_[i]]; w+=int((~((a==b)|(np.isnan(a)&np.isnan(b)))).sum()); tot+=a.size
print(f'0 table rebuilt from raw arrays: {w} of {tot} values differ',f'{time.time()-t0:.0f}s',flush=True)
for l in nets:
    z=np.load(f's8/p_cru_temp_{l}_s1.npz'); q=np.stack([z['P'][i][...,0] for _,i in pick]); k=np.stack([z['M'][i] for _,i in pick]); assert (k==(Mk[:,a2:]>0)).all(); print(f'0 saved forecasts reproduced ({l}): max |difference| {np.abs(q-P[l][:,a2:])[k].max():.1e} units of ey')
H=24*np.arange(P['base'].shape[1])[None,:,None]+3*np.arange(8)[None,None]+(pos%3)[:,None,None]; bad={'obs':0,'fc':0}; n=0; first={'obs':[],'fc':[]}
for c in sorted(rng.integers(8784,17000,8)):
    O2=O.copy(); O2[:,c+1:]=rng.normal(50,30,O2[:,c+1:].shape); X2,P2,Mk2,_=chain(Z,O2); ok=Mk>0
    for l in nets: ch=(P2[l]!=P[l])&ok; bad['obs']+=int((ch&(H<=c+24)).sum()); n+=int((ok&(H<=c+24)).sum()); first['obs'].append(int(np.min(np.where(ch,H,10**9))-c))
    Z2={k:v.copy() for k,v in Z.items()}; [v.__setitem__((slice(None),slice(c+1,None)),rng.normal(50,30,v[:,c+1:].shape)) for v in Z2.values()]; X3,P3,Mk3,_=chain(Z2,O)
    for l in nets: ch=(P3[l]!=P[l])&ok; bad['fc']+=int((ch&(H<=c)).sum()); first['fc'].append(int(np.min(np.where(ch,H,10**9))-c))
    eq=lambda a,b:(a==b)|(np.isnan(a)&np.isnan(b)); fo=np.flatnonzero((~eq(X2,X)).any((0,2)))[0]-c; ff=np.flatnonzero((~eq(X3,X)).any((0,2)))[0]-c; print(f'c={c}: first input row moved by observations after c: c+{fo}; by forecasts valid after c: c+{ff} | first FORECAST moved: c+{first["obs"][-2]} / c+{first["fc"][-2]}',f'{time.time()-t0:.0f}s',flush=True)
print(f'1 observations: {bad["obs"]} of {n} forecasts for h <= c+24 changed; first change c+{min(first["obs"])} (allowed: c+25 or later)\n2 forecast fields: {bad["fc"]} forecasts for h <= c changed; first change c+{min(first["fc"])}')
