"""Leakage lens, 4: end-to-end corruption of the RAW version at the 14 cities, days 1-3 (lead index l = 0,1,2).
Networks: s8/mc_cru_temp_base_s1_<block>.pt (claim C5). The networks of claim C4 (lead_ma.py) were not saved, so the C4 code path is run line by line with these networks padded with one zero-weight input (the lead): the causal structure does not depend on the weights.
Rule under test: forecast of hour h at lead l may use observations <= h-24(l+1), forecast fields of ITS OWN lead valid <= h, nothing from younger leads."""
from common import *; import time; t0=time.time(); rng=np.random.default_rng(5); me,dp,ey,N,ix=scale('cru_temp'); C=np.load('s5/cid_cru_temp.npz'); nc=list(C['nomes']); jx=[nc.index(n) for n in N]; BL=A.blocos(meses=4); nets={a:net(f's8/mc_cru_temp_base_s1_{a}.pt')[0] for a,_ in BL}; saved=np.load('s8/cid_cru_temp_base_s1.npz')['m']; e0=torch.load(f's8/mc_cru_temp_base_s1_{BL[0][0]}.pt',map_location='cpu',weights_only=False); print('scales stored with the network = recomputed:',np.allclose(e0['me'],me,atol=1e-5),np.allclose(e0['dp'],dp,atol=1e-5),abs(e0['ey']-ey)<1e-6)
def pad(m):
    k=m.c1.weight.shape[1]; q=ma2.MA(k+1); st={a:v.clone() for a,v in m.state_dict().items()}; [st.__setitem__(a,torch.cat([st[a],torch.zeros(st[a].shape[0],1)],1)) for a in('c1.weight','lin.weight')]; q.load_state_dict(st); return q.eval()
padn={a:pad(m) for a,m in nets.items()}
raw=[M2.cidades(l) for l in range(3)]; O0=raw[0][1]
def chain(ZL,O,lead_path):
    """returns inputs [14,h,3,k] and forecasts [14,h,3] (C) through cid_ma.py (lead_path False) or lead_ma.py (True)"""
    X=[];an=[]
    for l in range(3): x,n,m,esc,y=crua.atributos_crus('temp',ZL[l],A.LAT,A.LON,O,24*(l+1)); X.append(x); an.append(m)
    X=np.stack(X,2); an=np.stack(an,2); r=(y[...,None]-an)/ey; Xn=norm(X[...,jx],me,dp); T=X.shape[1]; nd=T//24; P=np.full((14,T,3),np.nan,np.float32)
    for a,b in BL:
        for l in range(3):
            if not lead_path: q=r[...,l].reshape(14,nd,24); k=np.isfinite(q); u,_=run(nets[a],Xn[:,:,l].reshape(14,nd,24,-1),np.nan_to_num(q).astype(np.float32),k.astype(np.float32),atraso=l+2,peso=1/3); P[:,a:b,l]=u.reshape(14,-1)[:,a:b]
            else: q=r[:,:b,l].reshape(14,b//24,24); k=np.isfinite(q); z=Xn[:,:b,l].reshape(14,b//24,24,-1); z=np.concatenate([z,np.full_like(z[...,:1],(l+1)/2)],-1); u,_=run(padn[a],z,np.nan_to_num(q).astype(np.float32),k.astype(np.float32),atraso=l+2,peso=1/3); P[:,a:b,l]=u.reshape(14,-1)[:,a:b]
    return X,an+ey*P
X,P=chain([z for z,_ in raw],O0,False); eq=lambda a,b:(a==b)|(np.isnan(a)&np.isnan(b)); print('0 inputs rebuilt:',int((~eq(X,C['X'])).sum()),'of',X.size,'values differ from s5/cid_cru_temp.npz | saved C5 forecasts reproduced, max |difference|',f"{np.nanmax(np.abs(P-saved)):.1e} C",f'{time.time()-t0:.0f}s',flush=True)
Xl,Pl=chain([z for z,_ in raw],O0,True); print('0 lead_ma.py path with the padded network = cid_ma.py path: max |difference|',f"{np.nanmax(np.abs(Pl-P)):.1e} C",flush=True)
h=np.arange(X.shape[1]); bad=np.zeros((2,3,3),int); n=np.zeros(3,int); first={}
for c in sorted(rng.integers(8900,17200,4)):
    O2=O0.copy(); O2[:,c+1:]=rng.normal(50,30,O2[:,c+1:].shape)
    for pi,path in enumerate((False,True)):
        X2,P2=chain([z for z,_ in raw],O2,path)
        for l in range(3):
            ch=~eq(P2[:,:,l],(Pl if path else P)[:,:,l]); k=h<=c+24*(l+1); bad[pi,0,l]+=int(ch[:,k].sum()); n[l]+=int(np.isfinite(P[:,k,l]).sum()); first.setdefault(('obs',l),[]).append(int(np.flatnonzero(ch.any(0))[0]-c))
    # forecast fields: own lead after c; then the two OTHER leads destroyed completely
    ZL=[{k:np.where((h>c).reshape(1,-1,*[1]*(v.ndim-2)),rng.normal(50,30,v.shape),v).astype(np.float32) for k,v in z.items()} for z,_ in raw]; X3,P3=chain(ZL,O0,True)
    for l in range(3): ch=~eq(P3[:,:,l],Pl[:,:,l]); bad[1,1,l]+=int(ch[:,h<=c].sum()); first.setdefault(('fc',l),[]).append(int(np.flatnonzero(ch.any(0))[0]-c))
    print(f'c={c}',{f'{k[0]} lead {k[1]+1}':f'c+{min(v)}' for k,v in first.items()},f'{time.time()-t0:.0f}s',flush=True)
for l in range(3):
    ZL=[z if q==l else {k:rng.normal(50,30,v.shape).astype(np.float32) for k,v in z.items()} for q,(z,_) in enumerate(raw)]; X4,P4=chain(ZL,O0,True); bad[1,2,l]=int((~eq(P4[:,:,l],Pl[:,:,l])).sum())
print('1 observations after c, changed forecasts among the ones issued before (lead 1,2,3): cid_ma path',bad[0,0].tolist(),'lead_ma path',bad[1,0].tolist(),'of',n.tolist(),'| first change allowed: c+25, c+49, c+73')
print('2 own-lead forecast fields valid after c:',bad[1,1].tolist(),'| 3 every OTHER lead destroyed:',bad[1,2].tolist())
print('\ntraining cut-offs of lead_ma.py and cid_ma.py, measured on arrays holding the hour index itself (same reshape as f3)')
T=X.shape[1]; nd=T//24; H=np.broadcast_to(h[None,:],(14,T)); Hc=np.stack([H[:,p::3] for p in range(3)],1).reshape(14,3,nd,8)
for a,b in BL: L_=(a-A.EMBARGO)//24; print(f'block {a}..{b-1}: city rows used in training end at hour {Hc[:,:,:L_].max()}, pool rows at hour {24*L_-1}; gap to the block {a-Hc[:,:,:L_].max()} h')
print('v3 blocks (base/gera.py, 2 months):',[(a,b,'trained up to hour',a-A.EMBARGO-1) for a,b in A.blocos(meses=2)])
