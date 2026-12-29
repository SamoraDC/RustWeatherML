"""Leakage lens, 4b: the rest of test 4 in short pieces (the first run was stopped by its time limit after two of four cuts; those two were clean). usage: 04b_rest.py obs|fc|other|cuts"""
src=open('s12/leakage/04_corrupt_cities_raw.py').read(); head=src.split("h=np.arange(X.shape[1])")[0].replace("Xl,Pl=chain([z for z,_ in raw],O0,True); ","Pl=P; "); head=head[:head.index("print('0 lead_ma.py path")]; exec(head)
mode=sys.argv[1]; h=np.arange(X.shape[1])
if mode=='scale':
    q=np.array(e0['me']); w=np.array(e0['dp']); i=np.argsort(-np.abs(q-me)/dp)[:5]; print('largest shift of a stored mean, in spreads:',[(N[a],float((q[a]-me[a])/dp[a])) for a in i],'spread ratio range',(w/dp).min(),(w/dp).max(),q.dtype,me.dtype)
if mode=='obs':
    for c in (11000,16900):
        O2=O0.copy(); O2[:,c+1:]=rng.normal(50,30,O2[:,c+1:].shape); X2,P2=chain([z for z,_ in raw],O2,True)
        for l in range(3): ch=~eq(P2[:,:,l],Pl[:,:,l]); k=h<=c+24*(l+1); print(f'c={c} observations, lead {l+1}: {int(ch[:,k].sum())} of {int(np.isfinite(P[:,k,l]).sum())} earlier forecasts changed; first change c+{int(np.flatnonzero(ch.any(0))[0]-c)} (allowed c+{24*(l+1)+1})',f'{time.time()-t0:.0f}s',flush=True)
if mode=='fc':
    c=12345; ZL=[{k:np.where((h>c).reshape(1,-1,*[1]*(v.ndim-2)),rng.normal(50,30,v.shape),v).astype(np.float32) for k,v in z.items()} for z,_ in raw]; X3,P3=chain(ZL,O0,True)
    for l in range(3): ch=~eq(P3[:,:,l],Pl[:,:,l]); print(f'c={c} forecast fields, lead {l+1}: {int(ch[:,h<=c].sum())} earlier forecasts changed; first change c+{int(np.flatnonzero(ch.any(0))[0]-c)}',f'{time.time()-t0:.0f}s',flush=True)
if mode=='other':
    for l in range(3): ZL=[z if q==l else {k:rng.normal(50,30,v.shape).astype(np.float32) for k,v in z.items()} for q,(z,_) in enumerate(raw)]; X4,P4=chain(ZL,O0,True); print(f'every lead except {l+1} destroyed: {int((~eq(P4[:,:,l],Pl[:,:,l])).sum())} forecasts of lead {l+1} changed; of the other leads {[int((~eq(P4[:,:,q],Pl[:,:,q])).sum()) for q in range(3) if q!=l]}',f'{time.time()-t0:.0f}s',flush=True)
if mode=='cuts': exec(src[src.index("print('\\ntraining cut-offs"):])
