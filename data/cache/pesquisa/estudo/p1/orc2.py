"""Error budget, second part. (1) local floor: v3 residual regressed on the simultaneous anchored errors of the neighbours within 60 km (what a perfect forecast of the surrounding temperature would remove); fitted on odd weeks, scored on even weeks and vice versa. (2) null of the slow-bias oracle. (3) floors for day 1-3 with weekly bootstrap."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/p1')
src=open('/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/p1/orc.py').read(); i=src.index("rows=[]"); exec(src[:i].replace("print(gn,json.dumps(r))","pass")) # same definitions, no repeated output
R2={}; viz={}; hw=(np.arange(nh)//168)%2; loc=np.full((14,nh,4),np.nan)
for c in BR:
    js=[]; vis=set()
    for j in sorted(range(len(nomes)),key=lambda j:dist(c,j)):
        if j==c or nomes[j] in vis or not .5<dist(c,j)<60 or np.isfinite(TT[j]).mean()<.75 or abs(el[j]-el[c])>250: continue
        vis.add(nomes[j]); js.append(j)
    js=js[:6]; viz[A.CID[c]]=[(nomes[j],round(float(dist(c,j)))) for j in js]
    if not js: continue
    en=np.stack([anc(c,TT[j])[H-1000:] for j in js],1); en=np.where(np.abs(en)<12,en,np.nan)  # [h,j,l]
    for l in range(4):
        y=E[c,:,l]; ok=np.isfinite(y)&np.isfinite(en[...,l]).all(1); Xn=np.concatenate([np.ones((nh,1)),en[...,l]],1)
        for k in(0,1): t=ok&(hw==k); u=ok&(hw!=k); b=np.linalg.solve(Xn[t].T@Xn[t]+5*np.eye(Xn.shape[1]),Xn[t].T@y[t]); loc[c,u,l]=y[u]-Xn[u]@b
print('neighbours used',viz); R2['neighbours']=viz
for c in BR: k=np.isfinite(loc[c]).all(1); print('  ',A.CID[c].ljust(20),'hours',k.sum(),'| MSE v3 day0..3 on them',np.mean(E[c,k]**2,0).round(3),'-> after perfect neighbours',np.mean(loc[c,k]**2,0).round(3),'MAE',np.mean(np.abs(loc[c,k]),0).round(3)); R2.setdefault('local',{})[A.CID[c]]=dict(hours=int(k.sum()),mse_v3=np.mean(E[c,k]**2,0).round(3).tolist(),mse_local=np.mean(loc[c,k]**2,0).round(3).tolist(),mae_local=np.mean(np.abs(loc[c,k]),0).round(3).tolist())
cl=[c for c in BR if np.isfinite(loc[c]).any() and max(d for _,d in viz[A.CID[c]][:3])<45]; fr=np.where(np.isfinite(loc),E,np.nan); a,b=med(loc**2,cl),med(fr**2,cl); R2['local_share']=dict(cities=[A.CID[c] for c in cl],local_mse=[pt(a[:,l]) for l in range(4)],share=[pt(a[:,l]/b[:,l]) for l in range(4)],mae=[pt(med(np.abs(loc),cl)[:,l]) for l in range(4)]); print('local part (cities with 3 neighbours within 45 km)',R2['local_share'])
# (2)
j0=src.index("def orac(x)"); j1=src.index("for gn,cs in G: g=[A.ganho"); exec(src[j0:j1]); Es=Es.reshape(E.shape); Eo=orac(E); Eso=orac(Es)
for gn,cs in G: R2.setdefault('oracle_null',{})[gn]=[A.ganho(np.abs(Es)[:,:,[l]],np.abs(Eso)[:,:,[l]],cs)['ganho'] for l in range(4)]
print('oracle on shuffled days (null), MAE gain %',R2['oracle_null'])
# (3) floors. alpha of the growing part from the run differences (0.54/day, 0.46-0.61; triangular draw), g part does not matter below 3 days
rg=np.random.default_rng(3); al=np.concatenate([[.54],rg.normal(.54,.036,len(w)-1)])
for gn,cs in G:
    mse=med(E**2,cs); mo=med(Eo**2,cs); sh=lambda l:mo[:,l]/mse[:,l]; ra=med(np.abs(E),cs)/np.sqrt(mse); C=[]
    for l in range(4):  # weekly sums of the per-model error products -> bootstrap of (mean of 7) and (infinitely many)
        F=Z[:14] if l==0 else T[:,:,l-1]; ref=Z[:14] if l==0 else T[:,:,0]; q=[]
        for c in cs: em=np.stack([o[c]-F[c,:,m]-agn.memoria(o[c]-ref[c,:,m],24*max(l,1),12.)[0] for m in range(7)],1)[H:]; k=np.isfinite(em).all(1); s=np.where(k,em.sum(1)**2,0); t=np.where(k,(em**2).sum(1),0); q.append(np.stack([np.bincount(np.arange(nwk*168)//168,v[:nwk*168],nwk) for v in(s,t,k*1.)],1))
        q=np.einsum('bw,cwk->bck',w,np.array(q)); s,t=q[...,0]/q[...,2],q[...,1]/q[...,2]; C.append(((s-t)/42/(s/49)).mean(1))
    infr=np.stack(C,1); V1=(mse[:,2]-mse[:,1])/(np.exp(al)-1); V0=V1*np.exp(-al); f={}
    for l in(1,2,3):
        A1=mse[:,l]*np.clip(sh(l),0,1)*infr[:,l]; g=V0*(np.exp(al*l)-1); A2=mse[:,0]+g; f[f'day{l}']=dict(now=pt(np.sqrt(mse[:,l])*ra[:,l]),same_generation_floor=pt(np.sqrt(A1)*ra[:,l]),gain_left_pct=pt(100*(1-np.sqrt(A1/mse[:,l])),1),perfect_model_floor=pt(np.sqrt(A2)*ra[:,l]),synoptic_growth_mse=pt(g),fast_growth_mse=pt(mse[:,l]-mse[:,0]-g))
    R2[gn]=dict(floors=f,V0_growing=pt(V0),infinite_over_mean7=[pt(infr[:,l]) for l in range(4)],oracle_ratio=[pt(sh(l)) for l in range(4)]); print(gn,json.dumps(R2[gn]))
json.dump(R2,open(P1+'/orc2.json','w'),indent=1); A.registra('p1_orcamento',tipo='descritivo',**{g:R2[g]['floors'] for g in('BR','OUT')},local=R2['local_share'])
