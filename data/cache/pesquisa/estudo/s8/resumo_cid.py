"""H-M2 and friends: the 14 cities, days 1-3, never seen. Same treatment for every arm: correction x one factor per lead, least-squares slope on the OTHER city groups and only hours before the block minus 7 days (from Oct 2024).
usage: resumo_cid.py var label seeds   e.g. temp base 1,2,3        writes s8/enc_{var}_{label}.npz"""
import sys,os,glob; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')); import arnes as A,piscina as Q,numpy as np
var,rot,S=sys.argv[1],sys.argv[2],sys.argv[3].split(','); y=np.load(f"s5/cid_{var.replace('cru_','')}.npz")['y'][...,None]; an0=np.load(f"s5/cid_{var.replace('cru_','')}.npz")['an']; h=np.arange(y.shape[1]); a0=A.hora(2025,2,1); te=(h>=a0)[None,:,None]
ref=np.load(f's5/cid_{var}.npz')['an']  # the anchor this version started from (filter or mean of the models)
def junta(p,k): L=[np.load(p.format(s))[k] for s in S if os.path.exists(p.format(s))]; return np.mean(L,0) if L else None
m=junta(f's8/cid_{var}_{rot}_s{{}}.npz','m'); pre=junta(f's8/pre_cid_{var}_{rot}_s{{}}.npz','m')
def encolhe(up,an):
    c=up-an; r=y-an; Z=np.full_like(up,np.nan); K=[]
    for a,b in A.blocos(meses=4):
        for g,fora in Q.FORA:
            o=[i for i in range(14) if i not in fora]
            for l in range(3):
                x,z=c[o,:a-A.EMBARGO,l],r[o,:a-A.EMBARGO,l]; ok=np.isfinite(x)&np.isfinite(z); k=float(np.clip((x[ok]*z[ok]).sum()/(x[ok]**2).sum(),0,1.2)) if ok.sum()>5000 else np.nan; K.append((l+1,k)); Z[g,a:b,l]=an[g,a:b,l]+k*c[g,a:b,l]
    return Z,{l:np.round([k for q,k in K if q==l],2).tolist() for l in(1,2,3)}
R={'filtro':an0,rot:m}
if pre is not None: R[rot+'_enc'],K=encolhe(np.where((h<a0)[None,:,None],pre,m),ref); print('fatores',K); np.savez_compressed(f's8/enc_{var}_{rot}.npz',m=R[rot+'_enc'].astype(np.float32))
if var.endswith('temp'):
    R['v3']=np.load('base/v3_visto.npy'); R['arvores_enc']=np.load('s4/UP_enc.npy')
    b=R.get(rot+'_enc',m); R['ma+arv']=.5*b+.5*R['arvores_enc']; R['ma+v3']=.5*b+.5*R['v3']; R['arv+v3']=.5*R['arvores_enc']+.5*R['v3']; R['ma+arv+v3']=.5*R['ma+arv']+.5*R['v3']
pe=lambda P:np.where(te,np.abs(y-P),np.nan); L={k:pe(v) for k,v in R.items()}; ok=np.all([np.isfinite(l) for l in L.values()],0); L={k:np.where(ok,l,np.nan) for k,l in L.items()}
for n,l in L.items(): print(f"{n:12} MAE {np.nanmean(l,(0,1)).round(4)} media {np.nanmean(l):.4f} Brasil {np.nanmean(l[:4],(0,1)).round(4)}")
def cmp(p,q):
    if p in L and q in L: g,b=A.ganho_t(L[p],L[q]),A.ganho_t(L[p],L[q],cid=range(4)); print(f"{q} x {p}: {g} | Brasil {b} | por dia {(100*(1-np.nanmean(L[q],(0,1))/np.nanmean(L[p],(0,1)))).round(2)} | cidades {(100*(1-np.nanmean(L[q],(1,2))/np.nanmean(L[p],(1,2)))).round(1)}"); A.registra(f's8_cid_{var}_{q}_x_{p}',tipo='H-M2',sementes=len(S),geral=str(g),brasil=str(b))
e=rot+'_enc' if rot+'_enc' in L else rot
for p,q in(('filtro',e),(rot,e),('arvores_enc',e),('v3',e),('arv+v3','ma+v3'),('v3','ma+v3'),('arvores_enc','ma+arv'),('v3','ma+arv'),('v3','ma+arv+v3')): cmp(p,q)
