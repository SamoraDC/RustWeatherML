"""H-P3 part 1: rank correlation of |error| with each candidate INSIDE strata station x lead x calendar month (of each year) x 3-h block, so station, hour and season are gone.
Ranks are centred per stratum, cross-products are kept per week, and every number is a function of those sums: weekly bootstrap for all of them. Negative control: candidates with whole days permuted inside city and month.
Also the ceiling: how much can the true error scale vary from day to day? From the kurtosis of the errors inside strata (Gaussian with log-normal scale: K=3 exp(4 beta^2))."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/p1')
from comum import *
from scipy.stats import rankdata
o=np.load(A.R+'/explora/obs.npy',mmap_mode='r')[...,0]; NOMES=json.loads(open(P1+'/nomes.json').read()) if os.path.exists(P1+'/nomes.json') else ['spread','jump','growth','dt3','dt24','cloud','cloud_dis','wind','cape','own3','own20','timing','spread24']
H0=A.hora(2024,9,1); n=ND*24; day=np.arange(n)//24; ym=np.array([(np.datetime64('2024-02-01')+np.timedelta64(int(k),'D')).astype(object).strftime('%Y%m') for k in range(ND)]); ymi=np.unique(ym,return_inverse=True)[1][day]; wk=day//7; NW=wk.max()+1; nq=len(NOMES)
def ranks(Y):  # Y[c,h,l,v] with column 0 = |e| -> centred within-stratum ranks (NaN rows dropped together)
    Z=np.zeros(Y.shape,np.float32); W=np.zeros(Y.shape[:3],np.float32); so,_=A.sol(n,A.LAT,A.LON)
    for c in range(14):
        b=(so[c]//3).astype(int)*100+ymi
        for l in range(3):
            ok=np.isfinite(Y[c,:,l]).all(-1)&(np.arange(n)>=H0)
            for u in np.unique(b[ok]):
                s=np.flatnonzero(ok&(b==u)); 
                if len(s)<30: continue
                Z[c,s,l]=(rankdata(Y[c,s,l],axis=0)-(len(s)+1)/2)/len(s)*np.sqrt(12); W[c,s,l]=1
    return Z,W
def momentos(Z,W):  # [week,c,l,v,v]
    M=np.zeros((NW,14,3,Z.shape[-1],Z.shape[-1])); N=np.zeros((NW,14,3))
    for w in range(NW): s=wk==w; x=Z[:,s].astype(np.float64); M[w]=np.einsum('chli,chlj->clij',x,x); N[w]=W[:,s].sum(1)
    return M,N
def corr(M,N,w,cs):  # bootstrap rows w[B,NW] -> correlation matrices [B,l,v,v], cities equal weight
    S=np.tensordot(w,M[:,cs],1)/np.maximum(np.tensordot(w,N[:,cs],1),1)[...,None,None]; S=S.mean(1); d=np.sqrt(np.einsum('...ii->...i',S)); return S/(d[...,:,None]*d[...,None,:])
def parcial(C):  # partial corr of variable 0 with each j given all others; and multiple R of 0 on all
    Pm=np.linalg.inv(C+1e-9*np.eye(C.shape[-1])); dg=np.einsum('...ii->...i',Pm); return -Pm[...,0,1:]/np.sqrt(dg[...,:1]*dg[...,1:]),np.sqrt(np.clip(1-1/(dg[...,0]*C[...,0,0]),0,1))
if __name__=='__main__':
    w=pesos(NW,1000,3); R={}
    for base in('v3_visto','agn_fora'):
        P=np.load(f'{A.AQUI}/base/{base}.npy'); e=o[...,None]-P; X=np.load(f'{P1}/_x_{base}.npy'); Y=np.concatenate([np.abs(e)[...,None],X],-1); Z,Wt=ranks(Y); M,N=momentos(Z,Wt); np.savez(f'{P1}/_mom_{base}.npz',M=M,N=N); R[base]={}
        if base=='v3_visto':
            Xp=np.stack([A.permuta_dias(X,s) for s in(0,)],0)[0]; Zp,Wp=ranks(np.concatenate([np.abs(e)[...,None],Xp],-1)); Mp,Np=momentos(Zp,Wp)
        for gn,cs in(('BR',BR),('OUT',OUT)):
            C=corr(M,N,w,cs); pc,mr=parcial(C); r={}; print(f'\n{base} {gn}: rank correlation with |e| inside strata (leads 1,2,3; 95 % weekly interval for the mean of leads) | partial given all the others | share of cities same sign'); cc=np.stack([corr(M,N,w[:1],[c])[0,:,0,1:] for c in cs])
            for j,q in enumerate(NOMES):
                a=C[:,:,0,j+1]; m=a.mean(1); pm=pc[...,j].mean(1); r[q]=dict(by_lead=a[0].round(3).tolist(),mean=pt(m),partial=pt(pm),partial_by_lead=pc[0,:,j].round(3).tolist(),cities_same_sign=round(float((np.sign(cc[:,:,j].mean(1))==np.sign(m[0])).mean()),2)); print(f"  {q:10}",a[0].round(3),r[q]['mean'],'| partial',r[q]['partial'],pc[0,:,j].round(3),'|',r[q]['cities_same_sign'])
            r['multiple_R']=dict(by_lead=mr[0].round(3).tolist(),mean=pt(mr.mean(1))); print('  multiple R of all candidates',r['multiple_R'])
            # small sets: best subsets by multiple R (greedy)
            C0=C[0].mean(0); esc=[]; 
            while len(esc)<6:
                f=lambda S:np.sqrt(max(0,C0[0,S]@np.linalg.solve(C0[np.ix_(S,S)],C0[S,0]))); b=max((j for j in range(1,nq+1) if j not in esc),key=lambda j:f(esc+[j])); esc.append(b); print('   +',NOMES[b-1],round(float(f(esc)),4)); r.setdefault('greedy',[]).append([NOMES[b-1],round(float(f(esc)),4)])
            if base=='v3_visto': Cp=corr(Mp,Np,w,cs); r['control_max_abs']=round(float(np.abs(Cp[0,:,0,1:].mean(0)).max()),4); r['control']=dict(zip(NOMES,Cp[0,:,0,1:].mean(0).round(3).tolist())); r['control_R']=round(float(parcial(Cp)[1][0].mean()),4); print('  control (days permuted):',r['control'],'R',r['control_R'])
            K=[]; 
            for l in range(3):
                ks=[]
                for c in cs:
                    so,_=A.sol(n,A.LAT[[c]],A.LON[[c]]); b=(so[0]//3).astype(int)*100+ymi; x=e[c,:,l]; ok=np.isfinite(x)&(np.arange(n)>=H0); sd=np.zeros(b.max()+1); mu=np.zeros(b.max()+1)
                    for u in np.unique(b[ok]): z=x[ok&(b==u)]; mu[u]=z.mean(); sd[u]=z.std()
                    z=(x[ok]-mu[b[ok]])/np.maximum(sd[b[ok]],.05); ks.append(float((z**4).mean()/(z**2).mean()**2))
                K.append(np.mean(ks))
            be=[0.5*np.sqrt(max(np.log(k/3),0)) for k in K]; rg=np.random.default_rng(0); g=rg.normal(size=400000); s=rg.normal(size=400000); mx=[float(np.corrcoef(rankdata(s),rankdata(np.abs(g)*np.exp(b*s)))[0,1]) for b in be]; r['kurtosis']=np.round(K,2).tolist(); r['beta_max']=np.round(be,3).tolist(); r['max_rank_corr']=np.round(mx,3).tolist(); print('  kurtosis',r['kurtosis'],'beta_max',r['beta_max'],'largest possible rank correlation',r['max_rank_corr']); R[base][gn]=r
    json.dump(R,open(P1+'/parciais.json','w'),indent=1)
