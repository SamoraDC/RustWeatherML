"""H-P3 part 2 (decides): out-of-sample scale model. ln s = station x solar hour (2 harmonics) + season (global and per station, 1 harmonic) + lead [baseline] + standardised candidates, fitted by exponential-likelihood GLM (convex; s = expected |error|), ridge 30.
Walk-forward: six 2-month test blocks 2025-02..2026-01, training from 2024-08-08 to 7 days before each block, 1 hour in 3. Scores: rank correlation of s with |e| per city and lead (whole test year), CRPS and 80 % interval score with the quantiles of e/s of the training side per lead.
Small sets are chosen greedily on the first three blocks (CRPS) and judged on the last three. Kill rule of H-P3: gain in rank correlation < 0.03. Control: candidates with days permuted inside city and month (3 draws). Upper bound: LightGBM gamma regression with the same inputs, 3 seeds."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/p1')
from comum import *
from scipy.stats import rankdata
import cand
NQ=cand.NOMES; o=np.load(A.R+'/explora/obs.npy',mmap_mode='r')[...,0]; n=ND*24; so,es=A.sol(n,A.LAT,A.LON); w=2*np.pi; Bt=A.blocos(); H0=A.hora(2024,8,8); H1=Bt[0][0]; hh=np.arange(n); QL=np.concatenate([A.QS,[.1,.9]])
def base_x(estacao=True):
    L=[np.ones((14,n))]+[f(k*w*so/24) for k in(1,2) for f in(np.sin,np.cos)]; S=[f(w*es) for f in(np.sin,np.cos)]; G=L[1:]+S+[a*b for a in L[1:3] for b in S]; X=[]
    if estacao:
        for c in range(14): d=(np.arange(14)==c)[:,None]*1.; X+=[d*x for x in L+S]
    X=np.stack([np.broadcast_to(x,(14,n)) for x in G+X],-1).astype(np.float32); X=np.repeat(X[:,:,None],3,2); le=np.zeros((14,n,3,6),np.float32); le[:,:,1,0]=le[:,:,2,1]=1; le[:,:,1,2:4]=X[:,:,1,:2]; le[:,:,2,4:6]=X[:,:,2,:2]; return np.concatenate([X,le],-1)
def glm(X,a,lam=30.,it=12):
    X=np.concatenate([np.ones((len(X),1),np.float32),X],1); b=np.zeros(X.shape[1]); b[0]=np.log(a.mean()); R_=np.eye(len(b))*lam; R_[0,0]=0
    for _ in range(it):
        e=np.clip(X@b,-4,4); r=a*np.exp(-e); g=X.T@(1-r)+R_@b; Hs=(X*r[:,None]).T@X+R_; s=np.linalg.solve(Hs,g); b-=s
        if np.abs(s).max()<1e-4: break
    return b
def passeia(Xb,Xc,e,teste=Bt,treino_c=None,lam=30.):
    """returns s [c,h,l] and quantiles of e/s per block applied: Q[c,h,l,21]"""
    s=np.full(e.shape,np.nan,np.float32); Q=np.full((*e.shape,len(QL)),np.nan,np.float32); ae=np.abs(e); ok=np.isfinite(e)&(True if Xc is None else np.isfinite(Xc).all(-1)); cc=np.ones(14,bool) if treino_c is None else np.isin(np.arange(14),treino_c); coefs=[]
    for a,b in teste:
        tr=ok&((hh>=H0)&(hh<a-A.EMBARGO)&(hh%3==0))[None,:,None]&cc[:,None,None]; te=ok&((hh>=a)&(hh<b))[None,:,None]; F=Xb[tr]; T_=Xb[te]
        if Xc is not None: mu,sd=Xc[tr].mean(0),Xc[tr].std(0)+1e-6; F=np.concatenate([F,(Xc[tr]-mu)/sd],1); T_=np.concatenate([T_,np.clip((Xc[te]-mu)/sd,-4,4)],1)
        be=glm(F,ae[tr],lam); coefs.append(be[-Xc.shape[-1]:].round(4).tolist() if Xc is not None else None); st=np.exp(np.clip(be[0]+T_@be[1:],-4,4)); s[te]=st; z=e[tr]/np.exp(np.clip(be[0]+F@be[1:],-4,4)); lt=np.broadcast_to(np.arange(3),e.shape); qz=np.stack([np.quantile(z[lt[tr]==l],QL) for l in range(3)]); Q[te]=qz[lt[te]]*st[:,None]
    return s,Q,coefs
def notas(e,s,Q): # CRPS (pinball), interval score, coverage flag per row
    return A.pinball(e,Q[...,:19]),A.intervalo(e,Q[...,19],Q[...,20]),np.where(np.isfinite(s),((e>=Q[...,19])&(e<=Q[...,20]))*1.,np.nan)
wk=hh//168; NW=wk.max()+1; WB=np.random.default_rng(4).multinomial(52,np.ones(52)/52,1000)
def rc(e,s,cs,h0=None,h1=None):
    """per-week moments of ranks -> bootstrap of the mean over cities and leads of the Spearman correlation. returns [1+B]"""
    m=(hh>=(h0 or H1))&(hh<(h1 or n)); ws=np.unique(wk[m]); r=np.random.default_rng(4); W=np.concatenate([np.ones((1,len(ws))),r.multinomial(len(ws),np.ones(len(ws))/len(ws),1000)]); out=[]
    for c in cs:
        for l in range(3):
            ok=m&np.isfinite(e[c,:,l]+s[c,:,l]); x=rankdata(np.abs(e[c,ok,l])); y=rankdata(s[c,ok,l]); x=(x-x.mean())/x.std(); y=(y-y.mean())/y.std(); k=np.searchsorted(ws,wk[ok]); f=lambda v:W@np.bincount(k,v,len(ws)); N=f(np.ones(len(x))); mx,my=f(x)/N,f(y)/N; out.append((f(x*y)/N-mx*my)/np.sqrt((f(x*x)/N-mx**2)*(f(y*y)/N-my**2)))
    return np.mean(out,0)
def compara(nome,e,ref,mod,h0=None,h1=None,reg=True,extra=None):
    m=np.ones(n,bool); m[:h0 or H1]=False; m[(h1 or n):]=False; ms=lambda x:np.where(m[None,:,None],x,np.nan)[:,H1:]; a,b=notas(e,*ref),notas(e,*mod); r={}
    for gn,cs in(('BR',BR),('OUT',OUT)):
        g=rc(e,mod[0],cs,h0,h1)-rc(e,ref[0],cs,h0,h1); q=A.ganho(ms(a[0]),ms(b[0]),cs); i=A.ganho(ms(a[1]),ms(b[1]),cs); t=[A.ganho(ms(a[1])[:,:,[l]],ms(b[1])[:,:,[l]],cs)['ganho'] for l in range(3)]
        r[gn]=dict(rank_ref=round(float(rc(e,ref[0],cs,h0,h1)[0]),4),rank_gain=pt(g,4),crps=[q['ganho'],q['ic95']],interval=[i['ganho'],i['ic95']],blocks=i['blocos_melhoram'],cities=i['cidades_melhoram'],interval_by_lead=t,cover=round(float(np.nanmean(ms(b[2])[cs])),3),crps_abs=[q['perda_a'],q['perda_b']],by_city=i['por_cidade'])
        print(f"{nome:26}{gn:4} rank {r[gn]['rank_ref']:.3f} {r[gn]['rank_gain']['v']:+.4f} {r[gn]['rank_gain']['ic']} | CRPS {q['ganho']:+.2f}% {q['ic95']} | interval {i['ganho']:+.2f}% {i['ic95']} leads {t} blocks {i['blocos_melhoram']} cities {i['cidades_melhoram']} | cover {r[gn]['cover']}",flush=True)
    if reg: A.registra('p1_escala_'+nome,tipo='H-P3',**{g:dict(rank_gain=v['rank_gain'],crps=v['crps'],interval=v['interval']) for g,v in r.items()},**(extra or {}))
    return r
if __name__=='__main__':
    R={}; e=o[...,None]-np.load(A.AQUI+'/base/v3_visto.npy'); X=np.load(P1+'/_x_v3_visto.npy'); Xb=base_x(); B0=passeia(Xb,None,e)[:2]; J=lambda *q:[NQ.index(x) for x in q]
    allq=list(range(len(NQ))); f=lambda ix:passeia(Xb,X[...,ix],e)
    s,Q,co=f(allq); R['coef_all']=dict(names=NQ,by_block=co); R['all']=compara('all 13',e,B0,(s,Q)); s,Q,_=f([i for i in allq if NQ[i] not in('own3','own20')]); R['all_no_own']=compara('all but own error size',e,B0,(s,Q))
    for i in allq: s,Q,_=f([i]); R['only_'+NQ[i]]=compara('only '+NQ[i],e,B0,(s,Q))
    # greedy on blocks 1-3, verdict on blocks 4-6
    hm=Bt[3][0]; cr=lambda s,Q:np.nanmean(np.nanmean(notas(e,s,Q)[0][:,H1:hm],(1,2))); esc=[]; hist=[['baseline',float(cr(*B0))]]
    while len(esc)<5:
        t=[(float(cr(*passeia(Xb,X[...,esc+[i]],e,Bt[:3])[:2])),i) for i in allq if i not in esc]; v,i=min(t); esc.append(i); hist.append([NQ[i],v]); print('greedy + ',NQ[i],round(100*(1-v/hist[0][1]),3),'% CRPS on blocks 1-3',flush=True)
    R['greedy']=hist; s,Q,co=f(allq); R['all_late']=compara('all 13, blocks 4-6',e,B0,(s,Q),hm)
    for k in(2,3,4,5): s,Q,co=f(esc[:k]); R[f'small{k}_late']=compara(f'greedy {k}, blocks 4-6',e,B0,(s,Q),hm,extra=dict(vars=[NQ[i] for i in esc[:k]])); R[f'small{k}']=compara(f'greedy {k}, whole year',e,B0,(s,Q),extra=dict(vars=[NQ[i] for i in esc[:k]],coef=co[-1]))
    np.savez(P1+'/_escala.npz',s=s,Q=Q,s0=B0[0],Q0=B0[1]); json.dump(R,open(P1+'/tamanho.json','w'),indent=1)
    for k in range(3): Xp=A.permuta_dias(X,10+k); s,Q,_=passeia(Xb,Xp,e); R[f'control{k}']=compara(f'CONTROL permuted {k}',e,B0,(s,Q))
    json.dump(R,open(P1+'/tamanho.json','w'),indent=1)
