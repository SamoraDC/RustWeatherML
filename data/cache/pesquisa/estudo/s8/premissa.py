"""Premise test for a from-scratch model. The filter assumes stations differ only LINEARLY in fixed regressors. If stations also differ in a non-linear way that persists,
a station-specific ridge on random non-linear features fitted on year 1 (Feb 2024-Jan 2025) must improve year 2 at the same station, on top of (a) the filter and (b) the best GLOBAL non-linear correction learned from other regions.
Pool rows, 0-6 h, temperature, 541 stations. y = observation - filter forecast (already out of sample in time)."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,piscina as Q,numpy as np,torch,time,json
t0=time.time(); d=f'{A.R}/linhas_pool/explora_pool_temp_p3/'; N=json.load(open(d+'nomes.json')); y,s,h=(np.load(d+k+'.npy') for k in('y','s','h')); X=np.load(d+'X.npy'); J=Q.info(); a0=A.hora(2025,2,1); ano1=h<a0-A.EMBARGO; ano2=h>=a0
fora={'lead','models','n_mem'}; ix=[i for i,n in enumerate(N) if n not in fora]; X=X[:,ix]; me,dp=np.nanmean(X[ano1][::5],0),np.nanstd(X[ano1][::5],0)+1e-6; X=np.nan_to_num(np.clip((X-me)/dp,-4,4)).astype(np.float32)
cel=np.floor((J['lat']+90)/8).astype(int)*100+np.floor((J['lon']+180)/8).astype(int); u,inv=np.unique(cel,return_inverse=True); fold=(np.random.default_rng(20261225).permutation(len(u))%5)[inv]
g=torch.device('cuda'); torch.manual_seed(0); K=384; k=X.shape[1]; W=torch.zeros(k,K,device=g)
for j in range(K): W[torch.randperm(k)[:3],j]=torch.randn(3,device=g)
b=torch.rand(K,device=g)*3-1.5; p=K+k+1
def fi(i): x=torch.from_numpy(X[i]).to(g); return torch.cat([torch.ones(len(x),1,device=g),x,torch.tanh(x@W+b)],1)
U=np.unique(s); G1=torch.zeros(len(U),p,p,device='cpu'); c1=torch.zeros(len(U),p); L1=[np.flatnonzero(ano1&(s==q)) for q in U]; L2=[np.flatnonzero(ano2&(s==q)) for q in U]
for j,i in enumerate(L1): f=fi(i); G1[j]=(f.T@f).cpu(); c1[j]=(f.T@torch.from_numpy(y[i]).to(g)).cpu()
print('equacoes por estacao',f'{time.time()-t0:.0f}s',flush=True)
res={}; ident=torch.eye(p,device=g)
lams=[3e2,1e3,3e3,1e4]; soma={('filtro',):[]}; est=[]
for kf in range(5):
    perto=np.zeros(len(J['lat']),bool)
    for i in np.flatnonzero((fold==kf)&J['usa']): perto|=Q.km(J['lat'][i],J['lon'][i],J['lat'],J['lon'])<150
    tr=np.array([not perto[q] and fold[q]!=kf for q in U]); G=G1[tr].sum(0).to(g); c=c1[tr].sum(0).to(g); b0=torch.linalg.solve(G+3e3*ident,c)
    for j in np.flatnonzero(fold[U]==kf):
        if len(L1[j])<800 or len(L2[j])<800: continue
        f2=fi(L2[j]); y2=torch.from_numpy(y[L2[j]]).to(g); r=[y2.abs().mean(),(y2-f2@b0).abs().mean()]; Gj=G1[j].to(g); cj=c1[j].to(g)-Gj@b0
        # linear-only station correction (const + raw inputs) and full non-linear one
        ml=torch.zeros(p,device=g); ml[:k+1]=1
        for lam in lams:
            r.append((y2-f2@(b0+torch.linalg.solve(Gj+lam*ident,cj))).abs().mean())
        for lam in lams:
            q=k+1; dl=torch.linalg.solve(Gj[:q,:q]+lam*torch.eye(q,device=g),cj[:q]); r.append((y2-f2@b0-f2[:,:q]@dl).abs().mean())
        est.append([int(U[j])]+[float(v) for v in torch.stack(r)])
E=np.array(est); M=E[:,1:]; nomes=['filtro','global nao linear']+[f'+estacao nao linear lam={l:g}' for l in lams]+[f'+estacao linear lam={l:g}' for l in lams]; cl=cel[E[:,0].astype(int)]; rng=np.random.default_rng(0); cs=np.unique(cl)
def ic(a,b_):
    z=100*(1-M[:,b_]/M[:,a]); B=[np.concatenate([z[cl==c] for c in rng.choice(cs,len(cs))]).mean() for _ in range(500)]; return f'{z.mean():+.2f}% [{np.percentile(B,2.5):+.2f};{np.percentile(B,97.5):+.2f}] melhora em {100*(z>0).mean():.0f}% das {len(z)} estacoes'
print('MAE medio',dict(zip(nomes,M.mean(0).round(4))))
for j,n in enumerate(nomes[1:],1): print(f'{n:34s} contra filtro {ic(0,j)} | contra global {ic(1,j) if j>1 else ""}')
np.save('s8/premissa.npy',E); print(f'{time.time()-t0:.0f}s  memoria GPU {torch.cuda.max_memory_allocated()/1e9:.1f} GB')
