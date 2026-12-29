"""Ablations at held-out regions. usage: ablacoes.py var seed linear|grande|duas|meia"""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import dados_ma as D,ma2 as ma,numpy as np,torch,time,math
A=D.A; var,sem,modo=sys.argv[1],int(sys.argv[2]),sys.argv[3]; t0=time.time(); Z,Y,M,U,ey,N,_,_=D.carrega(var); F,cel=D.folds(U); g=torch.device('cuda'); Z,Y,M=(torch.from_numpy(a).to(g) for a in(Z,Y,M)); a2=D.A0//24; L=D.LIM; P={}
def poe(k,i,p): P.setdefault(k,np.full((*Y.shape,2),np.nan,np.float32))[i.cpu().numpy()]=torch.stack(p,-1).cpu().numpy()
class Linear(ma.MA):
    def tronco(s,z): f,ph,sg=super().tronco(z); return f,s.lin(z)[...,1:],sg
def memoria(ph,w,r,meia,atraso=2):
    """closed-form apprentice on frozen directions: returns mean and variance share"""
    v=torch.ones_like(w[...,0]); return ma.Memoria.apply(ph,w,r,torch.tensor(math.log(math.log(2)/meia),device=ph.device),v,atraso,None)
for k in range(5):
    tr,te=(torch.from_numpy(i).to(g) for i in F[k])
    if modo in('linear','grande'):
        if modo=='linear': ma.MA_,orig=ma.MA,ma.MA; ma.MA=Linear
        m=ma.treina(Z[tr][:,:L],Y[tr][:,:L],M[tr][:,:L],sem=sem,**(dict(passos=600) if modo=='linear' else dict(passos=1800,p=0,H=256)))
        if modo=='linear': ma.MA=orig
        with torch.no_grad(): [poe(modo,i,m(Z[i],Y[i],M[i])) for i in te.split(32)]
    elif modo=='meia':
        e=torch.load(f's8/m_{var}_base_s{sem}_k{k}.pt'); m=ma.MA(Z.shape[-1]).to(g); m.load_state_dict(e['est']); m.eval()
        with torch.no_grad():
            for h in(90,270,540): m.ltx.fill_(math.log(math.log(2)/h)); [poe(f'meia{h}',i,m(Z[i],Y[i],M[i])) for i in te.split(32)]
    else:
        e=torch.load(f's8/m_{var}_sem_aprendiz_s{sem}_k{k}.pt'); m=ma.MA(Z.shape[-1],p=0).to(g); m.load_state_dict(e['est']); m.eval()
        def corpo(z): h=torch.nn.functional.silu(m.c1(z)); h=h+torch.nn.functional.silu(m.c2(h)); f,_,s=m.tronco(z); return f,torch.cat([h,torch.ones_like(h[...,:1])],-1),s
        with torch.no_grad():
            # sufficient statistics of every training station in year 1 (weights 1/sigma^2), then empirical Bayes for the station prior
            C=[]; B=[]
            for i in tr.split(32): f,h,s=corpo(Z[i][:,:L]); w=M[i][:,:L]/s**2; hw=(h*w[...,None]).flatten(1,2); C.append(hw.mT@h.flatten(1,2)); B.append((hw.mT@((Y[i][:,:L]-f)*M[i][:,:L]).flatten(1,2)[...,None])[...,0])
            C,B=torch.cat(C).double(),torch.cat(B).double(); q=C.shape[-1]; I=torch.eye(q,device=g,dtype=torch.float64); melhor=None
            for ka in(.05,.1,.2,.4):
                S0=I*1e-2
                for _ in range(60): V=torch.linalg.inv(torch.linalg.inv(S0+1e-9*I)+ka*C); d=(V@(ka*B)[...,None])[...,0]; S0=(d.mT@d)/len(d)+V.mean(0)
                R=torch.linalg.cholesky(S0+1e-9*I).float()
                for h_ in(90,155,270,540):
                    n=den=0.
                    for i in tr[::4].split(32): f,h,s=corpo(Z[i][:,:L]); u,_=memoria(h@R,ka*M[i][:,:L]/s**2,(Y[i][:,:L]-f)*M[i][:,:L],h_); x=((Y[i][:,:L]-f-u).abs()*M[i][:,:L])[:,60:]; n+=x.sum(); den+=M[i][:,60:L].sum()
                    v=float(n/den)
                    if melhor is None or v<melhor[0]: melhor=(v,ka,h_,R)
            _,ka,h_,R=melhor; print('duas etapas: escolhidos no treino kappa',ka,'meia-vida',h_,flush=True)
            for i in te.split(32): f,h,s=corpo(Z[i]); u,v=memoria(h@R,ka*M[i]/s**2,(Y[i]-f)*M[i],h_); poe(modo,i,(f+u,s*torch.sqrt(1+v)))
    print(var,sem,modo,k,f'{time.time()-t0:.0f}s',flush=True)
b=np.load(f's8/p_{var}_base_s{sem}.npz'); s0=np.load(f's8/p_{var}_sem_aprendiz_s{sem}.npz')['P'][...,0]; y,mk=b['Y']/ey,b['M']; W=y.shape[1]//7
def cmp(n,p,q):
    ea,eb=np.abs(y-p),np.abs(y-q); ok=mk&np.isfinite(ea)&np.isfinite(eb); f=lambda e:np.where(ok,e,0.)[:,:W*7].reshape(len(e),W,-1).sum(2); r=A.ganho_pool(f(ea),f(eb),cel); print(f"{n}: MAE {ea[ok].mean()*ey:.4f} -> {eb[ok].mean()*ey:.4f} {r['ganho']:+.2f}% {r['ic']} p={r['p']:.4f} melhor em {100*r['melhoram']:.0f}%"); A.registra(f's8_abl_{var}_s{sem}_{n}',**r)
for n,p in P.items(): cmp(n+' -> completo',p[:,a2:,:,0],b['P'][...,0]); cmp('sem aprendiz -> '+n,s0,p[:,a2:,:,0])
np.savez_compressed(f's8/abl_{var}_{modo}_s{sem}.npz',**{n:p[:,a2:] for n,p in P.items()}); print(f'total {time.time()-t0:.0f}s GPU {torch.cuda.max_memory_allocated()/1e9:.1f} GB')
