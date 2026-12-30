"""(e) the strict negative control: the sign of each station-day is drawn at random (scale and shape of the errors stay, every mean disappears). The model must NOT gain; a gain would mean a leak. usage: controle_sinal.py var seed"""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import dados_ma as D,ma2 as ma,numpy as np,torch,time
A=D.A; var,sem=sys.argv[1],int(sys.argv[2]); t0=time.time(); Z,Y,M,U,ey,N,_,_=D.carrega(var); F,cel=D.folds(U); g=torch.device('cuda'); Y=Y*np.random.default_rng(sem+100).choice(np.float32([-1,1]),size=(*Y.shape[:2],1)); Z,Y,M=(torch.from_numpy(a).to(g) for a in(Z,Y,M)); a2=D.A0//24; L=D.LIM; P=np.full(Y.shape,np.nan,np.float32)
for k in range(5):
    tr,te=(torch.from_numpy(i).to(g) for i in F[k]); m=ma.treina(Z[tr][:,:L],Y[tr][:,:L],M[tr][:,:L],sem=sem,passos=600)
    with torch.no_grad():
        for i in te.split(32): P[i.cpu().numpy()]=m(Z[i],Y[i],M[i])[0].cpu().numpy()
    print(k,f'{time.time()-t0:.0f}s kappa {m.lka.exp().item():.3f}',flush=True)
y=Y.cpu().numpy()[:,a2:]; mk=M.cpu().numpy()[:,a2:]>0; p=P[:,a2:]; W=y.shape[1]//7; ok=mk&np.isfinite(p); f=lambda e:np.where(ok,e,0.)[:,:W*7].reshape(len(e),W,-1).sum(2); r=A.ganho_pool(f(np.abs(y)),f(np.abs(y-p)),cel); print(f"(e) sinal sorteado: zero -> modelo {r['ganho']:+.3f}% {r['ic']} p={r['p']:.4f}"); A.registra(f's8_controle_{var}_sinal',**r)
