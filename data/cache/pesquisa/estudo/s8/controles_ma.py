"""Negative controls of the new model at held-out regions. usage: controles_ma.py var seed
(b) the apprentice of each station is fed with the history of ANOTHER held-out station (same days): must give no gain over the model without apprentice
(c) target shuffled between days inside station x month (train and test): must learn nothing
(d) history of the station itself but one year older than allowed only is not testable with two years; instead: memory frozen at the end of year 1 (how much of the gain is fresh information?)"""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import dados_ma as D,ma2 as ma,numpy as np,torch,time
A=D.A; var,sem=sys.argv[1],int(sys.argv[2]); t0=time.time(); Z,Y,M,U,ey,N,_,_=D.carrega(var); F,cel=D.folds(U); g=torch.device('cuda'); Z,Y,M=(torch.from_numpy(a).to(g) for a in(Z,Y,M)); a2=D.A0//24; rng=np.random.default_rng(sem)
P={k:np.full(Y.shape,np.nan,np.float32) for k in('outra','congelada','embaralha')}
# (c) permutation of the days inside station x month, whole days together so the daily cycle stays
S,ND,H=Y.shape; Ye=Y.clone(); Me=M.clone()
for b in range(0,ND,30): p=torch.stack([torch.randperm(min(30,ND-b),device=g) for _ in range(S)]); ii=torch.arange(S,device=g)[:,None]; Ye[:,b:b+30]=Y[ii,b+p]; Me[:,b:b+30]=M[ii,b+p]
for k in range(5):
    tr,te=(torch.from_numpy(i).to(g) for i in F[k]); e=torch.load(f's8/m_{var}_base_s{sem}_k{k}.pt'); m=ma.MA(Z.shape[-1],**{q:v for q,v in e['kw'].items() if q in('H','p','queda','pesos')}).to(g); m.load_state_dict(e['est']); m.eval()
    with torch.no_grad():
        for i in te.split(32): n=len(i); d=torch.from_numpy(rng.permutation(n)).to(g); q=torch.empty_like(d); q[d]=d.roll(1); P['outra'][i.cpu().numpy()]=m(Z[i],Y[i],M[i],mem=q)[0].cpu().numpy(); Mc=M[i].clone(); Mc[:,a2:]=0; P['congelada'][i.cpu().numpy()]=m(Z[i],Y[i],Mc)[0].cpu().numpy()
    L=D.LIM; mz=ma.treina(Z[tr][:,:L],Ye[tr][:,:L],Me[tr][:,:L],sem=sem,passos=600)
    with torch.no_grad():
        for i in te.split(32): P['embaralha'][i.cpu().numpy()]=mz(Z[i],Ye[i],Me[i])[0].cpu().numpy()
    print(k,f'{time.time()-t0:.0f}s',flush=True)
np.savez_compressed(f's8/controles_{var}_s{sem}.npz',**{k:v[:,a2:] for k,v in P.items()},Ye=Ye.cpu().numpy()[:,a2:],Me=Me.cpu().numpy()[:,a2:]); z=np.load(f's8/p_{var}_base_s{sem}.npz'); s=np.load(f's8/p_{var}_sem_aprendiz_s{sem}.npz')['P'][...,0]; y,mk=z['Y']/ey,z['M']; W=y.shape[1]//7
def cmp(n,ea,eb,mk):
    ok=mk&np.isfinite(ea)&np.isfinite(eb); f=lambda e:np.where(ok,e,0.)[:,:W*7].reshape(S,W,-1).sum(2); r=A.ganho_pool(f(ea),f(eb),cel); print(f"{n}: {r['ganho']:+.2f}% {r['ic']} p={r['p']:.4f}"); A.registra(f's8_controle_{var}_{n}',**r)
e=lambda p:np.abs(y-p); cmp('sem aprendiz -> memoria propria (o ganho)',e(s),e(z['P'][...,0]),mk); cmp('(b) sem aprendiz -> memoria de OUTRA estacao',e(s),e(P['outra'][:,a2:]),mk); cmp('(d) sem aprendiz -> memoria congelada no fim do ano 1',e(s),e(P['congelada'][:,a2:]),mk); cmp('(d) memoria congelada -> memoria viva',e(P['congelada'][:,a2:]),e(z['P'][...,0]),mk)
ye=Ye.cpu().numpy()[:,a2:]; me=Me.cpu().numpy()[:,a2:]>0; cmp('(c) alvo embaralhado: zero -> modelo',np.abs(ye),np.abs(ye-P['embaralha'][:,a2:]),me); print(f'total {time.time()-t0:.0f}s')
