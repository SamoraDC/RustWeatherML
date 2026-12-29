# dados sinteticos com resposta conhecida: recupera b0/S0? ganha do prior e do ajuste so local? intervalo calibrado? sem vazamento?
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')); import kalman as K,numpy as np,time
rng=np.random.default_rng(3); S,H,p=120,24*300,8; X=rng.normal(size=(S,H,p)).astype(np.float32); X[...,0]=1
for i in(1,2,3): X[:,:,i]=np.cumsum(rng.normal(size=(S,H)),1)*.0+np.sin(np.arange(H)*2*np.pi/24*i)[None]
b0=np.array([.5,.3,-.2,.1,.4,0,0,.2]); C=rng.normal(size=(p,p))*.25; S0=C@C.T+np.eye(p)*.02; d=rng.multivariate_normal(np.zeros(p),S0,S); phi=.74; n=np.zeros((S,H)); eta=rng.normal(size=(S,H))*np.sqrt(1-phi**2)*1.2
for h in range(1,H): n[:,h]=phi*n[:,h-1]+eta[:,h]
sinal=np.einsum('shp,sp->sh',X,b0+d); e=(sinal+n).astype(np.float32); e[rng.random(e.shape)<.1]=np.nan; t=time.time()
pr=K.prior(X[:80],e[:80]); print(f'prior {time.time()-t:.1f}s unidades',pr['unidades'],'| b0 erro max',np.abs(pr['b0']-b0).max().round(3),'(dp esperado ~',np.sqrt(np.diag(S0).max()/80).round(3),') | S0 correlacao',np.corrcoef(pr['S0'].ravel(),S0.ravel())[0,1].round(3),'| R0',round(pr['R0'],2),'verdade 1.44'); t=time.time()
o,sd,rv=K.filtra(X[80:],e[80:],pr,24,meia=1e6); print(f'filtro {time.time()-t:.1f}s'); er=sinal[80:]-o
for a,b in((0,24),(24*3,24*4),(24*10,24*12),(24*60,24*90),(24*250,24*300)): print(f'dias {a//24:3}-{b//24:3}: erro do sinal {np.sqrt((er[:,a:b]**2).mean()):.3f} | dp previsto {np.sqrt((sd[:,a:b]**2).mean()):.3f} | so prior {np.sqrt(((sinal[80:]-X[80:]@pr["b0"])[:,a:b]**2).mean()):.3f}')
e2=e[80:].copy(); e2[:,4000:]=99; o2,_,_=K.filtra(X[80:],e2,pr,24,meia=1e6); assert np.array_equal(o[:,:4024],o2[:,:4024]); assert not np.array_equal(o[:,4024:4100],o2[:,4024:4100]); print('sem vazamento: muda so a partir de t0+24 h')
