import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,piscina as Q,numpy as np
J=Q.info(); F=[dict(np.load(f's5/motor_f{k}.npz')) for k in range(5)]; S={k:np.concatenate([f[k] for f in F]) for k in F[0]}; red=J['rede'][S['ix']]; ns=S['ws__cru'].shape[1]; B=np.random.default_rng(0).integers(0,ns,(1000,ns)); w=np.stack([np.bincount(b,minlength=ns) for b in B],1)
for v in('dew','ws','gust','dir','pres'):
    for nome,m in(('todas',np.ones(len(red),bool)),('INMET',red=='inmet'),('aeroportos',red!='inmet')):
        m=m&(S[v+'__cru_n'].sum(1)>1500)
        if m.sum()<8: continue
        t=lambda n:(S[f'{v}__{n}'][m]/np.maximum(S[f'{v}__{n}_n'][m].sum(1,keepdims=True),1)); me={n:t(n).sum(1) for n in('cru','mem','fil')}
        def g(a,b): x,y=t(a).sum(0),t(b).sum(0); d=100*(1-(y@w)/(x@w)); return f"{100*(1-y.sum()/x.sum()):+.1f}% [{np.percentile(d,2.5):+.1f};{np.percentile(d,97.5):+.1f}] est+ {100*np.mean(me[b]<me[a]):.0f}%"
        z=S[f'{v}__z2'][m].sum(1)/S[f'{v}__z2_n'][m].sum(1) if v!='dir' else np.array([np.nan]); print(f"{v:5}{nome:11}{m.sum():4d} MAE cru {me['cru'].mean():.3f} mem {me['mem'].mean():.3f} filtro {me['fil'].mean():.3f} | filtro x mem {g('mem','fil')} | filtro x cru {g('cru','fil')} | z2 {np.median(z):.2f}"); A.registra(f's5_motor_{v}_{nome}',tipo='H-V1',mae={n:float(x.mean()) for n,x in me.items()},fil_x_mem=g('mem','fil'),estacoes=int(m.sum()))
