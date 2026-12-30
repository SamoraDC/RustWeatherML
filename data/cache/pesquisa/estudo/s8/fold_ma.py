"""master-apprentice at held-out regions. usage: fold_ma.py var seed label folds [key=value ...] ; writes the forecasts of year 2 and one line per fold"""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import dados_ma as D,ma2 as ma,numpy as np,torch,time,ast
var,sem,rot,fs=sys.argv[1],int(sys.argv[2]),sys.argv[3],[int(c) for c in sys.argv[4]]; kw={a.split('=')[0]:ast.literal_eval(a.split('=')[1]) for a in sys.argv[5:]}; t0=time.time(); Z,Y,M,U,ey,N,_,_=D.carrega(var); F,cel=D.folds(U); g=torch.device('cuda'); Z,Y,M=(torch.from_numpy(a).to(g) for a in(Z,Y,M)); print(f'dados {time.time()-t0:.0f}s',tuple(Z.shape),flush=True); a2=D.A0//24
P=np.full((*Y.shape,2),np.nan,np.float32)
for k in fs:
    t=time.time(); tr,te=(torch.from_numpy(i).to(g) for i in F[k]); m=ma.treina(Z[tr][:,:D.LIM],Y[tr][:,:D.LIM],M[tr][:,:D.LIM],sem=sem,**kw)
    with torch.no_grad():
        for i in te.split(32): a,s=m(Z[i],Y[i],M[i]); P[i.cpu().numpy()]=torch.stack([a,s],-1).cpu().numpy()
    q=M[te][:,a2:]>0; y=Y[te][:,a2:][q]; p=torch.from_numpy(P[F[k][1]][:,a2:]).to(g)[q]; ref=y.abs().mean()*ey; e=(y-p[:,0]).abs().mean()*ey; ok=(y-p[:,0]).abs()<1.2816*p[:,1]; tx=ma.math.log(2)/ma.math.exp(m.ltx.item()) if m.p else 0; print(f"{var} s{sem} {rot} regiao {k}: filtro {ref:.4f} mestre-aprendiz {e:.4f} ({100*(1-e/ref):+.2f}%) cobertura80 {100*ok.float().mean():.1f} meia-vida {tx:.0f}d kappa {ma.math.exp(m.lka.item()):.2f} | {sum(v.numel() for v in m.parameters())} numeros {time.time()-t:.0f}s",flush=True); torch.save({'est':m.state_dict(),'kw':kw},f's8/m_{var}_{rot}_s{sem}_k{k}.pt')
np.savez_compressed(f's8/p_{var}_{rot}_s{sem}.npz',P=P[:,a2:],Y=(Y*ey).cpu().numpy()[:,a2:],M=M.cpu().numpy()[:,a2:].astype(bool),U=U,cel=cel,ey=ey); print(f'total {time.time()-t0:.0f}s, memoria GPU {torch.cuda.max_memory_allocated()/1e9:.1f} GB')
