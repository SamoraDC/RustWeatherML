"""Robustness to an upstream change: one model gets +1 C from run date d0 on (lead l shifts from valid hour d0+24*(l+1)). 7 models x 2 dates, no retraining inside the block (trees of the walk-forward block, 3 seeds).
Excess MAE = |error with shift| - |error without|, mean of 14 cities, by days since the first shifted valid day. Recovered = first day after which the 5-day mean excess stays below 0.02 C."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/l1')
from comum import *
MODO=sys.argv[1] if len(sys.argv)>1 else 'salto'  # 'salto' = +1 C; 'falta' = the model stops arriving (its physics fields too)
import online,lightgbm as lgb; from a3_online import peritos,H0,NOMES
BL=[2,4]; T3,TA=tabela('v3'),tabela('agn'); y=T3[3]; nc,n,nl=T3[2].shape
def modelos(v):
    X,N,b,_=T3 if v=='v3' else TA; h,c,base=linhas(nc,n,nl,(y-b).reshape(-1)); M={}
    for ib in BL:
        for s in(1,2,3):
            f=f'{AQ}/arr/m_{v}_b{ib}_s{s}.txt'
            if not os.path.exists(f): m=A.treina(X.reshape(-1,X.shape[-1]),(y-b).reshape(-1),base&(h<B[ib][0]-A.EMBARGO),dict(seed=s),500); m.save_model(f)
            M[ib,s]=lgb.Booster(model_file=f)
    return M
M3,MA=modelos('v3'),modelos('agn'); NT=6
def preve(M,X,b,ib):
    a,e=B[ib]; return b[:,a:e]+np.mean([M[ib,s].predict(X[:,a:e].reshape(-1,X.shape[-1]),num_threads=NT) for s in(1,2,3)],0).reshape(nc,e-a,nl)
v0,g0=np.load(f'{EST}/base/v3_visto.npy'),np.load(f'{EST}/base/agn_visto.npy')
for ib in BL: a,e=B[ib]; print('reproduces base: max diff',np.abs(preve(M3,T3[0],T3[2],ib)-v0[:,a:e]).max(),np.abs(preve(MA,TA[0],TA[2],ib)-g0[:,a:e]).max(),flush=True)
D=A.carrega(chaves=CH); redes=all(os.path.exists(f'{AQ}/arr/rede_real_{v}_s{s}_b{ib}.pt') for v in('v3','agn') for s in(1,2,3) for ib in BL)
if redes:
    import torch
    def rede(v,X,N,b,ib):
        a,e=B[ib]; Z=X[:,a:e].reshape(-1,X.shape[-1]); um=None; O=[]
        if 'city' in N: um=np.eye(nc,dtype=np.float32)[np.repeat(np.arange(nc),(e-a)*nl)]; Z=np.delete(Z,N.index('city'),1)
        for s in(1,2,3):
            m=torch.load(f'{AQ}/arr/rede_real_{v}_s{s}_b{ib}.pt',weights_only=False,map_location='cpu'); q=np.clip((Z-m['me'])/m['dp'],-5,5); fl=np.isnan(q[:,m['falta']]).astype(np.float32); q=np.concatenate([np.nan_to_num(q,nan=0.),fl]+([um] if um is not None else []),1).astype(np.float32); w=[m['sd'][k].numpy() for k in m['sd']]; si=lambda x:x/(1+np.exp(-x)); O.append((si(si(q@w[0].T+w[1])@w[2].T+w[3])@w[4].T+w[5])[:,0]*m['sy'])
        return b[:,a:e]+np.mean(O,0).reshape(nc,e-a,nl)
def tudo(X3,b3,Xa,ba,ib,compl=None):
    """all methods in block ib; compl = (v3, agn) forecasts for the other hours"""
    a,e=B[ib]; P3,Pa=v0.copy(),g0.copy(); P3[:,a:e]=preve(M3,X3,b3,ib); Pa[:,a:e]=preve(MA,Xa,ba,ib); E,_=peritos(P3,Pa,((None,None,b3,None),(Xa,TA[1],ba,y))); R={'media':b3,'ancora':ba,'v3':P3,'agn':Pa,'v3+agn':.5*(P3+Pa)}
    for k,z in online.VAR.items(): R[k]=online.agrega(E,y[...,0].astype(np.float64),H0,*z)[0]
    if redes: r3,ra=rede('v3',X3,T3[1],b3,ib),rede('agn',Xa,TA[1],ba,ib); q=np.full_like(v0,np.nan); q[:,a:e]=.5*(r3+ra); R['redes']=q; R['arvores+redes']=.5*q+.5*R['v3+agn']
    return {k:x[:,a:e] for k,x in R.items()}
ex={}; pico={}
for ib in BL:
    a,e=B[ib]; d0=a+5*24; ref=tudo(T3[0],T3[2],TA[0],TA[2],ib); yy=y[:,a:e].astype(np.float64)
    for m in range(7):
        t=time.time(); D2=dict(D); T=D['T'].copy()
        for l in range(nl):
            i=d0+24*(l+1)
            if MODO=='salto': T[:,i:,l,m]+=1.
            else:
                T[:,i:,l,m]=np.nan
                for q in [q for q in D if q.startswith({1:'G_',2:'I_'}.get(m,'-'))]:
                    if l==0: D2[q]=D[q].copy()
                    D2[q][:,i:,l]=np.nan
        D2['T']=T; X3,_,b3=A.tabela_v3(D2); Xa,_,ba,_=agn.atributos(D2,A.LAT,A.LON); Q=tudo(X3.astype(np.float32),b3,Xa.astype(np.float32),ba,ib)
        for k in Q:
            dif=np.abs(yy-Q[k])-np.abs(yy-ref[k]); 
            for l in range(nl): s=5*24+24*(l+1); z=dif[:,s:s+52*24,l]; z=np.nanmean(z[:,:z.shape[1]//24*24].reshape(nc,-1,24),(0,2)); ex.setdefault(k,[]).append((ib,m,l,np.pad(z,(0,52-len(z)),constant_values=np.nan)))
        print('block',ib,'model',A.M7[m],{k:round(float(np.mean([x[3][:5].mean() for x in ex[k] if x[0]==ib and x[1]==m])),3) for k in Q},f'{time.time()-t:.0f}s',flush=True)
R={}
for k,L in ex.items():
    Z=np.array([x[3] for x in L]); lead=np.array([x[2] for x in L]); r=dict(dias_1_3=[round(float(np.nanmean(Z[lead==l,:3])),3) for l in range(nl)])
    for l in range(nl):
        z=np.nanmean(Z[lead==l],0); mm=np.array([np.nanmean(z[i:i+5]) for i in range(len(z)-4)]); al=np.flatnonzero(mm>=.02); r[f'recupera_dias_lead{l+1}']=int(al[-1]+1) if len(al) else 0
    r['excesso_total_C_dia']=round(float(np.nansum(np.nanmean(Z,0))),2); r['pior_modelo']=A.M7[int(np.argmax([np.nanmean(Z[[x[1]==m for x in L],:10]) for m in range(7)]))]; r['por_modelo_C']={A.M7[m]:round(float(np.nanmean(Z[[x[1]==m for x in L],:])),3) for m in range(7)}; r['curva_5d']=[round(float(np.nanmean(Z[:,i:i+5])),3) for i in range(0,50,5)]; R[k]=r; print(f'{k:14}',r)
A.registra('HL2_'+('salto_1C' if MODO=='salto' else 'modelo_ausente'),tipo='H-L2 robustez',resumo={k:{q:r[q] for q in r if q!='curva_5d'} for k,r in R.items()}); json.dump(R,open(f'{AQ}/{MODO}.json','w'),indent=1)
