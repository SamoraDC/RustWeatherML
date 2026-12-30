"""Ceiling check for the neighbours: ridge regression of the error left by raft5 on neighbour signals, hour-dependent (kernel +-3 h), hours +1..+12.
fis = the 13 physical features (pooled over the 4 cities); todas = one signal per station (73 stations, now and 3 h ago) fitted per city; _p = the same signals from another day of the month. Penalty chosen on the last 20 % of the training days."""
import sys; sys.path[:0]=['/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo','/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/o1']
from comum import *
import time
delta=int(sys.argv[1]); D=dados(viz=True); P=prepara(D,delta); XV=vizinhos(D,P,delta); n=P['n']; ti=time.time(); HM=12
cod,la,lo,al,ix=rede(); O=np.concatenate([D['OBS_vizinhos'],D['OBS_todos'][ix],D['obs'][:4]],0); aT=preenche(O[...,0]-mm(O[...,0])); aF=(P['F']-mm(P['F']))[:4]; del D
def sinais(c):
    q=aT-aF[c][None]; q=np.concatenate([np.delete(q,64+5+c,0),P['e'][[k for k in BR if k!=c]]],0); q=A.atras(q,delta); return np.nan_to_num(np.concatenate([q,q-A.atras(q,3)],0)).T.astype(np.float32)   # [n,k]
Q={'todas':[sinais(c) for c in BR]}; Q['todas_p']=[A.permuta_dias(x[None],13)[0] for x in Q['todas']]; XP=A.permuta_dias(XV,11); hj=P['so'].astype(int); w7=np.array([1,2,3,4,3,2,1.])/4
S={k:arr() for k in('fis','fis_p','todas','todas_p')}
def resolve(Xt,yt,ht,Xv,hv,lams):
    """hour-dependent ridge, returns predictions of Xv for every penalty"""
    mu,sd=Xt.mean(0),Xt.std(0)+1e-6; Xt=(Xt-mu)/sd; Xv=(Xv-mu)/sd; k=Xt.shape[1]; G=np.zeros((24,k,k)); g=np.zeros((24,k)); s0=np.zeros(24); 
    for q in range(24): i=ht==q; G[q]=Xt[i].T@Xt[i]; g[q]=Xt[i].T@yt[i]
    G=sum(w*np.roll(G,d,0) for w,d in zip(w7,range(-3,4))); g=sum(w*np.roll(g,d,0) for w,d in zip(w7,range(-3,4))); out=np.zeros((len(lams),len(Xv)),np.float32)
    for il,l in enumerate(lams):
        B=np.linalg.solve(G+l*np.eye(k)[None],g[...,None])[...,0]; out[il]=(Xv*B[hv]).sum(1)
    return out
LAM=[300.,1000.,3000.,10000.,30000.]; esc=[]
for ib,(a,b) in enumerate(BL):
    lim=a-A.EMBARGO; tb=dict(np.load(f'{AQ}/tab_d{delta}_b{ib}.npz')); corte=lim-int(.2*(lim-N0))
    for h in range(1,HM+1):
        for nome in S:
            if nome.startswith('fis'):
                X=XV if nome=='fis' else XP; tt=np.arange(N0+48,lim-h); c,t=(x.ravel() for x in np.meshgrid(BR,tt,indexing='ij')); y=P['e'][c,t+h]; ok=np.isfinite(y)&(P['j'][c,t]>=0); c,t,y=c[ok],t[ok],y[ok]; m=memoria(P,tb,c,t,np.full(len(c),h))['raft5']; y=y-m; x=np.nan_to_num(X[c,t,h-1]); x=np.concatenate([x,P['reg'][c,np.maximum(P['j'][c,t],0)]],1); hh=hj[c,t]; f=t+h<corte-A.EMBARGO; v=t>=corte
                pv=resolve(x[f],y[f],hh[f],x[v],hh[v],LAM); l=int(np.argmin([np.abs(y[v]-q).mean() for q in pv])); esc.append(l); cg,tg=(z.ravel() for z in np.meshgrid(BR,np.arange(a,min(b,n-h)),indexing='ij')); mg=memoria(P,tb,cg,tg,np.full(len(cg),h))['raft5']; xg=np.concatenate([np.nan_to_num(X[cg,tg,h-1]),P['reg'][cg,np.maximum(P['j'][cg,tg],0)]],1); S[nome][cg,tg-T0,h-1]=mg+resolve(x,y,hh,xg,hj[cg,tg],[LAM[l]])[0]
            else:
                for c in BR:
                    X=Q[nome][c]; t=np.arange(N0+48,lim-h); y=P['e'][c,t+h]; ok=np.isfinite(y)&(P['j'][c,t]>=0); t,y=t[ok],y[ok]; cc=np.full(len(t),c); m=memoria(P,tb,cc,t,np.full(len(t),h))['raft5']; y=y-m; hh=hj[c,t]; f=t+h<corte-A.EMBARGO; v=t>=corte; pv=resolve(X[t[f]],y[f],hh[f],X[t[v]],hh[v],LAM); l=int(np.argmin([np.abs(y[v]-q).mean() for q in pv])); esc.append(l); tg=np.arange(a,min(b,n-h)); mg=memoria(P,tb,np.full(len(tg),c),tg,np.full(len(tg),h))['raft5']; S[nome][c,tg-T0,h-1]=mg+resolve(X[t],y,hh,X[tg],hj[c,tg],[LAM[l]])[0]
    print('bloco',ib,f'{time.time()-ti:.0f}s',flush=True)
for k,x in S.items(): np.save(f'{AQ}/p_{k}_d{delta}.npy',x)
print('penalidades escolhidas',np.bincount(esc,minlength=5)); L={k:perdas(P,np.load(f'{AQ}/p_{k}_d{delta}.npy')) for k in('prod','raft5',*S)}
for k in S: g=compara(L['raft5'],L[k],BR,('1-3','1-6','7-12')); print(k,'contra raft5 (Brasil):',' | '.join(f'{f}: {curto(q)}' for f,q in g.items()),g['1-6']['por_cidade'],flush=True); A.registra(f'o1_teto_{k}_vs_raft5_d{delta}',tipo='H-O1',**{'h'+f:[q['ganho'],*q['ic95'],q['cidades_melhoram'],q['blocos_melhoram']] for f,q in g.items()})
