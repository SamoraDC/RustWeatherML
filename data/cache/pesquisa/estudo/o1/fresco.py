"""Part 4: value of fresher observations. The program runs every K hours (at 0,K,2K.. UTC); somebody reads the page at any hour u and looks j hours ahead, so the run is u-r hours old. Base forecast fixed (day-1), only the observation update changes."""
import sys; sys.path[:0]=['/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo','/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/o1']
from comum import *
D=dados(); KS=[1,2,3,6,12]; R={}; FJ={'1-3':(1,3),'1-6':(1,6),'7-12':(7,12),'1-12':(1,12)}
for arm in('prod','arv'):
    for dl in [int(x) for x in sys.argv[1].split(",")]:
        P=prepara(D,dl); n=P['n']; F=[f'{AQ}/p_{arm}_s{s}_d{dl}.npy' for s in(1,2,3)] if arm=='arv' else [f'{AQ}/p_{arm}_d{dl}.npy']
        if not all(map(os.path.exists,F)): print('falta',F[0]); continue
        pr=np.mean([np.load(f) for f in F],0); L=perdas(P,pr,passo=1); m=n-T0; u=np.arange(24,m-24); Q={}
        for K in KS:
            r=((u+T0)//K)*K-T0; x=np.full((14,m,12),np.nan,np.float32)
            for j in range(1,13): x[:,u,j-1]=L[:,r,(u-r)+j-1]
            Q[K]=x
        ok=np.all([np.isfinite(x) for x in Q.values()],0); Q={K:np.where(ok,x,np.nan) for K,x in Q.items()}
        for nome,cs in(('todas',None),('Brasil',BR)):
            c=list(range(14)) if cs is None else cs; print(f'{arm} atraso {dl} {nome}: MAE quando se olha j h a frente (rodada a cada K h)'); 
            for K in KS: print(f'   K={K:2}',{f:round(float(np.nanmean(np.nanmean(Q[K][c][...,a-1:b].reshape(len(c),-1),1))),4) for f,(a,b) in FJ.items()},'por j',np.nanmean(np.nanmean(Q[K][c],1),0)[[0,1,2,3,5,8,11]].round(3))
            for K in KS[1:]:
                g={f:A.ganho(Q[K][...,a-1:b],Q[1][...,a-1:b],cid=cs) for f,(a,b) in FJ.items()}; R[f'{arm}_d{dl}_{nome}_K{K}']=g; print(f'   de hora em hora contra a cada {K} h:',' | '.join(f'{f}: {curto(q)}' for f,q in g.items())); A.registra(f'o1_agenda_1h_vs_{K}h_{arm}_d{dl}_{nome}',tipo='H-O1',**{'j'+f:[q['ganho'],*q['ic95']] for f,q in g.items()})
json.dump(R,open(f'{AQ}/res_fresco_d{sys.argv[1]}.json','w'),default=float)
