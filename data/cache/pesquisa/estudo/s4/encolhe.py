"""How much of the pool correction (trees fitted at 0-6 h) survives at 1-3 days, and a first look at the blend with v3. In-sample look, one seed: for insight only."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')); import arnes as A,piscina as Q,numpy as np
br=sys.argv[1] if len(sys.argv)>1 else 'UP_s1'; y=A.carrega(chaves=['obs'])['obs'][...,0][...,None]; a=A.hora(2025,2,1); h=np.arange(y.shape[1]); te=(h>=a)[None,:,None]; an=np.load('s4/filtro_p618+lead.npy'); up=np.load(f's4/{br}.npy'); v3=np.load('base/v3_visto.npy'); c=up-an; r=y-an
for l in range(3):
    k=[]
    for g,_ in Q.FORA: o=[i for i in range(14) if i not in g]; m=te[...,0]&np.isfinite(r[...,l])&np.isfinite(c[...,l]); mo=m[o]; x,z=c[o][...,l][mo],r[o][...,l][mo]; k.append(float((x*z).sum()/(x*x).sum()))
    print('dia',l+1,'fator otimo por grupo deixado fora',np.round(k,2),'dp da correcao',np.nanstd(np.where(te[...,0],c[...,l],np.nan)).round(3))
pe=lambda Z:np.where(te,np.abs(y-Z),np.nan); print('v3',np.nanmean(pe(v3),(0,1)).round(4),np.nanmean(pe(v3)[:4],(0,1)).round(4))
for kk in((1,1,1),(1,.8,.6),(.9,.7,.5)): Z=an+c*np.array(kk); print(kk,'MAE',np.nanmean(pe(Z),(0,1)).round(4),'Brasil',np.nanmean(pe(Z)[:4],(0,1)).round(4))
for w in(.3,.5): Z=w*(an+c*np.array([1,.8,.6]))+(1-w)*v3; g=A.ganho(pe(v3),pe(Z)); b=A.ganho(pe(v3),pe(Z),cid=range(4)); print('mistura com v3, peso',w,'MAE',np.nanmean(pe(Z),(0,1)).round(4),f"ganho sobre v3 {g['ganho']:+.2f}% {g['ic95']} Brasil {b['ganho']:+.2f}% {b['ic95']}")
