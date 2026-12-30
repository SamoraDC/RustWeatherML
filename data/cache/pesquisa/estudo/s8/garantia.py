"""Guaranteed advantage (formal/Formal/Exact.lean, certifiedGain): daily gains, no assumption about weather or dependence, valid at every time. Exact integers in hundredths of a degree. usage: garantia.py"""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')); import arnes as A,numpy as np
from fractions import Fraction as Fr
c100=lambda x:np.where(np.isfinite(x),np.round(100*np.nan_to_num(x)),0).astype(np.int64)
def certificado(velho,novo,obs,c,cid=slice(None)):
    """[city,hour,lead] -> list of (days, sum of gains, guaranteed total) in units of c hundredths"""
    ok=np.isfinite(velho)&np.isfinite(novo)&np.isfinite(obs); v,n,o=(c100(x)[cid] for x in(velho,novo,obs)); ok=ok[cid]; D=v.shape[1]//24; S=V=Fr(0); L=[]
    for d in range(D):
        s=slice(24*d,24*d+24); m=ok[:,s]; q=int(m.sum())
        if q:
            g=Fr(int((np.abs(v[:,s]-o[:,s])-np.abs(n[:,s]-o[:,s]))[m].sum()),q); a=Fr(int(np.abs(v[:,s]-n[:,s])[m].sum()),q); x=g/max(Fr(c),a); S+=x; V+=x*x
        L.append((d+1,S,S-2*(3+Fr(1931471808,10**10)*V)))
    return L
if __name__=='__main__':
    y=np.load('s5/cid_temp.npz')['y'][...,None]; a=A.hora(2025,2,1); y=np.broadcast_to(y,(14,y.shape[1],3))[:,a:]; v3=np.load('base/v3_visto.npy')[:,a:]; m=np.mean([np.load(f's8/cid_temp_base_s{s}.npz')['m'] for s in(1,2)],0)[:,a:]; arv=np.load('s4/UP_enc.npy')[:,a:]; fil=np.load('s5/cid_temp.npz')['an'][:,a:]
    for nome,p,q in(('arvores -> novo',arv,m),('v3 -> media do novo com v3',v3,.5*m+.5*v3),('v3 -> novo',v3,m),('filtro -> novo',fil,m)):
        for c in(50,): L=certificado(p,q,y,c); T,S,G=L[-1]; po=next((d for d,_,g in L if g>0),None); print(f"{nome:28} c={c/100} C: ganho medio {float(S)/T*c/100*1000:.1f} mil C, garantido (95 %) {float(G)/T*c/100*1000:+.1f}; ganho em % {100*float(S)/T*c/100/np.nanmean(np.abs(p-y)):.2f}, garantido {100*float(G)/T*c/100/np.nanmean(np.abs(p-y)):+.2f}; garantia positiva desde o dia {po} de {T}")
