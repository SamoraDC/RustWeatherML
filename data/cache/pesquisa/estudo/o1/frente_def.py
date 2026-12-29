"""Cold-front passage defined from station observations (written before any forecast was scored).
hour tau is a passage when all four hold ("beyond normal" = minus the mean of the same hour over the 14 previous days):
 A  3 h temperature change T(tau)-T(tau-3) beyond normal <= -3 C                       (sharp air-mass change, not the evening cooling)
 B  mean wind of tau..tau+2 blows from 112.5-247.5 deg and its southerly component is >= 2 m/s larger than at tau-5..tau-3 (Simmonds et al. 2012 use the same 2 m/s)
 C  6 h pressure change P(tau+3)-P(tau-3) beyond normal >= +1 hPa                       (METAR pressure comes in whole hPa; the tide is removed by the normal)
 D  the 24 h after are >= 2 C colder than the 24 h before (tau..tau+23 against tau-27..tau-4): excludes storm outflow and sea breeze, which recover
FI = min(A/3, B/2, C/1, D/2) >= 1. Passage hour = largest 1 h fall beyond normal among tau-2..tau at the hour of largest 3 h fall; passages at least 24 h apart."""
import sys; sys.path[:0]=['/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo','/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/o1']
from comum import *
def adiante(x,k): y=np.full_like(x,np.nan); y[:,:-k if k else None]=x[:,k:]; return y
def med(L,mi): return A.media_nan(L,mi)
def direcao(u,v): return np.degrees(np.arctan2(-u,-v))%360
def indice(T,u,v,p,Tp=None):
    """[c,n] each; Tp = series used for criterion D (models: one lead further, so that it is known at issue time)"""
    an=lambda x:x-mm(x); Tp=T if Tp is None else Tp; dT3=an(T-A.atras(T,3)); dT1=an(T-A.atras(T,1)); ua=med([adiante(u,i) for i in range(3)],2); va=med([adiante(v,i) for i in range(3)],2); vb=med([A.atras(v,i) for i in(3,4,5)],2); d=direcao(ua,va); B=np.where((d>=112.5)&(d<=247.5),(va-vb)/2,np.where(np.isfinite(d),np.minimum((va-vb)/2,0.),np.nan))
    C=an(adiante(p,3)-A.atras(p,3)); De=med([adiante(Tp,i) for i in range(24)],14)-med([A.atras(Tp,i) for i in range(4,28)],14); f=np.stack([-dT3/3,B,C,-De/2]); return np.min(f,0).astype(np.float32),dT3.astype(np.float32),dT1.astype(np.float32),f.astype(np.float32)
def eventos(FI,dT3,dT1,lim=1.,sep=24):
    """list of passage hours per city"""
    L=[]
    for c in range(FI.shape[0]):
        k=np.flatnonzero(np.nan_to_num(FI[c],nan=-9)>=lim); E=[]
        for i in k[np.argsort(dT3[c,k])]:
            if all(abs(i-q)>=sep for q in E): E.append(int(i))
        h=[]
        for i in sorted(E): w=dT1[c,i-2:i+1]; h.append(i-2+int(np.nanargmin(np.where(np.isfinite(w),w,9))) if np.isfinite(w).any() else i)
        L.append(np.array(h,int))
    return L
def indice_agora(T,u,v,p,alt=None):
    """one-sided index at hour j, only data <= j (observed neighbours and own station at issue time)"""
    an=lambda x:x-mm(x); dT3=an(T-A.atras(T,3)); va=med([v,A.atras(v,1)],1); ua=med([u,A.atras(u,1)],1); vb=med([A.atras(v,i) for i in(4,5,6)],1); d=direcao(ua,va); B=np.where((d>=112.5)&(d<=247.5),(va-vb)/2,np.minimum((va-vb)/2,0.)); C=an(p-A.atras(p,3)); f=np.stack([-dT3/3,B,np.where(np.isfinite(C),C,9)]); return np.min(f,0).astype(np.float32),dT3.astype(np.float32),(va-vb).astype(np.float32),C.astype(np.float32)
def maxw(x,a,b):
    """max of x over hours t+a..t+b"""
    L=np.stack([adiante(x,i) if i>=0 else A.atras(x,-i) for i in range(a,b+1)]); return np.where(np.isfinite(L).any(0),np.nanmax(np.where(np.isfinite(L),L,-99),0),np.nan).astype(np.float32)
def minw(x,a,b): return -maxw(-x,a,b)
def verdade(D):
    o=D['obs'][:4]; u,v=uv(o[...,2],o[...,3]); FI,dT3,dT1,f=indice(o[...,0],u,v,o[...,5]); return FI,dT3,dT1,f,eventos(FI,dT3,dT1)
def modelo(D,m=2,lead=0):
    """ICON day-1 series through the same definition (criterion D from the day-2 series)"""
    T=D['T'][:4,:,lead,m]; u,v=uv(D['I_ws'][:4,:,lead,0]/3.6,D['I_wd'][:4,:,lead,0]); FI,dT3,dT1,f=indice(T,u,v,D['I_pres'][:4,:,lead,0],D['T'][:4,:,min(lead+1,2),m]); return FI,dT3,dT1,f,eventos(FI,dT3,dT1)
if __name__=='__main__':
    D=dados(); FI,dT3,dT1,f,E=verdade(D); d0=dt.datetime(2024,2,1); print('passagens por cidade em 24 meses:',{A.CID[c]:len(E[c]) for c in range(4)},'| horas com estado desconhecido (%)',(100*np.isnan(FI).mean(1)).round(1))
    m=np.array([(d0+dt.timedelta(hours=int(h))).month for c in range(4) for h in E[c]]); print('por mes',{k:int((m==k).sum()) for k in range(1,13)}); hl=np.array([(h-3)%24 for c in range(4) for h in E[c]]); print('por hora local (blocos de 3 h)',np.bincount(hl//3,minlength=8))
    print('so com cada criterio retirado (contagem SP):',{n:len(eventos(np.min(np.delete(f,i,0),0),dT3,dT1)[0]) for i,n in enumerate('ABCD')})
    Fm,a,b,g,Em=modelo(D); print('ICON dia 1, mesmos limites:',{A.CID[c]:len(Em[c]) for c in range(4)}); 
    for c in range(4):
        dif=np.array([Em[c][np.argmin(abs(Em[c]-h))]-h for h in E[c]]) if len(Em[c]) else np.array([]); print(A.CID[c],'acertos ate 12 h',int((abs(dif)<=12).sum()),'de',len(E[c]),'| erro de hora mediano',np.median(dif[abs(dif)<=12]) if len(dif) else None,'| erro absoluto medio',abs(dif[abs(dif)<=12]).mean().round(2) if len(dif) else None)
    for a_,b_ in((0,2),(0,3),(0,1),(2,1)): x=[int(E[b_][np.argmin(abs(E[b_]-h))]-h) for h in E[a_]]; x=np.array(x); s=abs(x)<=24; print(f'{A.CID[a_]} -> {A.CID[b_]}: pares ate 24 h {s.sum()} de {len(x)}, atraso mediano {np.median(x[s])} h, quartis {np.percentile(x[s],[25,75])}')
