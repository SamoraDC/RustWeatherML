"""Shared pieces of the predictability angle (H-P1..3). Definitions fixed on 2026-12-24 before any result of this angle was seen.
F[c,h,k,m]: forecast valid at hour h, k = 0 (stitched 0-6 h), 1,2,3 (T), 4..7 (TL) days old; nominal age 24k + 0..5 h.
Slow bias: same-hour mean of days 8..37 before the valid day (30 days, at least 15), the SAME window for every k, so it is known at issue for all ages 0-7 d and adds the same estimation error to every age.
Regional nests: the 'seamless' products of T/TL switch to a regional model at some cities while Z_T is always the global one; those (city,model) pairs are not the same model at every age and are left out of run-to-run differences:
  HRRR (NY,LA), HRDPS/RDPS (NY,LA), ICON-EU/D2 (London,Berlin,Oslo), ARPEGE-Europe/AROME (London,Berlin,Oslo), MSM (Tokyo,Shanghai)."""
import sys,os; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo')
import arnes as A,numpy as np,json,warnings; warnings.simplefilter('ignore')
P1=A.AQUI+'/p1'; ND=731; BR=[0,1,2,3]; OUT=list(range(4,14)); M=A.M7; CURTO=['IFS','GFS','ICON','GEM','JMA','ARPEGE','AIFS']
NINHO=np.zeros((14,7),bool); NINHO[[4,5],1]=NINHO[[4,5],3]=True; NINHO[np.ix_([6,7,8],[2,5])]=True; NINHO[[9,10],4]=True
def tudo():
    D=A.carrega(chaves=['T','TL','obs','Z_T']); F=np.concatenate([D['Z_T'][:14,:,None,:],D['T'],D['TL']],2).astype(np.float32); return F,D['obs'][...,0]
def dias(x): return x[:,:ND*24].reshape(x.shape[0],ND,24,*x.shape[2:])
def lenta(x,a=8,b=37,minimo=15):
    """x[c,h,...] -> same-hour mean of days a..b before (NaN if fewer than `minimo`)"""
    y=dias(x); ok=np.isfinite(y); s=np.cumsum(np.where(ok,y,0),1,dtype=np.float64); n=np.cumsum(ok,1); z=np.zeros_like(s[:,:1]); s=np.concatenate([z,s],1); n=np.concatenate([np.zeros_like(n[:,:1]),n],1)
    j=np.arange(ND); hi=np.clip(j-a+1,0,ND); lo=np.clip(j-b,0,ND); q=n[:,hi]-n[:,lo]; m=np.where(q>=minimo,(s[:,hi]-s[:,lo])/np.maximum(q,1),np.nan); return m.reshape(x.shape[0],ND*24,*x.shape[2:]).astype(np.float32)
def limpa(x): return x-lenta(x)
MES=np.array([(np.datetime64('2024-02-01')+np.timedelta64(i,'D')).astype(object).month for i in range(ND)])
def verao(c):  # local summer half-year, per day
    s=np.isin(MES,[10,11,12,1,2,3]); return s if A.LAT[c]<0 else ~s
def semanas(sq,ok,w=7):
    """sq,ok [c,h,...] -> weekly sums and counts [c,week,...]"""
    nw=ND//w; f=lambda x:x[:,:nw*w*24].reshape(x.shape[0],nw,w*24,*x.shape[2:]).sum(2,dtype=np.float64); return f(np.where(ok,sq,0)),f(ok)
def pesos(nw,B=2000,s=1): r=np.random.default_rng(s); return np.concatenate([np.ones((1,nw)),r.multinomial(nw,np.ones(nw)/nw,B).astype(float)])  # row 0 = the data
ic=lambda x:[round(float(v),3) for v in np.nanpercentile(x[1:],[2.5,97.5])]
def pt(x,d=3): return dict(v=round(float(x[0]),d),ic=ic(x))
# ---- the law dE/dt=(S+alpha E)(1-E/Einf)=g+aE-bE^2 with g=S, a=alpha-S/Einf, b=alpha/Einf
def lei(t,E0,al,S,Ei):
    """analytic solution, broadcasting; alpha=0 gives the saturating exponential"""
    ka=al+S/Ei; u=(S+al*E0)/(1-E0/Ei)*np.exp(ka*t); return (u-S)/(al+u/Ei)
