"""72-hour issue paths: local day D at lead 1, D+1 at lead 2, D+2 at lead 3 (all issued about 24 h before day D starts). Local day = fixed offset round(lon/15) h.
Template library = whole 72-h paths of standardised residuals z=r/s from the training range (all cities with complete nights), picked by season position (+-45 days, hemisphere-shifted)."""
from medidas import *
OFF=np.round(A.LON/15).astype(int); ND=A.hora(2026,2,1)//24; NOBS=dict(minimo=22,sjc=17)
F=base('v3_visto'); OB=np.load(f'{A.R}/explora/obs.npy')[...,0]; n=OB.shape[1]; cel=celulas(); so,es=A.sol(n,A.LAT,A.LON); est=estacao(); r=OB[...,None]-F
def dias(x):
    """[city,hour,...] -> [city,local day,24,...]; NaN where the day leaves the record"""
    y=np.full((14,ND,24)+x.shape[2:],np.nan,np.float32)
    for c in range(14):
        for D in range(ND):
            i=24*D-OFF[c]
            if i>=0 and i+24<=n: y[c,D]=x[c,i:i+24]
    return y
def caminho(xd):
    """[city,day,24,lead] -> [city,D,72] path starting on day D"""
    y=np.full((14,ND,72),np.nan,np.float32)
    for l in range(3): y[:,:ND-l,24*l:24*l+24]=xd[:,l:,:,l]
    return y
CELP=np.concatenate([dias(cel.astype(np.float32))[:,300]]*3,1).astype(int)       # solar block of each path hour (depends on the city only)
LEADP=np.repeat(np.arange(3),24); ESP=dias(es)[:,:,12]%1
YP=caminho(np.repeat(dias(OB)[...,None],3,3)); FP=caminho(dias(F)); RP=YP-FP
def bloco(a):
    """scale paths, z paths, z table, training-day mask for the block that starts at hour a"""
    s=np.load(f'{DIR}/sfull_{a}.npy'); sp=caminho(dias(s)); z=RP/sp; tr=a-A.EMBARGO; tm=np.zeros(F.shape,bool); tm[:,H0:tr]=True; tm&=np.isfinite(r)&np.isfinite(s); Q=tabela(r/s,tm,cel)
    D=np.arange(ND); fim=24*(D+3)-OFF[:,None]; ini=24*D-OFF[:,None]; return s,sp,z,Q,(ini>=H0)&(fim<=tr)
def alvos(a,b):
    """issue paths whose first day starts inside the block"""
    ini=24*np.arange(ND)-OFF[:,None]; return (ini>=a)&(ini<b)&(ini+24<=FIM)
def biblioteca(z,treino):
    ok=treino&np.isfinite(z).all(2); c,D=np.nonzero(ok); return z[c,D],ESP[c,D],c,D
def sorteia(lib,e,N,rng,janela_d=45):
    d=np.abs((lib[1]-e+.5)%1-.5)*365.25; i=np.flatnonzero(d<=janela_d); i=i if len(i)>=N else np.argsort(d)[:max(N,200)]; return rng.choice(i,N,replace=len(i)<N)
def postos(Z,Q,c):
    """Schaake: member ranks of the template mapped on the calibrated table. Z[N,72]"""
    N=len(Z); p=(np.argsort(np.argsort(Z,0),0)+.5)/N; out=np.empty_like(Z)
    for t in range(72): out[:,t]=np.interp(p[:,t],PS,Q[LEADP[t],CELP[c,t]])
    return out
def em_horas(x,c,D):
    """put daily losses on an hourly axis so that A.ganho can bootstrap whole weeks: x[k,...] for rows (c,D)"""
    y=np.full((14,FIM-T0+24*4,)+x.shape[1:],np.nan,np.float64); i=24*D-OFF[c]-T0; y[c,i]=x; return y
