"""H-P3 candidates: quantities known at issue that may predict the SIZE of the error. List and definitions fixed before looking at any error-size result.
Row (hour h, lead index l) is issued at h-24(l+1). fc = model forecast + that model's own shrunk same-hour error known at issue (agn.memoria, half-life 12 d), as in the anchor."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/p1')
from comum import *
import agn
NOMES=['spread','jump','growth','dt3','dt24','cloud','cloud_dis','wind','cape','own3','own20','timing','spread24']
def rmq(x,k):  # mean square of the last k hours (same lead), NaN aware
    ok=np.isfinite(x); s=np.cumsum(np.where(ok,x*x,0),1,dtype=np.float64); n=np.cumsum(ok,1); s=np.concatenate([np.zeros_like(s[:,:1]),s],1); n=np.concatenate([np.zeros_like(n[:,:1]),n],1); i=np.arange(x.shape[1]); lo=np.maximum(i-k+1,0); q=n[:,i+1]-n[:,lo]; return np.where(q>=max(1,k//2),(s[:,i+1]-s[:,lo])/np.maximum(q,1),np.nan)
def cand(D):
    T=D['T']; nc,n,nl,nm=T.shape; o=D['obs'][...,0]; em=o[...,None]-T[:,:,0]; F=[]; ln=lambda x,a:np.log(np.maximum(x,a)).astype(np.float32)
    d=limpa(T[:,:,:2]-T[:,:,1:3]); J=np.sqrt(np.nanmean(d**2,-1)); J1,J2=J[:,:,0],J[:,:,1]; s=lambda x:np.sqrt(rmq(x,6)); gr=np.log((A.atras(np.zeros_like(J1),0)+s(J2)+.2)/(A.atras(s(J1),24)+.2))  # valid at h: pair at ages 2|3 now over the same pair at ages 1|2 a day earlier
    # row lead 1 needs J2 one day AHEAD of h (issued at the same time): shift by -24 is legal only because age 2 at h+24 is issued at h-24
    gA=np.full_like(gr,np.nan); gA[:,:-24]=gr[:,24:]; G=[gA,gr,A.atras(gr,24)]; Jl=[J1,J2,A.atras(J2,24)]
    for l in range(nl):
        k=24*(l+1); bm=np.stack([np.stack([agn.memoria(em[c,:,m],k,12.)[0] for c in range(nc)]) for m in range(nm)],-1); fc=T[:,:,l]+bm; an=np.nanmean(fc,-1); sp=np.nanstd(fc,-1,ddof=1); f3=np.nanstd(fc-A.atras(fc,3),-1,ddof=1); ae=np.abs(o-D['BASE'][:,:,l,0]); ic_,gc=D['I_cloud'][:,:,l,0],D['G_cloud'][:,:,l,0]
        own=lambda hl:np.stack([agn.memoria(ae[c],k,hl)[0] for c in range(nc)])
        F.append(np.stack([ln(sp,.1),ln(Jl[l],.05),G[l],np.sqrt(np.abs(an-A.atras(an,3))),np.sqrt(np.abs(an-A.atras(an,24))),(ic_+gc)/200,np.abs(ic_-gc)/100,np.log1p(D['I_ws'][:,:,l,0]/3.6),np.log1p(D['G_cape'][:,:,l,0]/50),ln(own(3.),.1),ln(own(20.),.1),ln(f3,.05),ln(np.sqrt(rmq(sp,24)),.1)],-1).astype(np.float32))
    return np.stack(F,2),NOMES
def dados(base='v3_visto'):
    D=A.carrega(chaves=['T','obs','I_cloud','G_cloud','I_ws','G_cape']); D['BASE']=np.load(f'{A.AQUI}/base/{base}.npy')[...,None]; return D
if __name__=='__main__':
    for b in('v3_visto','agn_fora'):
        D=dados(b); X,N=cand(D); print(b,X.shape,'finite share',dict(zip(N,np.isfinite(X[:,A.hora(2025,2,1):]).mean((0,1,2)).round(3).tolist())),flush=True); np.save(f'{P1}/_x_{b}.npy',X)
        if b=='v3_visto': print('causal:',A.testa_causal(cand,D),A.testa_causal(cand,D,t0=12001,semente=1),flush=True)
