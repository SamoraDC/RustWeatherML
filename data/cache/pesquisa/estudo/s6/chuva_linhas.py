"""H-R2, step 1: rows for rain in 6-hour windows (00-06, 06-12, 12-18, 18-24 UTC) from 0-6 h forecasts at pool stations with hourly gauges (INMET) and, at fixed leads, for the 14 cities.
Truth: pool = gauge >= 0.2 mm in the window with >= 5 hours measured; cities = METAR rain in the window (>= 5 hours reported)."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,piscina as Q,motor as M,numpy as np,warnings; warnings.simplefilter('ignore')
W=6; NM=['ifs','gfs','icon','gem','jma','arpege','aifs']
def jan(x,f): n=x.shape[1]//W*W; return f(x[:,:n].reshape(x.shape[0],n//W,W,*x.shape[2:]),2)
def atributos(P,T2,TD2,C,ws,wd,PR,G,SR,CAPE,lat,lon,lead):
    """P[st,h,7 models] mm/h; the rest from ICON/GFS [st,h]. Returns X[st,window,k] and names. No station identity. The NEXT window is left out on purpose: in the 0-6 h series it comes from a run that already assimilated this window (leak)."""
    n=P.shape[1]; so,es=A.sol(n,lat,lon); tot=jan(np.where(np.isfinite(P),P,0),np.sum); tem=jan(np.isfinite(P),np.mean)>.6; tot=np.where(tem,tot,np.nan); m=np.nanmean(tot,-1); viz=lambda k:np.roll(m,k,1); h=jan(P,np.nanmean); r=np.radians(wd); u,v=-ws*np.sin(r),-ws*np.cos(r); c=lambda x,f=np.nanmean:jan(x,f); w=2*np.pi
    s0=jan(np.cos(so*w/24),np.nanmean),jan(np.sin(so*w/24),np.nanmean); e=jan(np.cos(es*w),np.nanmean),jan(np.sin(es*w),np.nanmean); pr=c(PR); dw=c(TD2)
    L=dict(lead=np.full(m.shape,lead,np.float32),mm=np.sqrt(m),mm_max=np.sqrt(np.nanmax(tot,-1)),mm_min=np.sqrt(np.nanmin(tot,-1)),frac=np.nanmean(np.where(np.isfinite(tot),tot>=.2,np.nan),-1),frac1=np.nanmean(np.where(np.isfinite(tot),tot>=1,np.nan),-1),frac5=np.nanmean(np.where(np.isfinite(tot),tot>=5,np.nan),-1),antes=np.sqrt(viz(1)),pico=np.sqrt(np.nanmax(np.nanmean(jan(P,lambda x,a:np.nanmax(x,a))[...,None],-1),-1)),horas=np.nanmean(jan((P>=.1).astype(float),np.mean),-1),
        cape=c(CAPE,np.nanmax),cape_m=c(CAPE),orv=dw,gap=c(T2-TD2),nuvem=c(C),rad=c(SR),pres=pr,dp=pr-np.roll(pr,4,1),u=c(u),v=c(v),raj=c(G,np.nanmax),t=c(T2),tmax=c(T2,np.nanmax),dt=c(T2)-np.roll(c(T2),4,1),hc=s0[0],hs=s0[1],ec=e[0],es=e[1],lat=np.broadcast_to(np.abs(lat)[:,None],m.shape))
    for j,k in enumerate(NM): L['mm_'+k]=np.sqrt(tot[...,j])
    for k in('orv','pres','t','nuvem'): L['dev_'+k]=L[k]-A.media_nan([A.atras(L[k],4*j) for j in range(1,15)],3)
    X=np.stack([np.asarray(a,np.float32) for a in L.values()],-1); X[:,0]=np.nan; X[:,-1]=np.nan; return X,list(L)
def memoria(y,p,k,meia=30.):
    """decaying same-window and all-window means of (rain) and (forecast share), delayed by k windows"""
    f=.5**(1/(4*meia)); S,n=y.shape; a=np.zeros((S,3)); o=np.zeros((S,n,2),np.float32)
    for t in range(n):
        if t>=k: ok=np.isfinite(y[:,t-k])&np.isfinite(p[:,t-k]); a*=f; a[ok,0]+=y[ok,t-k]; a[ok,1]+=p[ok,t-k]; a[ok,2]+=1
        o[:,t,0]=(a[:,0]-a[:,1])/(a[:,2]+20); o[:,t,1]=a[:,2]
    return o
def verdade(x,lim): ok=jan(np.isfinite(x),np.sum)>=5; s=jan(np.where(np.isfinite(x),x,0),np.sum); return np.where(ok,s>=lim,np.nan).astype(np.float32),np.where(ok,s,np.nan).astype(np.float32)
if __name__=='__main__':
    J=Q.info(); ix=np.flatnonzero(J['usa']&(J['rede']=='inmet')); Xs=[];Y=[];AM=[]
    for b in np.array_split(ix,8):
        Z,O=M.camada('explora_pool',b); TD=M.orvalho(Z['T'][...,2],Z['RH'][...,2]); g=lambda k:np.asarray(np.load(f'{A.R}/explora_pool/{k}.npy',mmap_mode='r')[b])
        X,N=atributos(g('Z_P'),Z['T'][...,2],TD,Z['C'],np.hypot(Z['U'][...,2],Z['V'][...,2]),__import__('vento').direcao(Z['U'][...,2],Z['V'][...,2]),Z['PR'][...,2],np.nanmean(Z['G'],-1),g('Z_SR')[...,0],g('Z_CAPE')[...,0],J['lat'][b],J['lon'][b],0.); y,am=verdade(O[...,8],.19); mm=memoria(y,X[...,N.index('frac')],4); Xs.append(np.concatenate([X,mm],-1)); Y.append(y); AM.append(am)
    np.savez('s6/pool.npz',X=np.concatenate(Xs),y=np.concatenate(Y),mm=np.concatenate(AM),ix=ix); N+=['mem_dif','mem_n']; D=Q.cidades_ms(); P=A.carrega(chaves=['P'])['P']; q=lambda k,l:D[k][:,:,l,0]; R=[]
    y,_=verdade(D['obs'][...,6],.5)
    for l in range(3): X,_=atributos(P[:,:,l],D['T'][:,:,l,2],q('I_dew',l),q('I_cloud',l),q('I_ws',l),q('I_wd',l),q('I_pres',l),q('I_gust',l),q('I_rad',l),q('G_cape',l),A.LAT,A.LON,l+1.); R.append(np.concatenate([X,memoria(y,X[...,4],4*(l+1))],-1))
    np.savez('s6/cid.npz',X=np.stack(R,2),y=y,nomes=np.array(N)); X=np.concatenate(Xs); print(X.shape,len(N),'chuva no pool',np.nanmean(np.concatenate(Y)).round(3),'cidades',np.nanmean(y,1).round(3),'finitos',np.isfinite(X).mean().round(3))
