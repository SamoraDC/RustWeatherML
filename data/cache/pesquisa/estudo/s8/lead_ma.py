"""The master knows the lead (H-M6, H-M7). Rows: pool stations at 0-6 h (506 stations far from every city) + cities at days 1-3 (their own fixed-lead past, 3-hourly, random phase). Extra input: lead (0, .5, 1, 1.5).
usage: lead_ma.py var seed fora|visto label [key=value ...]    fora = the city and its group are out of training; visto = the 14 cities are in training"""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import dados_ma as D,ma2 as ma,numpy as np,torch,time,ast,math
A,Q=D.A,D.Q
def treina(F,k,passos=600,lr=2e-3,sem=0,**kw):
    """F = list of sources: dict(Z,Y,M [seq,phase?,day,slot,...], lote, atraso, lead). One step = one batch of every source; every row weighs the same."""
    g_=F[0]['Z'].device; torch.manual_seed(sem); g=torch.Generator(device=g_).manual_seed(sem); r=ma.MA(k,**kw).to(g_); em=ma.MA(k,**kw).to(g_); em.load_state_dict(r.state_dict()); em.eval(); esp=('ltx','lka'); op=torch.optim.AdamW([dict(params=[q for n,q in r.named_parameters() if n not in esp],weight_decay=1e-2),dict(params=[q for n,q in r.named_parameters() if n in esp],weight_decay=0.)],lr)
    dorme=ma.Espera(g_)
    for it in range(passos):
        a=lr*min(1,(it+1)/50)*.5*(1+math.cos(math.pi*it/passos)); [q.__setitem__('lr',a) for q in op.param_groups]; op.zero_grad(); N=0; Ls=[]
        for f in F:
            n=f['lote']; Dn=f['Y'].shape[-2]; i=torch.randint(0,f['Z'].shape[0],(n,),generator=g,device=g_); ini=torch.randint(0,int(Dn*.8),(n,),generator=g,device=g_)*(torch.rand(n,generator=g,device=g_)<.5)
            if f['Z'].dim()==5: j=torch.randint(0,f['Z'].shape[1],(n,),generator=g,device=g_); z,y,m=f['Z'][i,j],f['Y'][i,j],f['M'][i,j]
            else: z,y,m=f['Z'][i],f['Y'][i],f['M'][i]
            z=torch.cat([z,torch.full_like(z[...,:1],f['lead'])],-1); u,s=r(z,y,m,ini,atraso=f['atraso']); p=m*(torch.arange(Dn,device=g_)[None]>=ini[:,None])[...,None]; Ls.append((ma.crps(u,s,y)*p).sum()); N=N+p.sum()
        (sum(Ls)/N).backward(); torch.nn.utils.clip_grad_norm_(r.parameters(),1.); op.step()
        with torch.no_grad(): torch._foreach_lerp_(list(em.parameters()),list(r.parameters()),1-min(.995,(1+it)/(10+it)))
        dorme()
    return em
if __name__=='__main__':
    var,sem,modo,rot=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4]; kw={a.split('=')[0]:ast.literal_eval(a.split('=')[1]) for a in sys.argv[5:]}; t0=time.time(); g=torch.device('cuda'); PRE=os.environ.get('PRE')=='1'
    Z,Y,M,U,ey,N,(me,dp),_=D.carrega(var); lo=Q.longe(list(range(14)),Q.info())[U]; i=torch.from_numpy(np.flatnonzero(lo)); Zt,Yt,Mt=(torch.from_numpy(a)[i].to(g) for a in(Z,Y,M)); del Z,Y,M
    C=np.load(f's5/cid_{var}.npz'); nc=list(C['nomes']); X=C['X'][...,[nc.index(n) for n in N]]; X=np.nan_to_num(np.clip((X-me)/dp,-5,5)).astype(np.float32); an,esc,y=C['an'],C['esc'],C['y']; T=X.shape[1]; nd=T//24; r=(y[...,None]-an)/esc/ey; ok=np.isfinite(r); r=np.nan_to_num(r).astype(np.float32); k=X.shape[-1]+1; P=np.full((*an.shape,2),np.nan,np.float32)
    # [city,phase,day,slot,k] per lead, kept on the card once
    f3=lambda a,l:torch.from_numpy(np.stack([a[:,p::3][...,l,:] if a.ndim==4 else a[:,p::3][...,l] for p in range(3)],1).reshape(14,3,nd,8,*([a.shape[-1]] if a.ndim==4 else []))).to(g); Zc=[f3(X,l) for l in range(3)]; Yc=[f3(r,l) for l in range(3)]; Mc=[f3(ok.astype(np.float32),l) for l in range(3)]; print(f'{len(i)} estacoes, {k} entradas, dados {time.time()-t0:.0f}s GPU {torch.cuda.memory_allocated()/1e9:.1f} GB',flush=True)
    grupos=Q.FORA if modo=='fora' else [(list(range(14)),set())]
    for a,b in(A.blocos((2024,10,1),(2025,2,1),4) if PRE else A.blocos(meses=4)):
        L=(a-A.EMBARGO)//24
        for G,fora in grupos:
            d=torch.tensor([c for c in range(14) if c not in fora],device=g); F=[dict(Z=Zt[:,:L],Y=Yt[:,:L],M=Mt[:,:L],lote=48,atraso=2,lead=0.)]+[dict(Z=Zc[l][d][:,:,:L],Y=Yc[l][d][:,:,:L],M=Mc[l][d][:,:,:L],lote=4,atraso=l+2,lead=(l+1)/2) for l in range(3)]
            m=treina(F,k,sem=sem,**kw)
            with torch.no_grad():
                for l in range(3): z=torch.from_numpy(X[G][:,:b,l].reshape(len(G),b//24,24,-1)).to(g); z=torch.cat([z,torch.full_like(z[...,:1],(l+1)/2)],-1); u,s=m(z,torch.from_numpy(r[G][:,:b,l].reshape(len(G),b//24,24)).to(g),torch.from_numpy(ok[G][:,:b,l].reshape(len(G),b//24,24).astype(np.float32)).to(g),atraso=l+2,peso=1/3); P[np.array(G),a:b,l,0]=u.reshape(len(G),-1)[:,a:b].cpu().numpy(); P[np.array(G),a:b,l,1]=s.reshape(len(G),-1)[:,a:b].cpu().numpy()
        print(var,sem,rot,(a,b),f'{time.time()-t0:.0f}s',flush=True)
    F_=an+esc*ey*P[...,0]; F_=np.maximum(F_,0) if var.replace('cru_','') in('ws','gust') else F_; np.savez_compressed(f"s8/{'pre_' if PRE else ''}cid_{var}_{rot}_s{sem}.npz",m=F_.astype(np.float32),dp=(esc*ey*P[...,1]).astype(np.float32)); v=np.isfinite(F_); q=lambda z,c=slice(None):np.nanmean(np.where(v[c],np.abs(y[c][:,:,None]-z[c]),np.nan),(0,1)).round(4); print(var,sem,rot,'MAE dias 1-3: ancora',q(an),'novo',q(F_),'| Brasil',q(F_,slice(0,4)),f'| {time.time()-t0:.0f}s GPU {torch.cuda.max_memory_allocated()/1e9:.1f} GB')
