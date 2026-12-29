import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')); import arnes as A,voz as V,numpy as np
rng=np.random.default_rng(0); T0=np.load(A.R+'/explora_pool/Z_T.npy',mmap_mode='r'); O0=np.load(A.R+'/explora_pool/obs.npy',mmap_mode='r'); ix=np.sort(rng.choice(T0.shape[0],120,False)); T=np.asarray(T0[ix]); O=np.asarray(O0[ix,:,0]); C=np.load(A.R+'/explora/T.npy'); Oc=np.load(A.R+'/explora/obs.npy')[...,0]; print('cidades',C.shape)
print('H-P1a: modelo horario afinado e reconstruido so com os OUTROS horarios; erro medio (C) nas horas nao nativas')
for nome,X in(('pool',T),('cidades d1',C[:,:,0]),('cidades d3',C[:,:,2])):
    h=np.arange(X.shape[1])
    for p in(3,6):
        k=h%p!=0; E=[]
        for m in V.HORARIOS:
            H=V.media(X,[q for q in V.HORARIOS if q!=m]); x=X[...,m]; E.append([np.nanmean(np.abs(f-x)[:,k]) for f in(V.linear(x,p),V.hermite(x,p),H+V.linear(x-H,p),H+V.hermite(x-H,p))])
        E=np.mean(E,0); print(f'  {nome:11}{p} h: temperatura linear {E[0]:.3f} hermite {E[1]:.3f} | diferenca linear {E[2]:.3f} hermite {E[3]:.3f} | reducao {100*(1-E[2]/E[1]):.0f} % e {100*(1-E[3]/E[1]):.0f} %')
def desvio(e):
    """mean absolute deviation around the station x hour x quarter median (same treatment for both arms)"""
    n=e.shape[1]//24//91; x=e[:,:n*91*24].reshape(e.shape[0],n,91,24); return np.abs(x-np.nanmedian(x,2,keepdims=True))
import warnings; warnings.simplefilter('ignore')
print('H-P1b: desvio do erro em torno da mediana estacao x hora x trimestre (C)')
for nome,X,o in(('pool',T,O),('cidades d1',C[:,:,0],Oc),('cidades d3',C[:,:,2],Oc)):
    S=V.repara(X); R=np.where(np.isfinite(X),1,np.nan)
    for m in(6,4,0,3): a,b=desvio(X[...,m]-o),desvio(S[...,m]-o); hh=np.arange(24)%V.PASSO[m]!=0; print(f'  {nome:11}{A.M7[m]:22} fora das nativas {np.nanmean(a[...,hh]):.3f} -> {np.nanmean(b[...,hh]):.3f} ({100*(1-np.nanmean(b[...,hh])/np.nanmean(a[...,hh])):+.1f} %)')
    a,b=desvio(np.nanmean(X,-1)-o),desvio(np.nanmean(S,-1)-o); print(f'  {nome:11}media dos 7: todas as horas {np.nanmean(a):.4f} -> {np.nanmean(b):.4f} ({100*(1-np.nanmean(b)/np.nanmean(a)):+.2f} %) estacoes que melhoram {100*np.mean(np.nanmean(b,(1,2,3))<np.nanmean(a,(1,2,3))):.0f} %')
