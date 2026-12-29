"""Leakage lens, 10: the "0-6 h" pool series and runs that start AFTER the target hour.
The project's own causal tests corrupt the hourly arrays, which were already interpolated. Here the NATIVE steps are corrupted, one stage earlier, with the project's own functions (codigo/monta_zero.py: serie, hermite), window Apr-Jun 2025 only.
(1) hourly pool array = 4-point interpolation of the native steps (checks that this is the code that made it); (2) native steps produced by runs that start after hour c are replaced by garbage: which hours <= c move, model by model; (3) weight of such later runs in the base (mean of the models) by hour of the 6 h cycle; (4) are the hours 00/06/12/18 the start of a new run in the stitched series: error of the hourly models by hours since 00/06/12/18."""
import sys,os,json; H='/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa'; os.chdir(H+'/estudo'); sys.path[:0]=[H+'/estudo',H+'/codigo']; import numpy as np,warnings,datetime as dt; warnings.simplefilter('ignore'); import monta_zero as Z0,monta as Mo,arnes as A
i0=Mo.H0(dt.date(2025,4,1)); n=24*75; o=i0-Mo.H0(dt.date(2024,2,1)); U=np.flatnonzero(np.array(json.load(open(A.R+'/explora_pool/pool.json'))['usa'])); ZT=np.load(A.R+'/explora_pool/Z_T.npy',mmap_mode='r'); NAT={'ecmwf_ifs025':(0,3),'cmc_gem_gdps':(3,3),'jma_gsm':(4,6),'ecmwf_aifs025_single':(6,6),'ncep_gfs013':(1,1),'dwd_icon':(2,1),'meteofrance_arpege_world025':(5,1)}; hb=np.arange(n)+i0
print('(1)/(2)')
for m,(k,p) in NAT.items():
    s=Z0.serie('series_pool',m,'temperature_2m',i0,n)[U]; z=np.array(ZT[U][:,o:o+n,k]); d=z-s; c=np.nanmedian(d,1,keepdims=True); ok=np.isfinite(d); same=float((np.abs(d-c)[ok]<.02).mean())
    if p==1: print(f'{m:28} native 1 h: hourly array = series + constant height term at {100*same:.1f}% of the hours'); continue
    f=f'{Z0.R}/series_pool/{m}/temperature_2m'; j=json.load(open(f+'.json')); t0=j['t0']//3600; x=np.load(f+'.npy',mmap_mode='r'); a=(i0-t0)//p-2; b=(i0+n-t0)//p+3; Y=np.array(x[U][:,a:b],np.float32); tk=t0+p*np.arange(a,b); g=lambda y:Z0.hermite(y,p)[:,i0-tk[0]:i0-tk[0]+n]; assert np.allclose(np.nan_to_num(g(Y)),np.nan_to_num(s),atol=1e-3); R={}
    for off in range(6):
        c_=i0+24*40+off; run=tk//6*6; Yc=np.where(run>c_,Y+50.,Y); ch=np.abs(np.nan_to_num(g(Yc)-g(Y)))>1e-3; moved=sorted({int(q) for q in (hb[ch.any(0)]-c_) if q<=0}); R[off]=moved
    print(f'{m:28} native {p} h: hourly array reproduced at {100*same:.1f}% of the hours | c at 00+off UTC -> hours (relative to c, <=0) that contain a run started after c: {R}')
print('(3) share of the base (mean of 7 models) that comes from runs started AFTER the target hour, 0-6 h pool; at days 1-3 the same weights belong to runs younger than the rule')
w2=lambda x:x/2+2*x*x-1.5*x**3; w3=lambda x:-x*x/2+x**3/2; tot=[]
for off in range(6):
    x6=off/6; s6=(w2(x6)+w3(x6)) if off else 0.; r=off%3; x3=r/3; s3=0. if r==0 else (w3(x3) if off<3 else w2(x3)+w3(x3)); tot.append((2*s6+2*s3)/7)
print('   by hours after 00/06/12/18:',np.round(tot,3).tolist(),'mean',round(float(np.mean(tot)),3)); print('(4) MAE of the hourly models and of the 6-hourly ones by hours after 00/06/12/18 UTC, 541 stations, Apr-Jun 2025')
ob=np.array(np.load(A.R+'/explora_pool/obs.npy',mmap_mode='r')[U][:,o:o+n,0])
for m,(k,p) in NAT.items(): e=np.abs(np.array(ZT[U][:,o:o+n,k])-ob); print(f'   {m:28}',[round(float(np.nanmean(np.nanmean(e[:,hb%6==q],1))),3) for q in range(6)])
