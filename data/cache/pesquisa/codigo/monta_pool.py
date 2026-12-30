"""Tabela do conjunto ampliado: previsoes de prazo curto (0-6 h) + observacoes. pool(ini,fim,destino). Controle de qualidade fixado antes de qualquer modelo:
Q1 temperatura fora de [-60,56] C, ponto de orvalho > temperatura + 1; Q2 |obs - mediana dos modelos| > 15 C (vento > 60 m/s, rajada > 90 m/s); Q3 valor repetido identico por >= 18 h seguidas (temperatura) ou >= 48 h (vento, se nao calmo);
Q4 salto > 15 C em 1 h; Q5 estacao fora se sobrar < 50 % das horas de temperatura no periodo. Tudo depende so da observacao e dos modelos brutos, nunca do nosso erro."""
import json,os,sys,gzip,datetime as dt,numpy as np,polars as pl
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import monta as M, monta_zero as Z
from concurrent.futures import ProcessPoolExecutor
R=M.R; FONTE_MODELO=['','dwd_mosmix','model','metno_forecast','reanalysis']
def ms(icao,i0,n,anos):
    o=np.full((n,10),np.nan,np.float32)
    for y in anos:
        f=f'{R}/meteostat_pool/{icao}_{y}.csv.gz'
        if not os.path.exists(f): continue
        d=pl.read_csv(gzip.open(f).read(),infer_schema=False); h=(pl.DataFrame(d).select(pl.date(pl.col('year').cast(pl.Int32),pl.col('month').cast(pl.Int32),pl.col('day').cast(pl.Int32)).dt.epoch('d')).to_series().to_numpy()*24+d['hour'].cast(pl.Int32).to_numpy())-i0; s=(h>=0)&(h<n)
        def col(v,e=1.):
            if v not in d.columns: return np.full(len(h),np.nan)
            x=d[v].cast(pl.Float64,strict=False).fill_null(float('nan')).to_numpy()*e; src=d[v+'_source'].fill_null('').to_numpy() if v+'_source' in d.columns else np.array(['?']*len(x)); return np.where(np.isin(src,FONTE_MODELO),np.nan,x)
        t=col('temp'); rh=col('rhum'); g=np.log(np.clip(rh,1,100)/100)+17.625*t/(243.04+t); ws=col('wspd',1/3.6)
        for k,x in((0,t),(1,243.04*g/(17.625-g)),(2,ws),(3,np.where(ws==0,np.nan,col('wdir'))),(4,col('wpgt',1/3.6)),(5,col('pres')),(8,col('prcp'))): o[h[s],k]=x[s]
    o[:,6]=np.where(np.isfinite(o[:,8]),o[:,8]>0,np.nan); return o
def repetido(x,minimo):
    """True onde o valor faz parte de uma sequencia identica longa"""
    ok=np.isfinite(x); m=np.zeros(len(x),bool); d=np.flatnonzero(np.diff(np.where(ok,x,np.random.default_rng(0).random(len(x))*1e6))!=0)+1; a=np.concatenate([[0],d]); b=np.concatenate([d,[len(x)]])
    for i,j in zip(a,b):
        if j-i>=minimo: m[i:j]=True
    return m
def um(a):
    p,i0,n,anos,med=a; o=Z.inmet(p[0],i0,n,p[3]) if p[4]=='inmet' else ms(p[0],i0,n,anos); t=o[:,0]; r={}
    q=(t<-60)|(t>56)|(np.abs(t-med)>15); r['Q12']=int(q.sum()); q2=repetido(t,18); r['Q3']=int((q2&np.isfinite(t)&~q).sum()); o[q|q2,0:2]=np.nan; o[:,1]=np.where(o[:,1]>o[:,0]+1,np.nan,np.minimum(o[:,1],o[:,0])); M.limpa(o)
    w=o[:,2]; qw=(w<0)|(w>60)|(repetido(w,48)&(w>0)); zero=repetido(w,240)&(w==0); r['vento_parado']=int((zero&np.isfinite(w)).sum()); o[qw|zero,2:5]=np.nan; o[(o[:,4]>90)|(o[:,4]<o[:,2]-.6),4]=np.nan; o[o[:,8]>150,8]=np.nan; o[(o[:,5]<870)|(o[:,5]>1090),5]=np.nan; r['temp']=float(np.isfinite(o[:,0]).mean()); return o,r
def pool(ini,fim,destino):
    i0,n=M.H0(ini),M.H0(fim)+24-M.H0(ini); P=[tuple(p) for p in json.load(open(R+'/pool/pool.json'))]; A,_=Z.zero(ini,fim,destino,True) if not os.path.exists(destino+'/Z_T.npy') else ({'Z_T':np.load(destino+'/Z_T.npy')},None); med=np.nanmedian(A['Z_T'],-1)
    with ProcessPoolExecutor(12) as ex: Q=list(ex.map(um,[(p,i0,n,range(ini.year,fim.year+1),med[i]) for i,p in enumerate(P)],chunksize=8))
    O=np.stack([q[0] for q in Q]); ok=np.array([q[1]['temp']>=.5 for q in Q]); np.save(destino+'/obs.npy',O); json.dump(dict(nomes=[p[0] for p in P],lat=[p[1] for p in P],lon=[p[2] for p in P],elev=[p[3] for p in P],rede=[p[4] for p in P],usa=ok.tolist(),qc=[q[1] for q in Q]),open(destino+'/pool.json','w')); return O,ok,Q
if __name__=='__main__':
    import warnings; warnings.simplefilter('ignore'); O,ok,Q=pool(dt.date(2024,2,1),dt.date(2026,1,31),R+'/explora_pool'); print(O.shape,'estacoes usaveis',ok.sum(),'| removidas por QC: Q1/Q2',sum(q[1]['Q12'] for q in Q),'Q3',sum(q[1]['Q3'] for q in Q),'vento parado',sum(q[1]['vento_parado'] for q in Q)); print({k:round(100*float(np.isfinite(O[ok][:,:,i]).mean()),1) for i,k in enumerate(M.OBS)})
