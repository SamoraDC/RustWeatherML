import asyncio,sys,os,time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from om_s3 import *; from locais import *
async def main():
    fs=await FS(200).abre(); hoje='2026/11/20/0000Z'
    for m in sys.argv[1].split(','):
        t=time.time()
        try:
            g=await Grade(m).carrega(fs); await fs.lista(f'data_run/{m}/{hoje}/'); p=f'data_run/{m}/{hoje}/temperature_2m.om'; r=await omfiles.OmFileReaderAsync.from_fsspec(fs,p)
            print('  aberto',m,g.tipo,r.shape,round(time.time()-t,1),flush=True); quais={'ncep_hrrr_conus':[4,5],'ncep_nbm_conus':[4,5],'metno_nordic_pp':[8],'ukmo_uk_deterministic_2km':[6],'jma_msm':[9]}.get(m,[0,1,4])
            for q in quais:
                n,la,lo,el=TODOS[q]; c=await g.celula(r.shape,la,lo,el); x=await r.read_array((*c[0],slice(0,r.shape[-1]))); print(f'{m:32}{n:16}',r.shape,g.tipo,getattr(g,'passo',''),c,np.round(x[[3,9,15,21]],1),flush=True)
        except Exception as e: print(m,'ERRO',type(e).__name__,str(e)[:300])
        print(f'   {time.time()-t:.1f}s')
    print(fs.n,'pedidos',fs.falhas,'falhas'); await fs.fecha()
asyncio.run(main())
