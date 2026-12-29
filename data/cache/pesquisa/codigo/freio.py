"""Thermal brake. Every research process lives in pesquisa.slice. This loop lowers or raises the CPU quota of its child pesquisa-cpu.slice from the package power (W) and the CPU temperature,
and freezes (SIGSTOP) the process that holds the GPU while the card is hot, resuming it (SIGCONT) when it has cooled.
The GPU is polled only while a GPU job exists, so the card can sleep the rest of the time. Only processes inside pesquisa.slice are ever touched."""
import os,sys,time,glob,signal,subprocess,ctypes,datetime as dt
W_ALTO,W_BAIXO=float(os.environ.get('W_ALTO','58')),float(os.environ.get('W_BAIXO','50')); CPU_MAX=float(os.environ.get('CPU_MAX','93')); GPU_QUENTE,GPU_FRIO=float(os.environ.get('GPU_QUENTE','76')),float(os.environ.get('GPU_FRIO','70')); QMIN,QMAX=int(os.environ.get('QMIN','200')),int(os.environ.get('QMAX','600'))
AQ=os.path.dirname(os.path.abspath(__file__)); LOG=f'{AQ}/../dados/freio.log'; MARCA=f'{AQ}/../estudo/.vagas/gpu_em_uso'
def sensor():
    for d in glob.glob('/sys/class/hwmon/hwmon*'):
        if open(d+'/name').read().strip()=='k10temp':
            for l in glob.glob(d+'/temp*_label'):
                if open(l).read().strip()=='Tctl': return l.replace('_label','_input')
S=sensor(); cpu=lambda:int(open(S).read())/1000
WF=[l.replace('_label','_input') for l in glob.glob('/sys/class/hwmon/hwmon*/power1_label') if open(l).read().strip()=='PPT'][0]; watts=lambda:int(open(WF).read())/1e6
class Nvml:
    def __init__(s): s.l=None
    def temp(s):
        if s.l is None: s.l=ctypes.CDLL('libnvidia-ml.so.1'); s.l.nvmlInit_v2(); s.h=ctypes.c_void_p(); s.l.nvmlDeviceGetHandleByIndex_v2(0,ctypes.byref(s.h))
        t=ctypes.c_uint(); s.l.nvmlDeviceGetTemperature(s.h,0,ctypes.byref(t)); return t.value
    def fecha(s):
        if s.l is not None: s.l.nvmlShutdown(); s.l=None
def limite(fatia,q): subprocess.run(['systemctl','--user','set-property','--runtime',fatia,f'CPUQuota={q}'],check=False)
def cota(q): limite('pesquisa-cpu.slice',f'{q}%')  # the process that feeds the card lives in pesquisa-gpu.slice: under a shared cap the other programs used up its time and the card stood still
def donos():
    """pids listed in the marker file that are alive and inside pesquisa.slice"""
    try: L=[int(x) for x in open(MARCA).read().split()]
    except (FileNotFoundError,ValueError): return []
    r=[]
    for p in L:
        try:
            if 'pesquisa.slice' in open(f'/proc/{p}/cgroup').read(): r.append(p)
        except OSError: pass
    return r
def filhos(p):
    r=[p]
    for t in glob.glob(f'/proc/{p}/task/*/children'):
        try: r+=[y for x in open(t).read().split() for y in filhos(int(x))]
        except OSError: pass
    return r
def sinal(P,s):
    for p in P:
        for q in filhos(p):
            try: os.kill(q,s)
            except ProcessLookupError: pass
CPU_PARA=float(os.environ.get('CPU_PARA','93'))  # above this processor temperature the card stops too: both share the same cooler
if __name__=='__main__':
    n=Nvml(); q=QMIN; cota(q); limite('pesquisa-gpu.slice','100%'); limite('pesquisa.slice',''); media=cpu(); mw=watts(); parado=False; sinal(donos(),signal.SIGCONT); ult=0; tg=None; t0=time.time(); ligado=congelado=0
    while True:
        media=.7*media+.3*cpu(); mw=.7*mw+.3*watts(); novo=q
        if mw>=W_ALTO or media>=CPU_MAX: novo=max(QMIN,q-100)
        elif mw<=W_BAIXO and media<=CPU_MAX-2: novo=min(QMAX,q+50)
        if novo!=q: q=novo; cota(q)
        D=donos()
        if D:
            tg=n.temp(); ligado+=1
            if (tg>=GPU_QUENTE or media>=CPU_PARA) and not parado: sinal(D,signal.SIGSTOP); parado=True
            elif tg<=GPU_FRIO and media<=CPU_PARA-4 and parado: sinal(D,signal.SIGCONT); parado=False
            congelado+=parado
        elif tg is not None: n.fecha(); tg=None; parado=False
        if time.time()-ult>=60: ult=time.time(); open(LOG,'a').write(f"{dt.datetime.now():%m-%d %H:%M} cpu {media:.0f}C {mw:.0f}W cota {q}% carga {os.getloadavg()[0]:.1f} gpu {'livre' if tg is None else f'{tg}C'+(' CONGELADA' if parado else '')} uso_gpu {ligado*4/60:.1f}min congelado {congelado*4/60:.1f}min\n")
        time.sleep(4)
