"""METAR completo (todos os campos, METAR e SPECI) do arquivo IEM. Um pedido por vez, como o servico pede."""
import urllib.request,os,sys,time,gzip,datetime as dt
SAIDA=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','dados','metar'); os.makedirs(SAIDA,exist_ok=True)
CID=['SBSP','SBRJ','SBSJ','SBKP','NYC','LAX','EGLC','EDDB','RJTT','ZSSS','ZUCK','ZSNJ','OMDB']; VIZ=['SBGR','SBMT','SBGL','SBJR','SBTA','SBAF','SBSC','SBJD','ENGM']; EXT=['SBCT','SBPA','SBFL','SBCF','SBBR','SBSV','SBRF','SBEG','ORD','LEMD','LFPG','YSSY','FAOR','VIDP','SAEZ','RKSI']
def ano(est,a):
    fim=f'{SAIDA}/{est}_{a}.csv.gz'
    if os.path.exists(fim): return
    e=dt.date(a+1,1,1) if a<2026 else dt.date(2026,12,25)
    u=f'https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station={est}&data=all&year1={a}&month1=1&day1=1&year2={e.year}&month2={e.month}&day2={e.day}&tz=Etc/UTC&format=onlycomma&missing=empty&trace=0.0001&report_type=3&report_type=4'
    for t in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'weather-research-client/1.0'}),timeout=180) as r: b=r.read()
            if b.startswith(b'station,valid'):
                with gzip.open(fim+'.tmp','wb') as f: f.write(b)
                os.replace(fim+'.tmp',fim); print(est,a,b.count(b'\n')-1,'linhas',f'{len(b)/1e6:.1f} MB',flush=True); break
            print(est,a,'resposta estranha',b[:80],flush=True)
        except Exception as x: print(est,a,type(x).__name__,str(x)[:80],flush=True)
        time.sleep(15*(t+1))
    time.sleep(1.5)
for a in (2026,2025,2024,2023):
    for e in CID+VIZ+EXT: ano(e,a)
for a in range(2022,2009,-1):
    for e in CID[:4]+VIZ[:5]: ano(e,a)
for a in range(2022,2014,-1):
    for e in CID[4:]+EXT: ano(e,a)
print('fim',flush=True)
