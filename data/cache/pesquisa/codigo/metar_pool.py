"""METAR completo dos aeroportos do conjunto ampliado (2024-2026), um pedido por vez."""
import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import importlib.util
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'metar.py')).read().split('\nfor a in (2026')[0]; __file__=os.path.join(os.path.dirname(os.path.abspath(__file__)),'metar.py'); exec(src)
P=json.load(open(os.path.join(SAIDA,'..','pool','pool.json')))
E=[p[0][1:] if p[0][0]=='K' and len(p[0])==4 else p[0] for p in P if p[4]=='metar']
for a in (2026,2025,2024):
    for e in E: ano(e,a)
print('fim',flush=True)
