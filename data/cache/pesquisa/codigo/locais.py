"""Pontos de coleta: 14 cidades do projeto + vizinhos no Brasil + pontos externos (teste de generalizacao espacial)."""
CIDADES=[('sao_paulo',-23.627,-46.655,802.),('rio_de_janeiro',-22.910,-43.163,6.),('sao_jose_dos_campos',-23.229,-45.861,640.),('campinas',-23.007,-47.135,659.),
('new_york',40.779,-73.9692,33.),('los_angeles',33.938,-118.387,30.),('london',51.505,0.055,10.),('berlin',52.381,13.531,48.),('oslo',59.942,10.720,94.),('tokyo',35.553,139.781,5.),
('shanghai',31.209,121.337,2.),('chongqing',29.718,106.639,416.),('nanjing',31.739,118.863,27.),('dubai',25.254,55.366,5.)]
VIZINHOS=[('SBGR',-23.4356,-46.4731,750.),('SBMT',-23.5091,-46.6378,722.),('SBGL',-22.8100,-43.2506,9.),('SBJR',-22.9875,-43.3700,3.),('SBTA',-23.0401,-45.5156,582.),('A701',-23.4963,-46.6200,785.6),('A771',-23.7244,-46.6775,771.)]
EXTERNOS=[('SBCT',-25.5285,-49.1758,911.),('SBPA',-29.9944,-51.1714,3.),('SBFL',-27.6703,-48.5525,5.),('SBCF',-19.6244,-43.9719,828.),('SBBR',-15.8692,-47.9208,1066.),('SBSV',-12.9086,-38.3225,20.),('SBRF',-8.1265,-34.9236,10.),('SBEG',-3.0386,-60.0497,80.),
('KORD',41.9786,-87.9048,204.),('LEMD',40.4719,-3.5626,609.),('LFPG',49.0128,2.5500,119.),('YSSY',-33.9461,151.1772,6.),('FAOR',-26.1392,28.2460,1694.),('VIDP',28.5665,77.1031,237.),('SAEZ',-34.8222,-58.5358,20.),('RKSI',37.4691,126.4505,7.)]
TODOS=CIDADES+VIZINHOS+EXTERNOS
IDX={n:i for i,(n,*_) in enumerate(TODOS)}

import os,json
POOL=os.environ.get('POOL')=='1'
if POOL:
    TODOS=[tuple(p[:4]) for p in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','dados','pool','pool.json')))]
    IDX={n:i for i,(n,*_) in enumerate(TODOS)}
