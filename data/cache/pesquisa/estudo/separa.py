import numpy as np,os,json
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','dados'); n=731*24; os.makedirs(R+'/explora',exist_ok=True)
for f in os.listdir(R+'/dev'):
    if f.endswith('.npy'): np.save(f'{R}/explora/{f}',np.load(f'{R}/dev/{f}')[:,:n])
print(n,sorted(os.listdir(R+'/explora')))
