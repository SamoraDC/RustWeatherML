"""Shapes and basic facts of the saved arrays (no scoring)."""
import numpy as np, json, os
R='../dados/'
for f in ['s8/p_temp_base_s1.npz','s8/p_temp_sem_aprendiz_s1.npz','s8/abl_temp_duas_s1.npz','s8/controles_temp_s1.npz','s8/cid_temp_base_s1.npz','s8/cid_temp_lead_visto_s1.npz','s8/enc_temp_base.npz','s5/cid_temp.npz','s8/p_cru_temp_base_s1.npz']:
    if not os.path.exists(f): print(f,'MISSING'); continue
    z=np.load(f); print(f,{k:(z[k].shape,str(z[k].dtype)) for k in z.files})
for f in ['s8/arv_temp_s1.npy','s8/arvl1_temp_s1.npy','base/v3_visto.npy','base/v3_visto_s1.npy','base/v3_visto_s2.npy','base/v3_visto_s3.npy','s4/UP_enc.npy','s4/fold_regression_s1.npy']:
    a=np.load(f); print(f,a.shape,a.dtype,'finite share',np.isfinite(a).mean().round(4))
j=json.load(open(R+'explora_pool/pool.json')); print({k:(len(v) if hasattr(v,'__len__') else v) for k,v in j.items()}); print({k:(v[:5] if isinstance(v,list) else list(v.items())[:3] if isinstance(v,dict) else v) for k,v in j.items()})
for f in sorted(os.listdir(R+'explora_pool')):
    if f.endswith('.npy'): a=np.load(R+'explora_pool/'+f,mmap_mode='r'); print(f,a.shape,a.dtype)
for f in sorted(os.listdir(R+'explora')):
    if f.endswith('.npy'): a=np.load(R+'explora/'+f,mmap_mode='r'); print(f,a.shape,a.dtype)
d=R+'linhas_pool/explora_pool_temp_p3/'
for f in sorted(os.listdir(d)):
    if f.endswith('.npy'): a=np.load(d+f,mmap_mode='r'); print(f,a.shape,a.dtype)
print(json.load(open(d+'nomes.json')))
