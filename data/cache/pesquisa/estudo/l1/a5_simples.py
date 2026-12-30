"""Analysis of the simple set-ups. All arms = mean of seeds 1-3 unless said otherwise; test year 2025-02..2026-01; loss = absolute error."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/l1')
from comum import *
import itertools
y=np.load(f'{AQ}/arr/y.npy')[...,None]; R={}
def ler(br,v,S):
    L=[]
    for s in S:
        f=f'{EST}/base/{v}_visto_s{s}.npy' if br=='seed' and s<=3 else f'{AQ}/arr/{br}_{v}_s{s}.npy'
        L.append(janela(np.load(f)))
    return np.mean(L,0)
tem=lambda br,v,S:all(os.path.exists(f'{EST}/base/{v}_visto_s{s}.npy' if br=='seed' and s<=3 else f'{AQ}/arr/{br}_{v}_s{s}.npy') for s in S)
l=lambda P:np.abs(y-P); S3=(1,2,3)
if __name__=='__main__':
    b3,bA=ler('seed','v3',S3),ler('seed','agn',S3)
    ums=[ler('seed','v3',[s]) for s in range(1,11) if tem('seed','v3',[s])]; print('single seeds v3 MAE',[round(float(np.nanmean(np.nanmean(l(u),(1,2)))),4) for u in ums])
    # bagging: mean MAE of K-seed averages; theory: MAE^2 excess ~ s^2/K
    rng=np.random.default_rng(0)
    for K in(1,2,3,5,10):
        if len(ums)>=K:
            cs=list(itertools.combinations(range(len(ums)),K)); cs=[cs[i] for i in rng.permutation(len(cs))[:10]]; v=[float(np.nanmean(np.nanmean(l(np.mean([ums[i] for i in c],0)),(1,2)))) for c in cs]; R[f'bag{K}']=dict(mae=np.mean(v),dp=np.std(v)); print(f'bag of {K:2}: MAE {np.mean(v):.4f} +- {np.std(v):.4f} ({len(cs)} draws)')
    if len(ums)>=4: dv=np.mean([np.nanmean((ums[i]-ums[j])**2) for i,j in itertools.combinations(range(len(ums)),2)])/2; mse=np.nanmean((y-np.mean(ums,0))**2); R['var_seed']=dict(var=float(dv),mse=float(mse)); print(f'seed variance {dv:.5f} C2, MSE {mse:.4f} C2 -> removable share {100*dv/mse:.2f} %')
    if tem('seed','v3',range(1,6)): R['bag5']=compara('S_bag5_v3',l(b3),l(ler('seed','v3',range(1,6))),'L1 simples')
    if tem('seed','v3',range(1,11)): R['bag10']=compara('S_bag10_v3',l(b3),l(ler('seed','v3',range(1,11))),'L1 simples')
    for br in('l1','lr025','mono','rec6','rec12','recP'):
        for v in('v3','agn'):
            if tem(br,v,S3): R[f'{br}_{v}']=compara(f'S_{br}_{v}',l(b3 if v=='v3' else bA),l(ler(br,v,S3)),'L1 simples')
    m=.5*(b3+bA); R['agn_contra_v3']=compara('S_agn_contra_v3',l(b3),l(bA),'L1 simples'); R['media_v3_agn']=compara('S_media_v3_agn_contra_v3',l(b3),l(m),'L1 simples')
    if tem('seed','v3',range(1,7)): R['media_contra_bag6']=compara('S_media_3+3_contra_6_sementes_v3',l(ler('seed','v3',range(1,7))),l(m),'L1 simples')
    if tem('seed','agn',range(1,7)): R['media_contra_bag6_agn']=compara('S_media_3+3_contra_6_sementes_agn',l(ler('seed','agn',range(1,7))),l(m),'L1 simples')
    if tem('l1','agn',S3): ml=.5*(ler('l1','v3',S3)+ler('l1','agn',S3)); R['media_l1']=compara('S_media_v3_agn_L1_contra_media_L2',l(m),l(ml),'L1 simples'); R['media_l1_v3']=compara('S_media_v3_agn_L1_contra_v3',l(b3),l(ml),'L1 simples')
    json.dump(R,open(f'{AQ}/simples.json','w'),indent=1)
