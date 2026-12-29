import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import piscina2 as Q2,pickle,time
if __name__=='__main__': t=time.time(); R,N=Q2.linhas2(pickle.load(open('s4/priors618.pkl','rb'))['geral']); print('linhas',R['X'].shape,len(N),f'{time.time()-t:.0f}s')
