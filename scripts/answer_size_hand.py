import sys; sys.path[:0]=['.']; import numpy as np,time
from evo_devo_net.answer import es as S
A=S.A
def G(join,step=1.,spread=1.6,wide=True,hid=19,leak=-2.):
    h=A.hand(); off={}; k=0
    for n,sh in A.SHAPES: off[n]=h[k:k+int(np.prod(sh))].reshape(sh); k+=int(np.prod(sh))
    HB,HA,GA,SD=off['HB'],off['HA'],off['GA'],off['SD']
    HB[A.A_DIV,-1]=-30; HB[A.A_JOIN,-1]=join; HB[A.NACT+3,-1]=spread
    HB[A.NACT+3,0]=-15                     # voters (hh0=1): new weights 0
    if wide: HA[1,7]=-40; HA[1,[0,5]]=-3*np.log(hid+1),3
    GA[:]=0; GA[[0,5,6]]=-6,7,5; SD[1,9]+=step; h[A.P+7]=leak; h[-2]=5; h[-1]=-60; return h
if __name__=='__main__':
  for n0,j,st,sp in ((64,-6.,1,1.6),(300,-6.,1,1.6),(300,-8.,1,1.6),(300,-8.,1,3.),(300,-8.,2,1.6),(1000,-8.,1,1.6)):
    t0=time.time(); r=S.job((G(j,st,sp,hid=6),'pat_2_100',900,4000,200,False,dict(max_ops=1e11,n0=n0)))
    print('n0',n0,'join',j,'step',st,'spread',sp,{k:round(float(r[k]),3) for k in ('val','N','E','learn','clips','voters','skipped')},f'{time.time()-t0:.0f}s',flush=True)
