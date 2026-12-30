import sys; sys.path[:0]=['.']; import numpy as np
from evo_devo_net.answer import es as S
R='/home/user/evo-devo-net/runs/answer/'
import time
for nm in ('WORD2_s0_ck','WORD4_s1_ck'):
    x=S.A.pad(np.load(R+nm+'.npz')['th']); x=np.where(x>-50,x,0.)
    for t in ('pat_2_30','pat_2_100'):
        t0=time.time(); r=S.job((x,t,900,int(sys.argv[1]),200,False,dict(max_ops=float(sys.argv[2]))))
        print(nm,t,{k:round(float(r[k]),3) for k in ('val','N','E','learn','clips','voters')},f'{time.time()-t0:.0f}s',flush=True)
