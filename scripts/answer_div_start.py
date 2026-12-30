import sys; sys.path[:0]=['.']; import numpy as np
from evo_devo_net.answer import es as S
S.LIVES=2; e=np.random.default_rng(1).normal(size=(6,S.A.DIM))
for g in ('WORD2_s0_ck','WORD4_s1_ck'):
  for u in (0,4,5,6,7):
    x=S.begin(f'/home/user/evo-devo-net/runs/answer/{g}.npz',u)
    r=[S.job((x+.1*q,'pat_2_100',900,4000,200,False,dict(max_ops=1e10))) for q in e]
    print(g,'div+',u,'N',[int(z['N']) for z in r],'val',[round(float(z['val']),2) for z in r],'voters',[int(z['voters']) for z in r],flush=True)
