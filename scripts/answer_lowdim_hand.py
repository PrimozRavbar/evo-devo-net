import sys; sys.path[:0]=['.','/tmp/claude-0/s/096983702403/scratchpad']; import numpy as np
from evo_devo_net.answer import es as S
from n5 import G
t='patl_2_30_4'; kw=dict(max_ops=1e11)
for g in ('WORD4_s1_final','GROW_s0_ck'):
    r=S.job((np.load(f'/home/user/evo-devo-net/runs/answer/{g}.npz')['th'],t,900,3000,200,False,kw)); print(g,{k:round(float(r[k]),3) for k in ('val','N','E','voters')},flush=True)
for n0 in (64,300,1000):
    r=S.job((G(-6. if n0==64 else -8.,2.,1.6,hid=6),t,900,3000,200,False,dict(kw,n0=n0))); print('hand',n0,{k:round(float(r[k]),3) for k in ('val','N','E','voters','learn')},flush=True)
