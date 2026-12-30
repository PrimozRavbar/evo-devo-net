import sys; sys.path[:0]=['.']; import numpy as np
from evo_devo_net.answer import es as S
A=S.A; t=sys.argv[1]; S.need(t)
def th(ad,sc,miss):
    h=A.hand(); W,_=A.unpack(h); 
    if not miss: h[8]=1.; h[14]=0.   # SA[0,8], SA[0,14]
    h[-2]=ad;h[-1]=sc; return h
for name,g in dict(old=(-60,-60,0),adapt=(5,-60,0),adapt_scale=(5,5,0),miss=(-60,-60,1),adapt_miss=(5,-60,1),all=(5,5,1)).items():
    R=[S.job((th(*g),t,900+s,1500,200,False,dict(max_ops=3e8))) for s in range(3)]
    m=lambda k:np.mean([r[k] for r in R]); print(t,name,f"val {m('val'):.3f} N {m('N'):.0f} E {m('E'):.0f} learn {m('learn'):.2f} clips {m('clips'):.0f}",flush=True)
