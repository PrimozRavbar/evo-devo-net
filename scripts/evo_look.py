"""First look at the top parent of ES_C_s<seed> (argv 1): its game, net statistics, ES score on l96_40_8, and the same net with recurrent weights 0 (CONTROL)."""
import sys,dataclasses,glob,re
sys.path[:0]=['.','tests']
import numpy as np
from evo_devo_net.devnet import game as G, xtask as XE, gamegene as GG, chaos_game as CG
from evo_devo_net.tasks2 import chaos as H
from test_cands_evolve import BASE
s=sys.argv[1]; base=dataclasses.replace(BASE,H=64,W=64,T_d=8000,in_cols=32,cell_k=1,sq_fit=600,sq_val=300)
gs=GG.GeneSpace(base); z=np.load(sorted(glob.glob(f'runs/evo/ES_C_s{s}_parents/it*.npy'),key=lambda p:int(re.findall(r'it(\d+)',p)[0]))[-1]); print(z.shape,gs.P)
th,c,sp=gs.resolve(z.ravel()[-gs.P:] if z.ndim==1 else z[0],base)
b=base.dict(); print({k:(b[k],v) for k,v in c.dict().items() if v!=b[k] and k not in('cell_par','obs_proj')}); print('cell',c.cell_k,np.round(np.array(G.nm_unpack(c.cell_par,c.cell_k)['Ain']).ravel(),2),{k:np.round(np.ravel(v),2).tolist() for k,v in G.nm_unpack(c.cell_par,c.cell_k).items()})
c=XE.member_cfg(c,'l96_40_8')
net=G.Net(c,991); print('newborn N',net.N)
net.develop(th,sp,H.dev_stream(c.task,c.T_d,555),starts=np.arange(c.T_d)%100==0); net.frozen_flag=True
A=np.flatnonzero(net.alive); wu=net.wu[A]; 
print('N',net.N,'E',net.edges(),'inputs/HN',(wu!=0).sum(1).mean(),'HNs with input',(wu!=0).any(1).mean(),'|w|',np.abs(net.w[A][net.src[A]<net.cap]).mean(),'|wu|',np.abs(wu[wu!=0]).mean(),'a',np.quantile(net.a[A],[.1,.5,.9]),'b',np.quantile(net.b[A],[.1,.5,.9]))
mk=net.frozen_batch()[0]
print('ES val',H.score(mk,net.N,c.task,False)['val'],'at birth',H.score(G.Net(c,991).frozen_batch()[0],G.Net(c,991).N,c.task,False)['val'])
sr=net.src[A].copy(); ks=net.w.copy(); net.frozen_flag=False; net.w=np.zeros_like(net.w); print('own net, recurrent weights 0:',H.score(net.frozen_batch()[0],net.N,c.task,False)['val'])
