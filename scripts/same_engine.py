import numpy as np, sys
sys.path[:0]=[sys.argv[1]]
from evo_devo_net.rules import genome as G, engine as E
from evo_devo_net.answer.train import gru_ops
from evo_devo_net.tasks2 import standard
import hashlib
R="/home/user/evo-devo-net/runs/"
T=[np.load(R+f"rules/V9_s{s}_ck.npz")["th"] for s in (0,1)]+list(np.load(R+"search/sieve9_start_s0.npz")["th"][:6])+[G.rescale(G.start([9,q],q%2==1),.35) for q in range(12)]
h=hashlib.sha256()
for i,th in enumerate(T):
    r=G.decode(th)
    for t in ("iris","digits","motions","leaf"):
        d=standard.load(t); D,L,C=d["X"].shape[2],d["X"].shape[1],d["C"]
        q=E.develop(r,d["X"],d["y"],np.random.default_rng(i).integers(0,len(d["y"]),int(r["misc"][1])),C,i,32*gru_ops(D,16,C,L),2e9)
        for x in q[:6]: h.update(np.ascontiguousarray(x).tobytes())
    for e in ("cartpole","forage"):
        q=E.agent(r,e,1500,i,1e6,2e9)
        for x in q[:6]: h.update(np.ascontiguousarray(x).tobytes())
print(len(T)*6,"developments, hash",h.hexdigest()[:24])
