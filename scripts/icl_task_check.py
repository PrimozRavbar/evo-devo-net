"""CONTROL / task checks (info only): in-context linear regression and path integration, random ESN + ridge vs BPTT GRU. Researcher round 4 quick check."""
import numpy as np, torch, time, sys
torch.set_num_threads(1); rng=np.random.default_rng(0)
def icl(n,d=5,k=10):
    w=rng.standard_normal((n,d)); X=rng.standard_normal((n,k+1,d)); Y=np.einsum('nkd,nd->nk',X,w)
    m=np.ones((n,k+1)); m[:,-1]=0
    U=np.concatenate([X,(Y*m)[...,None],m[...,None]],-1)
    return U, Y[:,-1:], X, Y
def pint(n,T=60):
    v=np.zeros((n,T,2)); a=np.zeros((n,2))
    for t in range(T): a=0.8*a+0.6*rng.standard_normal((n,2)); v[:,t]=a*0.1
    p=np.cumsum(v,1); return v, p
def esn(U,N,rho,isc,leak,seed=1):
    r=np.random.default_rng(seed); W=r.standard_normal((N,N))/np.sqrt(N); W*=rho/max(abs(np.linalg.eigvals(W)))
    Wi=r.uniform(-1,1,(U.shape[-1],N))*isc; b=r.uniform(-.2,.2,N)
    x=np.zeros((U.shape[0],N)); S=[]
    for t in range(U.shape[1]): x=(1-leak)*x+leak*np.tanh(x@W+U[:,t]@Wi+b); S.append(x)
    return np.stack(S,1)
def ridge(Str,Ytr,Ste,lam=1e-4):
    A=np.c_[Str,np.ones(len(Str))]; B=np.c_[Ste,np.ones(len(Ste))]
    Wo=np.linalg.solve(A.T@A+lam*len(A)*np.eye(A.shape[1]),A.T@Ytr); return B@Wo
def nmse(p,y): return float(((p-y)**2).mean()/y.var())
def gru(Utr,Ytr,Ute,Yte,H,steps,allsteps):
    net=torch.nn.GRU(Utr.shape[-1],H,batch_first=True); ro=torch.nn.Linear(H,Ytr.shape[-1])
    opt=torch.optim.Adam(list(net.parameters())+list(ro.parameters()),3e-3)
    Ut=torch.tensor(Utr,dtype=torch.float32); Yt=torch.tensor(Ytr,dtype=torch.float32)
    for s in range(steps):
        i=torch.randint(0,len(Ut),(128,)); h,_=net(Ut[i]); o=ro(h) if allsteps else ro(h[:,-1])
        l=((o-Yt[i])**2).mean(); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad():
        h,_=net(torch.tensor(Ute,dtype=torch.float32)); o=(ro(h) if allsteps else ro(h[:,-1])).numpy()
    return o
task=sys.argv[1]; steps=int(sys.argv[2])
if task=='icl':
    Utr,Ytr,_,_=icl(20000); Ute,Yte,Xte,Yall=icl(2000)
    # least squares on context (k=10>d=5 -> ~0)
    ls=np.array([np.linalg.lstsq(Xte[i,:-1],Yall[i,:-1],rcond=None)[0]@Xte[i,-1] for i in range(2000)])
    print('icl d5 k10: LS nmse',round(nmse(ls[:,None],Yte),4),'zero 1.0')
    for N in (200,1000):
        best=9
        for isc in (0.2,0.5,1.0):
          for leak in (1.0,0.5):
            S=esn(np.r_[Utr,Ute],N,0.9,isc,leak); p=ridge(S[:20000,-1],Ytr,S[20000:,-1]); best=min(best,nmse(p,Yte))
        print('ESN N',N,'nmse',round(best,4),flush=True)
    for H in (32,128):
        o=gru(Utr,Ytr,Ute,Yte,H,steps,False); print('GRU',H,steps,'nmse',round(nmse(o,Yte),4),flush=True)
else:
    Utr,Ytr=pint(5000); Ute,Yte=pint(1000)
    for N in ((200,) if len(sys.argv)<4 else ()):
        best=9
        for isc in (0.5,2.0,5.0):
          for leak in (1.0,0.2):
            S=esn(np.r_[Utr,Ute],N,0.95,isc,leak); p=ridge(S[:5000].reshape(-1,N),Ytr.reshape(-1,2),S[5000:].reshape(-1,N))
            best=min(best,nmse(p.reshape(Yte.shape)[:,-1],Yte[:,-1]))
        print('PI T60 ESN N',N,'last-step nmse',round(best,4),flush=True)
    for H in (32,128):
        o=gru(Utr,Ytr,Ute,Yte,H,steps,True); print('GRU',H,steps,'last nmse',round(nmse(o[:,-1],Yte[:,-1]),4),flush=True)
