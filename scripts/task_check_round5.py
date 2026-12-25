import numpy as np, torch, sys, time
torch.set_num_threads(1); rng=np.random.default_rng(0)
def esn(U,N,rho,isc,leak,seed=1):
    r=np.random.default_rng(seed); W=r.standard_normal((N,N))/np.sqrt(N); W*=rho/max(abs(np.linalg.eigvals(W)))
    Wi=r.uniform(-1,1,(U.shape[-1],N))*isc; b=r.uniform(-.2,.2,N)
    x=np.zeros((U.shape[0],N)); S=[]
    for t in range(U.shape[1]): x=(1-leak)*x+leak*np.tanh(x@W+U[:,t]@Wi+b); S.append(x)
    return np.stack(S,1)
def ridge(A,Y,B,lam=1e-4):
    A=np.c_[A,np.ones(len(A))]; B=np.c_[B,np.ones(len(B))]
    return B@np.linalg.solve(A.T@A+lam*len(A)*np.eye(A.shape[1]),A.T@Y)
def gru(U,Y,Ut,H,steps):
    net=torch.nn.GRU(U.shape[-1],H,batch_first=True); ro=torch.nn.Linear(H,Y.shape[-1])
    opt=torch.optim.Adam(list(net.parameters())+list(ro.parameters()),3e-3)
    U=torch.tensor(U,dtype=torch.float32); Y=torch.tensor(Y,dtype=torch.float32)
    for s in range(steps):
        i=torch.randint(0,len(U),(128,)); h,_=net(U[i]); l=((ro(h[:,-1])-Y[i])**2).mean(); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad(): h,_=net(torch.tensor(Ut,dtype=torch.float32)); return ro(h[:,-1]).numpy()
# tasks: final-step target, sequences
def parity(n,order,tau,T=30):
    u=rng.choice([-1.,1.],(n,T,1)); y=np.prod(u[:,T-1-tau-order+1:T-tau,0],1)[:,None]; return u,y
def ctxint(n,coh,T=40):
    c=rng.integers(0,2,n); m=rng.choice([-1,1],(n,2))*coh
    s=m[:,None,:]+rng.standard_normal((n,T,2)); ctx=np.zeros((n,T,2)); ctx[np.arange(n),:,c]=1
    y=np.sign(m[np.arange(n),c])[:,None]; return np.concatenate([s,ctx],-1),y
def dyck(n,m,T=30,k=2):
    U=np.zeros((n,T,2*k)); Y=np.zeros((n,1))
    for i in range(n):
        while True:
            st=[]
            for t in range(T):
                if st and (len(st)>=m or rng.random()<0.5): U[i,t,k+st.pop()]=1
                else: b=int(rng.integers(k)); st.append(b); U[i,t,b]=1
            if st: Y[i,0]=2*(st[-1]%2)-1; break
            U[i]=0
    return U,Y
def acc(p,y): return float((np.sign(p)==y).mean())
task=sys.argv[1]; Ns=[100,400]
cases={'parity':[(o,t) for o in (2,3,4) for t in (0,5)], 'ctx':[(c,) for c in (0.1,0.25)],'dyck':[(m,) for m in (2,4,8)],'dyck4':[(m,) for m in (4,10)]}[task]
for cs in cases:
    gen={'parity':lambda n: parity(n,cs[0],cs[1]),'ctx':lambda n: ctxint(n,cs[0]),'dyck':lambda n: dyck(n,cs[0]),'dyck4':lambda n: dyck(n,cs[0],60,4)}[task]
    U,Y=gen(6000); Ut,Yt=gen(2000); out=[]
    for N in Ns:
        best=0
        for isc in (0.3,1.0):
            for leak in (1.0,0.3):
                S=esn(np.r_[U,Ut],N,0.9,isc,leak); best=max(best,acc(ridge(S[:6000,-1],Y,S[6000:,-1]),Yt))
        out.append(f'ESN{N} {best:.3f}')
    t0=time.time(); out.append(f'GRU32/1500 {acc(gru(U,Y,Ut,32,1500),Yt):.3f}')
    print(task,cs,' '.join(out),f'{time.time()-t0:.0f}s',flush=True)
