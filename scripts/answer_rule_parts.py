# CONTROL: which part of the hand-written rule matters on speech? validation lives only
import sys; sys.path[:0]=['.']; src=open('scripts/answer_bar_words.py').read().split('sd, sets = 777')[0]
sys.argv=['x',sys.argv[1],'64','8','30']; exec(src)
def life2(F,y,V,C,lr,r,cen,sca,err):
    n=F.shape[1]; mu,va,W=F[0].copy()*cen,np.ones(n)*.1,np.zeros((C,n)); rb=1/C
    for k in range(1,len(F)):
        s=max(.01,1/(k+1)); q=F[k]-mu
        if cen: mu+=s*q
        va+=s*(q*q-va); x=q if not cen else F[k]-mu
        if sca: x=x/np.sqrt(va+1e-6)
        o=W@x+1/C; a=r.integers(C) if r.random()<.1 else int(np.argmax(o+1e-6*r.random(C)))
        R=float(a==y[k]); W[a]+=lr/(x@x+1e-6)*(R-(o[a] if err else rb))*x; rb+=.01*(R-rb)
    q=V-mu
    if sca:q=q/np.sqrt(va+1e-6)
    return (q@W.T).argmax(1)
D=[S.words_task(t,777+7919*q,1500,200,False) for q in range(24)]
H=[]
for z in [(.5,0.,.1),(.25,.6,.3)]:
    f=net(1,*z); H.append([(f(d['X']),f(d['Xv'])) for d in D])
for name,c in dict(full=(1,1,1),no_centre=(0,1,1),no_scale=(1,0,1),neither=(0,0,1),global_dopamine=(1,1,0),neither_global=(0,0,0)).items():
    print(t,name,max((round(np.mean([(life2(F,d['y'],V,d['C'],lr,np.random.default_rng(q),*c)==d['yv']).mean() for q,((F,V),d) in enumerate(zip(h,D))]),3),lr) for h in H for lr in (.01,.03,.1,.3,1.)),flush=True)
