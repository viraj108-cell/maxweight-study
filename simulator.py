"""Independent implementation of arXiv:2209.01126v3 Algorithm 1."""
import numpy as np
from numba import njit
from scipy.optimize import linprog
from functools import lru_cache
SAMPLE=100
N=10
BASE=np.tile([[.5,.7],[.8,.4]],(5,5))
SWITCH=np.tile([[.8,.4],[.5,.7]],(5,5))

@lru_cache(maxsize=1)
def service_tables():
    grid=np.linspace(.4,.9,501)
    surv=grid[:,None]**np.sqrt(np.arange(101)[None,:])
    pmf=(surv[:,:-1]-surv[:,1:])/(1-surv[:,-1:])
    cdf=pmf.cumsum(axis=1); cdf[:,-1]=1
    return cdf,pmf@np.arange(1,101)

def static_capacity(p):
    """Maximum common per-class arrival probability for a fixed matrix."""
    _,means=service_tables(); mu=1/means[np.rint((p-.4)*1000).astype(int)]
    a=np.zeros((20,101)); b=np.r_[np.ones(10),np.zeros(10)]
    for j in range(10): a[j,j:100:10]=1
    for i in range(10): a[10+i,i*10:(i+1)*10]=-mu[i];a[10+i,-1]=1
    obj=np.zeros(101);obj[-1]=-1
    fit=linprog(obj,A_ub=a,b_ub=b,bounds=(0,None),method='highs')
    if not fit.success: raise RuntimeError(fit.message)
    return fit.x[-1]

@lru_cache(maxsize=None)
def worst_capacity(name):
    if name in ('isolated','contention'):
        p=BASE.copy();p[:,[0] if name=='isolated' else [0,2,4]]=.9
        return static_capacity(p)
    if name=='local_swap':
        p=BASE.copy();p[:,0]=SWITCH[:,0]
        return min(static_capacity(BASE),static_capacity(p))
    raise ValueError(name)

@lru_cache(maxsize=None)
def gradual_capacity(h):
    # Evaluate every distinct quantized matrix actually used in the experiment.
    _,idx=environment('gradual',h,h//2)
    regimes=np.unique(idx.reshape(h,-1),axis=0)
    return min(static_capacity(.4+r.reshape(N,N)/1000) for r in regimes)

def environment(name,h,sw,load=None):
    t=np.arange(h); p=np.broadcast_to(BASE,(h,N,N)).copy(); lam=.15
    if name=='switch': p[t>=sw]=SWITCH
    elif name=='gradual':
        a=np.clip((t-h/3)/(h/3),0,1)
        p=BASE[None]+a[:,None,None]*(SWITCH-BASE)[None];lam=.12
    elif name=='local_swap':
        p[(t>=h//3)&(t<2*h//3),:,0]=SWITCH[:,0];lam=.12
    elif name=='isolated':
        p[(t>=h//3)&(t<2*h//3),:,0]=.9;lam=.12
    elif name=='contention':
        period=max(4,h//4); mask=(t%period)>=3*period//4
        for j in (0,2,4): p[mask,:,j]=.9
        lam=.12
    elif name!='stationary': raise ValueError(name)
    if load is not None: lam=load*(gradual_capacity(h) if name=='gradual' else worst_capacity(name))
    return lam,np.rint((p-.4)*1000).astype(np.int16)

@njit(cache=True)
def simulate(arr,uniform,initial,idx,cdf,means,gamma,c1,oracle=False,drain_seed=0):
    h,n=arr.shape;m=uniform.shape[1]
    q=np.zeros(n,np.int64);fifo=np.empty((n,h),np.int32)
    head=np.zeros(n,np.int64);tail=head.copy()
    remaining=np.zeros(m,np.int64);duration=remaining.copy();chosen=remaining.copy();born=remaining.copy()
    count=np.zeros((n,m));total=count.copy()
    trace=np.zeros(h,np.int64);delays=np.empty(arr.sum(),np.int64)
    errors=np.full(((h+SAMPLE-1)//SAMPLE,n,m),np.nan,np.float32)
    masses=np.zeros_like(errors)
    np.random.seed(drain_seed)
    weights=np.array([gamma**s for s in range(cdf.shape[1])])
    lg=np.log(gamma)
    a=0;c=0;ca=0;cd=0
    t=0; final_queue=0; drain_bound=2*cdf.shape[1]*int(arr.sum())+1
    # Exercise 4: retain policy and service state, stop arrivals and freeze final regime.
    while t<h or a>c:
        assert t<=h+drain_bound
        regime=idx[min(t,h-1)]
        if t==h: final_queue=a-c
        if t<h:
            trace[t]=a-c
            if t%SAMPLE==0:
                # Exercise 3: pre-dispatch raw estimation error for each known pair.
                for i in range(n):
                    for j in range(m):
                        if not oracle and count[i,j]>=1e-20:
                            errors[t//SAMPLE,i,j]=abs(total[i,j]/count[i,j]-means[regime[i,j]])
                        masses[t//SAMPLE,i,j]=count[i,j]
        mass=max(t,1) if gamma==1 else max(-np.expm1(t*lg)/(1-gamma),1.)
        logmass=np.log(mass);bonus=c1*100*np.sqrt(logmass)
        for i in range(n):
            if t<h and arr[t,i]:
                fifo[i,tail[i]]=t;tail[i]+=1;a+=1
                if t>=h//2: ca+=1
        # Select using total Q at slot start. Paper permits idle selections.
        for j in range(m):
            if remaining[j]>0: continue
            k=initial[j] if t==0 else 0;best=-1.
            if t>0:
                for i in range(n):
                    if oracle: denom=means[regime[i,j]]
                    elif count[i,j]<1e-20: denom=1. # unseen pair optimistic prior
                    else: denom=max(total[i,j]/count[i,j]-bonus/np.sqrt(count[i,j]),1.)
                    score=q[i]/denom
                    if score>best: best=score;k=i
            if head[k]==tail[k]: continue
            born[j]=fifo[k,head[k]];head[k]+=1;chosen[j]=k
            u=uniform[t,j] if t<h else np.random.random()
            s=np.searchsorted(cdf[regime[k,j]],u,side='right')+1
            duration[j]=s;remaining[j]=s
        for i in range(n):
            if t<h and arr[t,i]: q[i]+=1
            for j in range(m):
                count[i,j]*=gamma;total[i,j]*=gamma
        for j in range(m):
            if remaining[j]==0: continue
            remaining[j]-=1
            if remaining[j]==0:
                i=chosen[j];s=duration[j];w=weights[s-1]
                count[i,j]+=w;total[i,j]+=w*s;q[i]-=1;c+=1
                if born[j]>=h//2: delays[cd]=t-born[j]+1;cd+=1
        assert q.sum()==a-c
        for i in range(n): assert q[i]>=0 and head[i]<=tail[i]
        t+=1
    assert cd==ca and a==c
    return trace,delays[:cd],ca,cd,a,c,errors,masses,t-h,final_queue

def run(name,h,seed,gamma,c1=.01,oracle=False,env=None,load=None):
    lam,idx=environment(name,h,h//2,load) if env is None else env
    rng=np.random.default_rng(seed)
    arr=rng.random((h,N))<lam; uniform=rng.random((h,N));initial=rng.integers(N,size=N)
    cdf,means=service_tables()
    return simulate(arr,uniform,initial,idx,cdf,means,gamma,c1,oracle,seed%2**32)
