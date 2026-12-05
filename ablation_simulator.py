"""Diagnostic variant of V3: independently choose discounting for means and UCB counts.
Off-diagonal hybrids are diagnostic policies, not algorithms with the paper's guarantee.
The original simulator is unchanged. Diagonal policies are tested against V3.
"""
import numpy as np
from numba import njit
from simulator import SAMPLE,N,service_tables

@njit(cache=True)
def simulate_ablation(arr,uniform,initial,idx,cdf,means,gamma_mean,gamma_bonus,c1,oracle=False,drain_seed=0):
    h,n=arr.shape;m=uniform.shape[1]
    q=np.zeros(n,np.int64);fifo=np.empty((n,h),np.int32)
    head=np.zeros(n,np.int64);tail=head.copy()
    remaining=np.zeros(m,np.int64);duration=remaining.copy();chosen=remaining.copy();born=remaining.copy()
    count=np.zeros((n,m));total=count.copy();bcount=count.copy()
    trace=np.zeros(h,np.int64);delays=np.empty(arr.sum(),np.int64)
    errors=np.full(((h+SAMPLE-1)//SAMPLE,n,m),np.nan,np.float32)
    masses=np.zeros_like(errors)
    np.random.seed(drain_seed)
    weights=np.array([gamma_mean**s for s in range(cdf.shape[1])])
    bweights=np.array([gamma_bonus**s for s in range(cdf.shape[1])])
    lg=np.log(gamma_bonus)
    # sampled raw bonus, clipped bonus and bonus count; phase/group decision totals
    bs=np.full((len(errors),n,m,3),np.nan,np.float32)
    decisions=np.zeros((4,2,6),np.float64)
    a=0;c=0;ca=0;cd=0
    t=0; final_queue=0; drain_bound=2*cdf.shape[1]*int(arr.sum())+1
    # Exercise 4: retain policy and service state, stop arrivals and freeze final regime.
    while t<h or a>c:
        assert t<=h+drain_bound
        regime=idx[min(t,h-1)]
        if t==h: final_queue=a-c
        mass=max(t,1) if gamma_bonus==1 else max(-np.expm1(t*lg)/(1-gamma_bonus),1.)
        logmass=np.log(mass);bonus=c1*100*np.sqrt(logmass)
        if t<h:
            trace[t]=a-c
            if t%SAMPLE==0:
                # Exercise 3: pre-dispatch raw estimation error for each known pair.
                for i in range(n):
                    for j in range(m):
                        if not oracle and count[i,j]>=1e-20:
                            errors[t//SAMPLE,i,j]=abs(total[i,j]/count[i,j]-means[regime[i,j]])
                        masses[t//SAMPLE,i,j]=count[i,j]
                        if not oracle and count[i,j]>=1e-20 and bcount[i,j]>=1e-20:
                            raw=bonus/np.sqrt(bcount[i,j]);bs[t//SAMPLE,i,j,0]=raw
                            bs[t//SAMPLE,i,j,1]=min(raw,max(total[i,j]/count[i,j]-1.,0.))
                            bs[t//SAMPLE,i,j,2]=bcount[i,j]
        for i in range(n):
            if t<h and arr[t,i]:
                fifo[i,tail[i]]=t;tail[i]+=1;a+=1
                if t>=h//2: ca+=1
        # Select using total Q at slot start. Paper permits idle selections.
        for j in range(m):
            if remaining[j]>0: continue
            k=initial[j] if t==0 else 0;best=-1.;true_best=-1.;true_k=0
            if t>0:
                for i in range(n):
                    if oracle: denom=means[regime[i,j]]
                    elif count[i,j]<1e-20 or bcount[i,j]<1e-20: denom=1. # unseen pair optimistic prior
                    else: denom=max(total[i,j]/count[i,j]-bonus/np.sqrt(bcount[i,j]),1.)
                    score=q[i]/denom
                    if score>best: best=score;k=i
                    if t<h:
                        ts=q[i]/means[regime[i,j]]
                        if ts>true_best: true_best=ts;true_k=i
            if t>0 and t<h and true_best>0:
                phase=0 if t<h//3 else 1 if t<h//2 else 2 if t<2*h//3 else 3
                group=0 if j==0 else 1
                selected=q[k]/means[regime[k,j]]
                decisions[phase,group,0]+=1
                decisions[phase,group,1]+=(1. if k!=true_k else 0.)
                decisions[phase,group,2]+=max(0.,1.-selected/true_best)
                if head[k]!=tail[k]:
                    decisions[phase,group,3]+=1
                    decisions[phase,group,4]+=means[regime[k,j]]
                    decisions[phase,group,5]+=(1. if selected<true_best-1e-12 else 0.)
            if head[k]==tail[k]: continue
            born[j]=fifo[k,head[k]];head[k]+=1;chosen[j]=k
            u=uniform[t,j] if t<h else np.random.random()
            s=np.searchsorted(cdf[regime[k,j]],u,side='right')+1
            duration[j]=s;remaining[j]=s
        for i in range(n):
            if t<h and arr[t,i]: q[i]+=1
            for j in range(m):
                count[i,j]*=gamma_mean;total[i,j]*=gamma_mean;bcount[i,j]*=gamma_bonus
        for j in range(m):
            if remaining[j]==0: continue
            remaining[j]-=1
            if remaining[j]==0:
                i=chosen[j];s=duration[j];w=weights[s-1]
                count[i,j]+=w;total[i,j]+=w*s;bcount[i,j]+=bweights[s-1];q[i]-=1;c+=1
                if born[j]>=h//2: delays[cd]=t-born[j]+1;cd+=1
        assert q.sum()==a-c
        for i in range(n): assert q[i]>=0 and head[i]<=tail[i]
        t+=1
    assert cd==ca and a==c
    return trace,delays[:cd],ca,cd,a,c,errors,masses,t-h,final_queue,bs,decisions


def run_ablation(h,seed,gamma_mean,gamma_bonus,env,c1=.01,oracle=False):
    lam,idx=env
    rng=np.random.default_rng(seed)
    arr=rng.random((h,N))<lam;uniform=rng.random((h,N));initial=rng.integers(N,size=N)
    cdf,means=service_tables()
    return simulate_ablation(arr,uniform,initial,idx,cdf,means,gamma_mean,gamma_bonus,c1,oracle,seed%2**32)
