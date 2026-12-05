"""Seeded load sweeps, full-cohort latency and paired Student-t intervals."""
import argparse,csv,json,warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import t as student_t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from simulator import environment,run,worst_capacity,gradual_capacity,SAMPLE
GAMMAS=(.99,.995,.999,.9995,.9999,1.)

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def nm(x,axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);return np.nanmean(x,axis=axis)

def interval(v):
    v=np.asarray(v);mu=float(v.mean());se=float(v.std(ddof=1)/np.sqrt(len(v)));d=float(student_t.ppf(.975,len(v)-1)*se)
    return mu,se,mu-d,mu+d

def one(task):
    s,load,p,g,seeds,h=task;env=environment(s,h,h//2,load);cap=gradual_capacity(h) if s=='gradual' else worst_capacity(s) if s in ('isolated','contention','local_swap') else np.nan
    label='base' if load is None else f'{load:.2f}';sub=[];traces=[];diagnostics=[];pair_sum=None;pair_n=None
    for seed in seeds:
        q,d,a,c,aa,cc,e,m,drain,final=run(s,h,seed,g,oracle=p=='Oracle',env=env)
        traces.append(q[::SAMPLE]);mae=nm(e,axis=(1,2));coverage=np.isfinite(e).mean(axis=(1,2));mass=m.mean(axis=(1,2));diagnostics.append(np.stack((mae,coverage,mass),axis=-1))
        if pair_sum is None:pair_sum=np.zeros_like(e,dtype=np.float64);pair_n=np.zeros_like(e,dtype=np.int32)
        valid=np.isfinite(e);pair_sum+=np.where(valid,e,0);pair_n+=valid
        sub.append(dict(scenario=s,load=label,arrival_rate=env[0],worst_capacity=cap,actual_load=env[0]/cap,policy=p,gamma=g,seed=seed,horizon=h,mean_queue=float(q[h//2:].mean()),pre_queue=float(q[:h//3].mean()),change_queue=float(q[h//3:2*h//3].mean()),recovery_queue=float(q[2*h//3:].mean()),p99_queue=float(np.quantile(q[h//2:],.99)),p99_latency=float(np.quantile(d,.99,method='higher')) if d.size else np.nan,cohort_arrivals=a,cohort_completed=c,total_arrivals=aa,total_completed=cc,final_queue=final,drain_slots=drain,peak_queue=int(q[h//2:].max()),estimator_mae=float(nm(mae[len(mae)//2:])),estimator_coverage=float(coverage[len(mae)//2:].mean()),discounted_count=float(mass[len(mae)//2:].mean())))
    r={k:sub[0][k] for k in ('scenario','load','arrival_rate','worst_capacity','actual_load','policy','gamma')};r['runs']=len(seeds)
    for key in ('mean_queue','pre_queue','change_queue','recovery_queue','p99_queue','p99_latency','final_queue','drain_slots','peak_queue','estimator_mae','estimator_coverage','discounted_count'):
        r[key],r[key+'_se'],r[key+'_lo'],r[key+'_hi']=interval([z[key] for z in sub])
    pair_mean=np.divide(pair_sum,pair_n,out=np.full_like(pair_sum,np.nan),where=pair_n>0).astype(np.float32)
    print(s,label,p,round(r['mean_queue'],2),flush=True)
    return sub,r,np.array(traces),np.array(diagnostics),pair_mean,pair_n.astype(np.uint16)

def experiment(out,seeds,horizon,ext,workers):
    out.mkdir(parents=True,exist_ok=True);rows=[];summary=[];curves={};diagnostics={};pairs={};coverage={};tasks=[]
    for s in ('stationary','switch','gradual','isolated','contention'):
        h=horizon if s in ('stationary','switch') else ext
        policies=[('Discounted UCB',.999),('UCB',1.)] if s in ('stationary','switch') else [(f'{g:g}',g) for g in GAMMAS]+[('Oracle',1.)]
        for load in ([None,.70,.85,.95] if s in ('isolated','contention') else [None]):
            for p,g in policies:tasks.append((s,load,p,g,seeds,h))
    run('stationary',10,0,.999)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for sub,r,q,e,p,n in pool.map(one,tasks):
            rows+=sub;summary.append(r);k=f"{r['scenario']}__{r['load']}__{r['policy']}";curves[k]=q;diagnostics[k]=e;pairs[k]=p;coverage[k]=n
            write_csv(out/'per_run.csv',rows);write_csv(out/'summary.csv',summary)
    for name,data in [('sampled_queue_traces',curves),('estimator_traces',diagnostics),('estimator_pair_mae',pairs),('estimator_pair_seed_counts',coverage)]:np.savez_compressed(out/(name+'.npz'),**data)
    contrasts=[];individual=[]
    for s,load in dict.fromkeys((r['scenario'],r['load']) for r in rows):
        sub=[r for r in rows if (r['scenario'],r['load'])==(s,load) and r['policy']!='Oracle'];a={r['seed']:r for r in sub if r['gamma']==1};b={r['seed']:r for r in sub if r['gamma']==.999};assert a.keys()==b.keys()
        for metric in ('mean_queue','p99_latency','estimator_mae'):
            diff=[a[k][metric]-b[k][metric] for k in sorted(a)];mu,se,lo,hi=interval(diff);contrasts.append(dict(scenario=s,load=load,metric=metric,runs=len(diff),difference=mu,se=se,ci_low=lo,ci_high=hi));individual.extend(dict(scenario=s,load=load,metric=metric,seed=k,difference=d) for k,d in zip(sorted(a),diff))
    write_csv(out/'paired_summary.csv',contrasts);write_csv(out/'paired_per_seed.csv',individual)
    for s in ('stationary','switch'):
        fig,ax=plt.subplots(figsize=(8,4.5))
        for p in ('Discounted UCB','UCB'):
            v=curves[f'{s}__base__{p}'];x=np.arange(v.shape[1])*SAMPLE;y=v.mean(0);se=v.std(0,ddof=1)/np.sqrt(len(v));floor=.01 if s=='switch' else 0
            line,=ax.plot(x,np.where(y>0,y,np.nan) if s=='switch' else y,label=p);ax.fill_between(x,np.maximum(floor,y-1.96*se),np.maximum(floor,y+1.96*se),alpha=.15,color=line.get_color())
        if s=='switch':ax.axvline(horizon//2,ls=':',color='black',label='Regime switch');ax.set_yscale('log')
        ax.set(xlabel='Time slot',ylabel='Mean total jobs in system',title=f'{s.title()} | {len(seeds)} seeds');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/f'{s}.png',dpi=160);plt.close(fig)
    for key,label in [('mean_queue','Mean total jobs'),('p99_latency','Mean per-run p99 latency (slots)')]:
        for scope in ('base','load'):
            fig,axs=plt.subplots(1,1 if scope=='base' else 2,figsize=(8,4.5) if scope=='base' else (11,4.5),squeeze=False)
            for ax,snames in zip(axs.flat,[('gradual','isolated','contention')] if scope=='base' else [('isolated',),('contention',)]):
                for s in snames:
                    for load in (['base'] if scope=='base' else ['0.70','0.85','0.95']):
                        sub=[r for r in summary if r['scenario']==s and r['load']==load and r['policy']!='Oracle'];y=np.array([r[key] for r in sub]);lo=np.array([r[key+'_lo'] for r in sub]);hi=np.array([r[key+'_hi'] for r in sub]);err=np.array([y-np.maximum(lo,.01),hi-y]);ax.errorbar(range(len(sub)),y,yerr=np.maximum(err,0),marker='o',capsize=3,label=s if scope=='base' else f'{float(load):.0%} load')
                ax.set_yscale('log');ax.set_xticks(range(6),['.99','.995','.999','.9995','.9999','1']);ax.set(xlabel='Discount factor γ',ylabel=label,title='Baseline scenarios' if scope=='base' else snames[0].title());ax.grid(alpha=.2);ax.legend()
            fig.tight_layout();fig.savefig(out/f'{"sweep" if scope=="base" else "load_sweep"}_{key}.png',dpi=160);plt.close(fig)
    for s,load in dict.fromkeys((r['scenario'],r['load']) for r in summary):
        fig,axs=plt.subplots(3,1,figsize=(9,8),sharex=True)
        for r in summary:
            if (r['scenario'],r['load'])!=(s,load) or r['policy']=='Oracle':continue
            v=diagnostics[f"{s}__{load}__{r['policy']}"];x=np.arange(v.shape[1])*SAMPLE
            for i,ax in enumerate(axs):ax.plot(x,nm(v[:,:,i],axis=0),label=f"γ={r['gamma']:g}",lw=1)
        for ax,label in zip(axs,('Known-pair MAE (slots)','Fraction of pairs observed','Mean discounted count / pair')):ax.set_ylabel(label);ax.grid(alpha=.2)
        axs[-1].set_xlabel('Time slot');axs[0].legend(ncol=3,fontsize=8);fig.suptitle(f'{s.title()} | load {load} | {len(seeds)} seeds');fig.tight_layout();fig.savefig(out/f'estimator_{s}_{load}.png',dpi=140);plt.close(fig)
    (out/'config.json').write_text(json.dumps(dict(seeds=seeds,horizon=horizon,switch=horizon//2,extension_horizon=ext,c1=.01,load_definition='fraction of worst-regime fractional allocation capacity',sample_interval=SAMPLE,drain='freeze final regime, zero arrivals, same policy',python=__import__('sys').version,numpy=np.__version__,numba=__import__('numba').__version__,scipy=__import__('scipy').__version__),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--runs',type=int,default=30);p.add_argument('--horizon',type=int,default=300000);p.add_argument('--extension-horizon',type=int,default=60000);p.add_argument('--seed',type=int,default=20261214);p.add_argument('--workers',type=int,default=1);p.add_argument('--out',type=Path,default=Path('results'));a=p.parse_args()
    if a.runs<2 or min(a.horizon,a.extension_horizon)<4 or a.workers<1:p.error('invalid runs, horizons or workers')
    experiment(a.out,list(range(a.seed,a.seed+a.runs)),a.horizon,a.extension_horizon,a.workers)
