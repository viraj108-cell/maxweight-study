"""Generate V3 paired contrasts and figures from V2 and follow-up raw results."""
import argparse,csv
from pathlib import Path
from collections import defaultdict
import numpy as np
from experiments import interval,write_csv,GAMMAS,plt,SAMPLE

def read(path):
    with path.open() as f:return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=Path('results'));p.add_argument('--out',type=Path,default=Path('followup'));a=p.parse_args();out=a.out
    original=read(a.base/'per_run.csv');new=read(out/'per_run.csv');rows=original+new;groups=defaultdict(dict)
    for r in rows:
        assert r['total_arrivals']==r['total_completed'] and r['cohort_arrivals']==r['cohort_completed']
        if r['policy']=='Oracle':continue
        key=r['scenario'],r['load'],float(r['gamma']);assert r['seed'] not in groups[key];groups[key][r['seed']]=r
    contrasts=[];individual=[]
    for s,l in sorted({(r['scenario'],r['load']) for r in rows}):
        first=groups[s,l,1.]
        for g in (.999,.9999):
            second=groups.get((s,l,g));
            if not second:continue
            assert first.keys()==second.keys()
            metrics=['mean_queue','p99_latency','estimator_mae']
            if 'change_queue' in next(iter(first.values())):metrics+=['pre_queue','change_queue','recovery_queue']
            for metric in metrics:
                seeds=sorted(first);diff=[float(first[k][metric])-float(second[k][metric]) for k in seeds];mu,se,lo,hi=interval(diff)
                entry=dict(scenario=s,load=l,gamma_a=1.,gamma_b=g,metric=metric)
                contrasts.append(dict(**entry,runs=len(seeds),difference=mu,se=se,ci_low=lo,ci_high=hi));individual.extend(dict(**entry,seed=k,difference=d) for k,d in zip(seeds,diff))
    write_csv(out/'paired_summary.csv',contrasts);write_csv(out/'paired_per_seed.csv',individual)
    summary=read(out/'summary.csv');traces=np.load(out/'sampled_queue_traces.npz');errors=np.load(out/'estimator_pair_mae.npz')
    for metric,label in [('mean_queue','Mean backlog (jobs)'),('p99_latency','Mean per-run p99 (slots)')]:
        fig,axs=plt.subplots(1,2,figsize=(11,4.5))
        for ax,s in zip(axs,('local_swap','gradual')):
            for l in sorted({r['load'] for r in summary if r['scenario']==s}):
                by={float(r['gamma']):r for r in summary if r['scenario']==s and r['load']==l and r['policy']!='Oracle'};v=[by[g] for g in GAMMAS];y=np.array([float(r[metric]) for r in v]);lo=np.array([float(r[metric+'_lo']) for r in v]);hi=np.array([float(r[metric+'_hi']) for r in v]);ax.errorbar(range(6),y,yerr=np.array([y-np.maximum(.01,lo),hi-y]),marker='o',capsize=3,label=f'{float(l):.0%} load')
            ax.set_yscale('log');ax.set_xticks(range(6),['.99','.995','.999','.9995','.9999','1']);ax.set(xlabel='Discount factor γ',ylabel=label,title=s.replace('_',' ').title());ax.grid(alpha=.2);ax.legend()
        fig.tight_layout();fig.savefig(out/f'sweep_{metric}.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(3,1,figsize=(9,8),sharex=True)
    for ax,l in zip(axs,('0.70','0.85','0.95')):
        ax.axvspan(20000,40000,color='gray',alpha=.13,label='Swap active')
        for g in ('0.999','0.9999','1','Oracle'):
            v=traces[f'local_swap__{l}__{g}'];x=np.arange(v.shape[1])*SAMPLE;y=v.mean(0);ax.plot(x,y,label=g,lw=1)
        ax.set(title=f'{float(l):.0%} load',ylabel='Mean jobs');ax.grid(alpha=.2)
    axs[0].legend(ncol=5,fontsize=8);axs[-1].set_xlabel('Slot');fig.tight_layout();fig.savefig(out/'swap_trace.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,1,figsize=(9,6),sharex=True)
    for ax in axs:ax.axvspan(20000,40000,color='gray',alpha=.13)
    diagnostic=[]
    for l in ('0.70','0.85','0.95'):
        for g in ('0.999','0.9999','1'):
            v=errors[f'local_swap__{l}__{g}'];diagnostic.append(dict(load=l,gamma=g,changed_server_mae=float(np.nanmean(v[200:400,:,0])),unchanged_servers_mae=float(np.nanmean(v[200:400,:,1:]))))
            if l=='0.95':
                x=np.arange(v.shape[0])*SAMPLE;axs[0].plot(x,np.nanmean(v[:,:,0],axis=1),label=g);axs[1].plot(x,np.nanmean(v[:,:,1:],axis=(1,2)),label=g)
    write_csv(out/'server_error.csv',diagnostic)
    for ax,title in zip(axs,('Changed server 0','Unchanged servers 1–9')):ax.set(title=title,ylabel='Raw mean estimate MAE (slots)');ax.legend();ax.grid(alpha=.2)
    axs[-1].set_xlabel('Slot');fig.suptitle('95% load: swap active in shaded region');fig.tight_layout();fig.savefig(out/'server_error.png',dpi=160);plt.close(fig)
    keys={(r['scenario'],r['load'],r['policy'],r['seed']) for r in rows};assert len(keys)==len(rows);assert len(new)==len(summary)*len(groups['local_swap','0.70',1.]);assert all(int(r['runs'])==len(groups['local_swap','0.70',1.]) for r in summary)
    (out/'validation.txt').write_text(f'{len(new)} new runs across {len(summary)} configurations; {len(original)} V2 runs reused; {len(rows)} distinct run keys.\nAll total and second-half cohort arrivals equal completions.\nAll paired comparisons use identical seed sets.\n')
if __name__=='__main__':main()
