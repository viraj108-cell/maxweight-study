"""Summarize V4 controls, paired contrasts and diagnostic plots."""
import csv
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments import interval,GAMMAS

def main():
    out=Path('controls');d=pd.read_csv(out/'per_run.csv');v3=pd.read_csv('followup/per_run.csv');keys=['scenario','load','policy','seed'];assert not d.duplicated(keys).any();assert (d.total_arrivals==d.total_completed).all() and (d.cohort_arrivals==d.cohort_completed).all()
    metrics=[k for k in d.columns if k in ['mean_queue','pre_queue','change_queue','recovery_queue','p99_latency'] or k.startswith(('swap_','second_'))];summary=[];contr=[];pairs=[]
    for (s,l),sub in d.groupby(['scenario','load']):
        for p,g in sub.groupby('policy'):
            r=dict(scenario=s,load=l,policy=p,runs=len(g),arrival_rate=g.arrival_rate.iloc[0],reference_capacity=g.reference_capacity.iloc[0],stationary_utilization=g.arrival_rate.iloc[0]/g.stationary_capacity.iloc[0]);r.update({k:g[k].mean() for k in metrics});summary.append(r)
        piv=sub.pivot(index='seed',columns='policy',values=metrics)
        base='1/1';DD='0.999/0.999';DM='0.999/1';DB='1/0.999'
        comparisons=[(f'{g:g}/{g:g}',base,'diagonal_vs_no_discount') for g in GAMMAS if g!=1 and f'{g:g}/{g:g}' in sub.policy.values]
        if DM in sub.policy.values:
            comparisons += [(DM,base,'mean_discount_only'),(DB,base,'bonus_discount_only'),(DD,DM,'bonus_discount_given_mean_discount'),(DD,DB,'mean_discount_given_bonus_discount')]
        for a,b,label in comparisons:
            for k in metrics:
                dif=piv[k][a]-piv[k][b];mu,se,lo,hi=interval(dif);contr.append(dict(scenario=s,load=l,contrast=label,policy_a=a,policy_b=b,metric=k,runs=len(dif),difference=mu,se=se,ci_low=lo,ci_high=hi));pairs.extend(dict(scenario=s,load=l,contrast=label,policy_a=a,policy_b=b,metric=k,seed=seed,difference=val) for seed,val in dif.items())
        if DM in sub.policy.values:
            for k in metrics:
                dif=piv[k][DD]-piv[k][DM]-piv[k][DB]+piv[k][base];mu,se,lo,hi=interval(dif);contr.append(dict(scenario=s,load=l,contrast='factorial_interaction',policy_a=DD+' + '+base,policy_b=DM+' + '+DB,metric=k,runs=len(dif),difference=mu,se=se,ci_low=lo,ci_high=hi));pairs.extend(dict(scenario=s,load=l,contrast='factorial_interaction',policy_a=DD+' + '+base,policy_b=DM+' + '+DB,metric=k,seed=seed,difference=val) for seed,val in dif.items())
    for l in [.7,.85,.95]:
        a=d[(d.scenario=='local_swap')&(d.load==l)].pivot(index='seed',columns='policy',values=metrics);b=d[(d.scenario=='stationary_matched')&(d.load==l)].pivot(index='seed',columns='policy',values=metrics)
        for k in ['mean_queue','change_queue','recovery_queue','p99_latency']:
            diff=(a[k]['0.999/0.999']-a[k]['1/1'])-(b[k]['0.999/0.999']-b[k]['1/1']);mu,se,lo,hi=interval(diff);contr.append(dict(scenario='swap_minus_stationary_matched',load=l,contrast='difference_in_discount_penalty',policy_a='0.999/0.999',policy_b='1/1',metric=k,runs=len(diff),difference=mu,se=se,ci_low=lo,ci_high=hi));pairs.extend(dict(scenario='swap_minus_stationary_matched',load=l,contrast='difference_in_discount_penalty',policy_a='0.999/0.999',policy_b='1/1',metric=k,seed=seed,difference=val) for seed,val in diff.items())
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False);pd.DataFrame(contr).to_csv(out/'paired_summary.csv',index=False);pd.DataFrame(pairs).to_csv(out/'paired_per_seed.csv',index=False)
    # Verify same seed, load, and diagonal policy outputs in local swap against saved V3, not merely group means.
    a=d[(d.scenario=='local_swap')&(d.gamma_mean==d.gamma_bonus)].copy();a['gamma']=a.gamma_mean;z=a.merge(v3[(v3.scenario=='local_swap')&(v3.policy!='Oracle')],on=['scenario','load','seed','gamma'],suffixes=('_new','_v3'));assert len(z)==len(a)
    for k in ['mean_queue','pre_queue','change_queue','recovery_queue','p99_latency','total_arrivals','total_completed','cohort_arrivals','cohort_completed','drain_slots','final_queue']:np.testing.assert_allclose(z[k+'_new'],z[k+'_v3'],rtol=0,atol=1e-10)
    (out/'validation.txt').write_text(f'{len(d)} runs; all jobs conserved, all second-half arrival cohorts complete.\n{len(z)} local-swap diagonal runs match V3 saved metrics (11 fields).\nNo duplicate configuration/seed rows.\n')
    s=pd.DataFrame(summary);c=pd.DataFrame(contr)
    fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained');labs=[f'{g:g}' for g in GAMMAS]
    for (sc,l),g in s[s.scenario!='local_swap'].groupby(['scenario','load']):
        ys=[g[g.policy==f'{v:g}/{v:g}'].mean_queue.iloc[0] for v in GAMMAS];axs[0].plot(labs,ys,marker='o',label=f'{sc.replace("stationary_", "")} {l:.0%}')
    for l,g in v3[(v3.scenario=='local_swap')&(v3.policy!='Oracle')].groupby('load'):
        vals=[g[g.gamma.eq(v)&g.policy.ne('Oracle')].mean_queue.mean() for v in GAMMAS];axs[1].plot(labs,vals,marker='o',label=f'swap {l:.0%}')
    for ax,title in zip(axs,['Stationary controls','V3 local preference reversal']):ax.set(yscale='log',ylabel='Mean system backlog (jobs)',xlabel='Discount factor',title=title);ax.legend();ax.grid(alpha=.2)
    fig.savefig(out/'stationary_sweep.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained');p=['1/1','0.999/1','1/0.999','0.999/0.999'];labels=['Neither','Mean only','Bonus only','Both']
    for ax,metric,title in zip(axs,['mean_queue','p99_latency'],['Mean backlog','Mean per-run p99 latency']):
        for sc in ['local_swap','stationary_matched','stationary_own']:
            g=d[(d.scenario==sc)&(d.load==.95)];vals=[interval(g[g.policy==v][metric]) for v in p];ys=np.array([v[0] for v in vals]);lo=np.array([v[2] for v in vals]);hi=np.array([v[3] for v in vals]);ax.errorbar(labels,ys,yerr=[ys-lo,hi-ys],marker='o',capsize=3,label=sc.replace('_',' '))
        ax.set(title=title,ylabel='Jobs' if metric=='mean_queue' else 'Slots');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(out/'factorial_ablation.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(13,4.5),layout='constrained');g=s[(s.scenario=='local_swap')&(s.load==.95)].set_index('policy').loc[p]
    for ax,k,title in zip(axs,['mae','raw_bonus','score_shortfall'],['Raw service-time MAE','Raw UCB bonus','Mean relative true-score shortfall']):
        x=np.arange(len(p));ax.bar(x-.18,g['swap_server0_'+k],.36,label='Server 0');ax.bar(x+.18,g['swap_others_'+k],.36,label='Other nine');ax.set_xticks(x,labels,rotation=25);ax.set_title(title);ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
    fig.savefig(out/'mechanism_diagnostics.png',dpi=160);plt.close(fig)
    print((out/'validation.txt').read_text())
    print(s[['scenario','load','policy','mean_queue','p99_latency']].to_string(index=False));print(c[(c.metric=='mean_queue')][['scenario','load','contrast','policy_a','difference','ci_low','ci_high']].to_string(index=False))
if __name__=='__main__':main()
