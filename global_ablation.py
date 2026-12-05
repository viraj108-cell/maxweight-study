"""Test decoupled discounting under global changes, matching V2/V3 settings."""
import argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
import numpy as np
from simulator import environment,run,gradual_capacity,static_capacity,BASE,SWITCH,SAMPLE
from ablation_simulator import run_ablation
from experiments import write_csv,interval,nm
POLICIES={'neither':(1.,1.),'mean_only':(.999,1.),'bonus_only':(1.,.999),'both':(.999,.999)}
SETTINGS={'switch':(300000,None),'gradual':(60000,.95)}
@lru_cache(maxsize=2)
def get_env(s):
    h,load=SETTINGS[s]
    return environment(s,h,h//2,load)

def one(task):
    s,seed,p=task;h,load=SETTINGS[s];gm,gb=POLICIES[p];env=get_env(s)
    q,d,a,c,aa,cc,e,m,drain,final,bs,ds=run_ablation(h,seed,gm,gb,env)
    assert aa==cc and a==c and len(d)==a
    begin=h//2 if s=='switch' else h//3;end=h if s=='switch' else 2*h//3
    r=dict(scenario=s,seed=seed,policy=p,gamma_mean=gm,gamma_bonus=gb,horizon=h,arrival_rate=env[0],mean_queue=float(q[h//2:].mean()),pre_queue=float(q[:begin].mean()),change_queue=float(q[begin:end].mean()),late_queue=float(q[5*h//6:].mean()),p99_latency=float(np.quantile(d,.99,method='higher')),total_arrivals=aa,total_completed=cc,cohort_arrivals=a,cohort_completed=c,drain_slots=drain,final_queue=final,second_mae=float(nm(e[h//2//SAMPLE:])),second_raw_bonus=float(nm(bs[h//2//SAMPLE:,:,:,0])),second_bonus_count=float(nm(bs[h//2//SAMPLE:,:,:,2])),second_score_shortfall=float(ds[2:4,:,2].sum()/max(ds[2:4,:,0].sum(),1)))
    return r,q[::SAMPLE]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--resume',action='store_true',help='Analyze already completed runs instead of rerunning');ap.add_argument('--runs',type=int,default=30);ap.add_argument('--seed',type=int,default=20261214);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--out',type=Path,default=Path('global_changes'));a=ap.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True);seeds=list(range(a.seed,a.seed+a.runs));assert len(seeds)>1
    for s in SETTINGS:
        h=1200;env=environment(s,h,h//2)
        for g in (1.,.999):
            x=run(s,h,seeds[0],g,env=env);y=run_ablation(h,seeds[0],g,g,env)
            for u,v in zip(x,y[:10]):np.testing.assert_array_equal(u,v)
    print('diagonals exactly match original on both short fixtures',flush=True)
    envs={s:get_env(s) for s in SETTINGS}
    (out/'config.json').write_text(json.dumps(dict(seeds=seeds,settings={s:dict(horizon=h,load=l,arrival_rate=envs[s][0],capacity=min(static_capacity(BASE),static_capacity(SWITCH)) if s=='switch' else gradual_capacity(h)) for s,(h,l) in SETTINGS.items()},policies=POLICIES,c1=.01,metric='second-half mean total jobs in system, p99 of complete second-half arrivals',drain='freeze final regime',ci='paired pointwise Student-t',sample=SAMPLE),indent=2))
    rows=[];traces={};tasks=[(s,seed,p) for s in SETTINGS for seed in seeds for p in POLICIES]
    if a.resume:
        import pandas as pd
        rows=pd.read_csv(out/'per_run.csv').to_dict('records')
        with np.load(out/'traces.npz') as z:traces={k:z[k] for k in z.files}
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for f in as_completed([pool.submit(one,t) for t in tasks]):
                r,q=f.result();rows.append(r);traces[f"{r['scenario']}__{r['policy']}__{r['seed']}"]=q
                if len(rows)%12==0:print(f'{len(rows)}/{len(tasks)}',flush=True);write_csv(out/'per_run.csv',rows)
        rows.sort(key=lambda r:(r['scenario'],r['policy'],r['seed']));write_csv(out/'per_run.csv',rows);np.savez_compressed(out/'traces.npz',**traces)
    assert len(rows)==len(tasks)
    summary=[];pairs=[];individual=[]
    for s in SETTINGS:
        data={p:{r['seed']:r for r in rows if r['scenario']==s and r['policy']==p} for p in POLICIES}
        for p in POLICIES:
            assert sorted(data[p])==seeds
            for k in ('mean_queue','pre_queue','change_queue','late_queue','p99_latency','second_mae','second_raw_bonus','second_bonus_count','second_score_shortfall','drain_slots'):
                mu,se,lo,hi=interval([data[p][seed][k] for seed in seeds]);summary.append(dict(scenario=s,policy=p,metric=k,runs=len(seeds),mean=mu,se=se,ci_low=lo,ci_high=hi))
        contrasts={'mean_only_minus_both':{'mean_only':1,'both':-1},'mean_only_minus_neither':{'mean_only':1,'neither':-1},'bonus_only_minus_neither':{'bonus_only':1,'neither':-1},'both_minus_neither':{'both':1,'neither':-1},'interaction':{'both':1,'mean_only':-1,'bonus_only':-1,'neither':1}}
        for label,weights in contrasts.items():
            for k in ('mean_queue','change_queue','late_queue','p99_latency'):
                v=[sum(w*data[p][seed][k] for p,w in weights.items()) for seed in seeds];mu,se,lo,hi=interval(v);pairs.append(dict(scenario=s,contrast=label,metric=k,runs=len(seeds),difference=mu,ci_low=lo,ci_high=hi));individual.extend(dict(scenario=s,contrast=label,metric=k,seed=seed,difference=d) for seed,d in zip(seeds,v))
    write_csv(out/'summary.csv',summary);write_csv(out/'paired_summary.csv',pairs);write_csv(out/'paired_per_seed.csv',individual)
    import pandas as pd
    old=pd.concat([pd.read_csv('results/per_run.csv'),pd.read_csv('followup/per_run.csv')],ignore_index=True);checked=0
    for r in rows:
        if r['policy'] not in ('neither','both'):continue
        s=r['scenario'];load='base' if s=='switch' else '0.95';g=r['gamma_mean'];sel=old[(old.scenario==s)&(old.load.astype(str)==load)&(old.gamma==g)&(old.seed==r['seed'])&(old.policy!='Oracle')]
        if len(sel)==0:continue
        assert len(sel)==1
        for k in ('mean_queue','p99_latency','total_arrivals','total_completed','cohort_arrivals','cohort_completed','drain_slots','final_queue'):np.testing.assert_allclose(r[k],sel.iloc[0][k],rtol=0,atol=1e-9)
        checked+=1
    if a.seed==20261214 and a.runs==30:assert checked==120
    (out/'validation.txt').write_text(f'{len(rows)} runs; all arrivals and second-half cohort jobs conserved. {checked} diagonal runs matched prior saved V2/V3 metrics. Short fixtures exact on both scenarios.\n')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(12,4.6))
    for ax,s in zip(axs,SETTINGS):
        h,_=SETTINGS[s]
        for p in POLICIES:
            v=np.stack([traces[f'{s}__{p}__{seed}'] for seed in seeds]);ax.plot(np.arange(v.shape[1])*SAMPLE,np.maximum(v.mean(0),.1),label=p.replace('_',' '))
        if s=='switch':ax.axvline(h//2,ls=':',color='black',label='switch')
        else:ax.axvspan(h/3,2*h/3,color='gray',alpha=.15,label='drift')
        ax.set(title='Global abrupt switch' if s=='switch' else 'Global gradual drift (95% load)',xlabel='Slot',ylabel='Mean total jobs (log scale)',yscale='log');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'global_ablation.png',dpi=170);plt.close(fig)
    print((out/'validation.txt').read_text(),flush=True)
if __name__=='__main__':main()
