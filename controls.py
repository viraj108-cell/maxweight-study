"""Matched stationary controls and 2x2 mean/bonus discounting ablation."""
import argparse,json,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from simulator import BASE,static_capacity,worst_capacity,environment,run,SAMPLE
from ablation_simulator import run_ablation
from experiments import GAMMAS,interval,write_csv,nm
H=60000
D=.999

def make_env(s,load,h=H):
    cap=static_capacity(BASE) if s=='stationary_own' else worst_capacity('local_swap')
    lam,idx=environment('local_swap' if s=='local_swap' else 'stationary',h,h//2)
    return (load*cap,idx),cap

def one(task):
    s,load,gm,gb,oracle,seeds,h=task;env,cap=make_env(s,load,h);rows=[];diag=[]
    policy='Oracle' if oracle else f'{gm:g}/{gb:g}'
    for seed in seeds:
        q,d,a,c,aa,cc,e,m,drain,final,bs,ds=run_ablation(h,seed,gm,gb,env,oracle=oracle)
        row=dict(scenario=s,load=load,arrival_rate=env[0],reference_capacity=cap,stationary_capacity=static_capacity(BASE),policy=policy,gamma_mean=gm,gamma_bonus=gb,seed=seed,horizon=h,mean_queue=q[h//2:].mean(),pre_queue=q[:h//3].mean(),change_queue=q[h//3:2*h//3].mean(),recovery_queue=q[2*h//3:].mean(),p99_latency=np.quantile(d,.99,method='higher'),cohort_arrivals=a,cohort_completed=c,total_arrivals=aa,total_completed=cc,drain_slots=drain,final_queue=final)
        # Diagnostics by phase, server group; group 0 is designated server 0 even under stationary controls.
        for phase,sl,dd in [('swap',slice(h//3//SAMPLE,2*h//3//SAMPLE),ds[1:3].sum(0)),('second',slice(h//2//SAMPLE,None),ds[2:4].sum(0))]:
            for group,j in [('server0',slice(0,1)),('others',slice(1,None))]:
                gi=0 if group=='server0' else 1;z=dd[gi];prefix=f'{phase}_{group}_'
                for k,v in [('mae',e[sl,:,j]),('mean_count',m[sl,:,j]),('raw_bonus',bs[sl,:,j,0]),('effective_bonus',bs[sl,:,j,1]),('bonus_count',bs[sl,:,j,2])]:row[prefix+k]=float(nm(v))
                for k,v in [('decision_count',z[0]),('mismatch',z[1]/max(z[0],1)),('score_shortfall',z[2]/max(z[0],1)),('dispatches',z[3]),('selected_true_service',z[4]/max(z[3],1)),('strict_suboptimal',z[5]/max(z[0],1))]:row[prefix+k]=v
        rows.append(row)
    print(s,load,policy,round(np.mean([r['mean_queue'] for r in rows]),3),flush=True)
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=int,default=30);p.add_argument('--workers',type=int,default=4);p.add_argument('--seed',type=int,default=20261214);p.add_argument('--out',type=Path,default=Path('controls'));args=p.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True);seeds=list(range(args.seed,args.seed+args.runs));tasks=[]
    for s,loads in [('stationary_matched',[.7,.85,.95]),('stationary_own',[.95]),('local_swap',[.7,.85,.95])]:
        for load in loads:
            policies=[(g,g,False) for g in GAMMAS]+[(1.,1.,True)] if s!='local_swap' else [(D,D,False),(1.,1.,False)]
            if s=='local_swap' or load==.95:policies +=[(D,1.,False),(1.,D,False)]
            tasks.extend((s,load,gm,gb,o,seeds,H) for gm,gb,o in policies)
    # Warm both JIT variants before forking; check diagonal full output against original.
    for gm in [D,1.]:
        env,_=make_env('local_swap',.95,1200);x=run('local_swap',1200,seeds[0],gm,env=env);y=run_ablation(1200,seeds[0],gm,gm,env)
        for a,b in zip(x,y[:10]):np.testing.assert_array_equal(a,b)
    print('diagonal exact; tasks',len(tasks),flush=True)
    (out/'config.json').write_text(json.dumps(dict(seeds=seeds,horizon=H,policies='diagonal six + oracle for stationary; 2x2 .999/1 for swap at all loads and stationary at both 95% controls',capacity_baseline=static_capacity(BASE),capacity_swap=worst_capacity('local_swap'),c1=.01,diagnostics='sampled pair means every 100 slots; all free decisions with positive true MaxWeight score; mismatch includes ties, strict_suboptimal excludes ties',drain='same as V3',ci='pointwise paired Student-t, no multiplicity correction'),indent=2))
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(one,t) for t in tasks]):
            rows+=f.result();write_csv(out/'per_run.csv',rows)
    assert len(rows)==len(tasks)*len(seeds)
    assert all(r['total_arrivals']==r['total_completed'] and r['cohort_arrivals']==r['cohort_completed'] for r in rows)
    rows.sort(key=lambda r:(r['scenario'],r['load'],r['policy'],r['seed']));write_csv(out/'per_run.csv',rows)
if __name__=='__main__':main()
