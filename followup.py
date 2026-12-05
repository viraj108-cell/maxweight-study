"""Run the V3 preference-swap extension using the V2 seed set."""
import argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from experiments import one,write_csv,GAMMAS
from simulator import run,gradual_capacity,worst_capacity

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--runs',type=int,default=30);p.add_argument('--seed',type=int,default=20261214);p.add_argument('--out',type=Path,default=Path('followup'));a=p.parse_args()
    out=a.out;out.mkdir(exist_ok=True,parents=True);seeds=list(range(a.seed,a.seed+a.runs));h=60000
    tasks=[(s,load,p,g,seeds,h) for s,loads in [('local_swap',[.7,.85,.95]),('gradual',[.85,.95])] for load in loads for p,g in [(f'{g:g}',g) for g in GAMMAS]+[('Oracle',1.)]]
    print('Capacities',worst_capacity('local_swap'),gradual_capacity(h),flush=True)
    run('stationary',10,0,.999);rows=[];summary=[];curves={};diag={};pairs={};counts={}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for sub,r,q,e,p,n in pool.map(one,tasks):
            rows+=sub;summary.append(r);k=f"{r['scenario']}__{r['load']}__{r['policy']}";curves[k]=q;diag[k]=e;pairs[k]=p;counts[k]=n
            write_csv(out/'per_run.csv',rows);write_csv(out/'summary.csv',summary)
    for name,data in [('sampled_queue_traces',curves),('estimator_traces',diag),('estimator_pair_mae',pairs),('estimator_pair_seed_counts',counts)]:np.savez_compressed(out/(name+'.npz'),**data)
    (out/'config.json').write_text(json.dumps(dict(seeds=seeds,horizon=h,scenarios={'local_swap':[.7,.85,.95],'gradual':[.85,.95]},policies=list(GAMMAS)+['Oracle'],load_definition='minimum static capacity across actual quantized regimes',c1=.01,drain='same as V2'),indent=2))
if __name__=='__main__':main()
