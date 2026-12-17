"""Run the paper's checks and experiments from a repository checkout."""
from pathlib import Path
import argparse
import subprocess
import sys
ROOT=Path(__file__).resolve().parent
# Closed-form checks and analyses for Sections 4.1 and 5.2 and Appendices J to M;
# `analyses` runs all of them in this order.
ANALYSES={'instance-bound':['instance_lower_bound.py'],'variance-ratio':['variance_ratio.py'],
          'worked-example':['worked_example.py'],'label-cost':['cost_accounting.py'],
          'small-budgets':['small_pool_budgets.py'],'judges':['judge_evaluation.py'],
          'sal-curve':['sal_curve_values.py']}

def run(script,*args):
    command=[sys.executable,str(ROOT/'experiments'/script),*map(str,args)]
    print(' '.join(command),flush=True)
    subprocess.run(command,cwd=ROOT,check=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['quick','figures','tables','budget-tables','budget-explicit','prepare-small','prepare-wmt','prepare-sal','prepare-large','audit','allocation','pool','prediction','scaling','cost','lower-simulation','theory','budget-prepare','budget-run','large-prepare','large-point','large-budget','analyses',*ANALYSES])
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--kind',default='existing',choices=['existing','wmt','1024','2048'])
    p.add_argument('--case',default='')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.stage=='quick':run('quickcheck.py')
    elif a.stage=='figures':run('plot_main_figures.py')
    elif a.stage=='tables':run('large_pool_tables.py')
    elif a.stage=='budget-tables':run('summarize_budget_explicit.py')
    elif a.stage=='budget-explicit':run('budget_explicit_allocations.py','--index',a.index)
    elif a.stage=='prepare-small':
        run('acquire_data.py','small')
        sys.path.insert(0,str(ROOT/'experiments'))
        from corpus_utils import cases
        import numpy as np
        values={name:Y for name,_,Y,_ in cases()}
        sal=ROOT/'results/sal_labels/sal_arrays.npz'
        if sal.exists():values['SAL_256']=np.load(sal)['Y']
        folder=ROOT/'results/prepared';folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/'existing_arrays.npz',**values)
        print('Prepared',len(values),'settings.')
    elif a.stage=='prepare-wmt':run('acquire_data.py','wmt');run('prepare_wmt.py')
    elif a.stage=='prepare-sal':
        run('acquire_data.py','sal256');run('check_sal_outcomes.py')
        run('acquire_data.py','sal-large')
        for L in [1024,2048]:run('check_large_sal.py','--L',L,'--workers',a.workers)
        run('prepare_small_pools.py')
    elif a.stage=='prepare-large':
        run('acquire_data.py','large');run('prepare_large_pools.py','rlh')
        run('prepare_large_pools.py','sal','--workers',a.workers);run('prepare_large_pools.py','manifest')
    elif a.stage=='audit':run('audit_benchmarks.py','--kind',a.kind,'--reps',1000)
    elif a.stage=='allocation':run('allocation_comparison.py');run('allocation_comparison.py','--finite')
    elif a.stage=='pool':run('pool_comparison.py','--pool')
    elif a.stage=='prediction':
        run('score_prediction.py','--prepare');run('score_prediction.py','--case',a.case)
    elif a.stage=='scaling':run('pool_scaling.py')
    elif a.stage=='cost':run('input_cost.py')
    elif a.stage=='lower-simulation':run('lower_bound_simulation.py')
    elif a.stage=='theory':
        run('sequential_lower_bound.py')
        run('lower_bound_checks.py');run('lower_bound_independent.py')
        run('allocation_comparison.py','--theory')
    elif a.stage=='budget-prepare':run('budget_selection.py','prepare')
    elif a.stage=='budget-run':run('budget_selection.py','run','--indices',a.index,'--workers',1)
    elif a.stage=='large-prepare':run('large_pool_experiments.py','prepare')
    elif a.stage=='large-point':run('large_pool_experiments.py','point','--index',a.index)
    elif a.stage=='large-budget':run('large_pool_experiments.py','heldout','--index',a.index)
    elif a.stage=='analyses':
        for scripts in ANALYSES.values():
            for script in scripts:run(script)
    elif a.stage in ANALYSES:
        for script in ANALYSES[a.stage]:run(script)
if __name__=='__main__':main()
