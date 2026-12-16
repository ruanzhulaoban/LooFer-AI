"""Run the same looped-MoE execution engine with different job configurations."""
import argparse,hashlib,json,sys
from pathlib import Path
from profile14 import load,save,sha
from profile14 import profile,plan,ROOT

def execute(p,mapping,w,expected,timeout,plan_only=False,folder=None):
    import fullsweep as sim
    from fullcheck import check
    nodes,assignment,job,edges=sim.compile_job(p,w,mapping)
    print(dict(expected,operators=len(nodes),placement=assignment,transfers=len(edges)),flush=True)
    if plan_only:return
    if folder is None:
        if sys.platform!='linux':raise SystemExit('Use WSL to run SystemC or pass --plan')
        key=hashlib.sha256(json.dumps([p,w],sort_keys=True).encode()).hexdigest()[:16]
        folder=ROOT/'native_runs'/key
        folder.mkdir(exist_ok=True,parents=True)
        save(folder/'status.json',dict(state='pending',workload=w))
        save(folder/'inputs.json',dict(profile=p,workload=w))
        save(folder/'graph.json',nodes)
        save(folder/'placement.json',dict(assignment=assignment,edges=edges))
        sim.run(folder,job,p,timeout)
    metrics=check(folder,nodes,job,edges,w,p,expected)
    save(folder/'verified.json',dict(metrics=metrics,signature=load(folder/'result.json')['sig'],
                                      checker=sha(ROOT/'fullcheck.py')))
    save(folder/'status.json',dict(state='verified',result=sha(folder/'verified.json')))
    print('verified',folder,metrics,flush=True)

def recheck(root):
    from profile14 import layout
    data=load(root/'inputs.json')
    p,w=data['profile'],data['workload']
    _,expected=plan(p,**w)
    execute(p,layout(p['model'])[0],w,expected,None,folder=root)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recheck',type=Path,help='verify an existing run directory without SystemC')
    parser.add_argument('--cores',type=int,nargs='+',help='override the ordered pool of mesh core IDs')
    parser.add_argument('--profile',type=Path,help='JSON overrides for the model and placement')
    parser.add_argument('--depth',nargs='+',type=int)
    parser.add_argument('--prompts',nargs='+',type=int,default=[2])
    parser.add_argument('--decode',type=int,default=1)
    parser.add_argument('--experts',type=int,nargs='+')
    parser.add_argument('--reverse',action='store_true')
    parser.add_argument('--plan',action='store_true',help='print counts without running SystemC')
    parser.add_argument('--timeout',type=int,default=240,help='seconds per job')
    a=parser.parse_args()
    if a.recheck:return recheck(a.recheck)
    if a.timeout<1:parser.error('timeout must be positive')
    try:
        p,mapping=profile(a.profile)
        if a.cores:
            if any(i<0 or i>=p['grid']**2 for i in a.cores) or not set(p['placement'].values())<=set(a.cores):
                raise ValueError('invalid core override')
            p['cores']=a.cores
        m=p['model']
        if p['expert_cycle'] and a.experts:raise ValueError('choose expert_cycle or --experts')
        jobs=[plan(p,d,a.prompts,a.decode,a.experts or list(range(m['num_activated_experts'])),a.reverse)
              for d in dict.fromkeys(a.depth or [m['loop_times']])]
    except (ValueError,OSError) as e:parser.error(str(e))
    for w,expected in jobs:
        print(w,expected,flush=True)
        execute(p,mapping,w,expected,a.timeout,a.plan)
if __name__=='__main__':main()
