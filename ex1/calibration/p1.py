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
        key=hashlib.sha256(json.dumps(['native-moe-v6',p,w],sort_keys=True).encode()).hexdigest()[:16]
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
    parser.add_argument('--dramsys',choices=['shared','private'],
                        help='use detailed DDR4 timing with one shared or per-core controller')
    parser.add_argument('--attn-tp',nargs='+',type=int,
                        help='dedicated attention cores, contiguous Q heads, replicate KV when TP exceeds KV heads')
    parser.add_argument('--ep',type=int,nargs='+',help='dedicated expert core IDs')
    parser.add_argument('--ep-policy',choices=['round-robin','block'])
    parser.add_argument('--ep-map',type=Path,help='JSON array of physical core IDs per expert, or one array per layer')
    parser.add_argument('--tp-layout',choices=['auto','owner'],default='auto',
                        help='propagate compatible shards or materialize each TP result on the owner')
    parser.add_argument('--tp-reduce',choices=['central','tree','ring-all-reduce','reduce-scatter'],
                        default='central',help='collective for attention and FFN TP row projections')
    parser.add_argument('--ffn-tp-map',type=Path,help='JSON array of ordered worker IDs per physical layer, 2-16 per group')
    parser.add_argument('--ffn-tp',nargs='+',type=int,help='dedicated cores for equal FFN intermediate shards (2-16)')
    parser.add_argument('--profile',type=Path,help='JSON overrides for the model and placement')
    parser.add_argument('--depth',nargs='+',type=int)
    parser.add_argument('--prompts',nargs='+',type=int)
    parser.add_argument('--token-ids',type=Path,
                        help='JSON [IDs] or [[IDs], ...] per request, including decode inputs')
    parser.add_argument('--decode',type=int,help='last N IDs per request are decode inputs (default 0 with --token-ids, otherwise 1)')
    parser.add_argument('--routes',type=Path,help='complete trace, 1..E distinct expert IDs per token, overriding expert_cycle')
    parser.add_argument('--kv-block-tokens',type=int,default=0,help='history tokens per KV block (0 for contiguous)')
    parser.add_argument('--kv-move',type=int,nargs=4,action='append',metavar=('REQUEST','STEP','LAYER','CORE'),
                        help='move KV and its attention owner before a decode step, repeatable, zero-based except step starts at 1')
    parser.add_argument('--inverse',choices=['ideal','fused','separate'],default='fused',
                        help='expert return ordering: free baseline, indexed combine (default), or separate gather')
    parser.add_argument('--index-ops',type=int,default=1,
                        help='estimated VEC address operations per returned row (ignored for ideal)')
    parser.add_argument('--router-cost',default='legacy',
                        help='legacy (sigmoid + successive maxima), none, or JSON file with per_token/per_score/per_assignment rates, e.g. {"per_score":{"vec":1,"sfu":2}}. Projection, I/O and --normalize are separate.')
    parser.add_argument('--normalize',action='store_true',help='model L1 normalization of selected scores separately')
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
        if a.dramsys:p['dramsys']=a.dramsys
        if a.ffn_tp_map:
            if a.ffn_tp or a.ep:raise ValueError('choose one FFN TP map, global TP group or EP')
            groups=load(a.ffn_tp_map)
            if not isinstance(groups,list) or len(groups)!=m['num_layers']:
                raise ValueError('expected one FFN TP group per physical layer')
            for ranks in groups:
                if (not isinstance(ranks,list) or not 2<=len(ranks)<=16 or
                    any(type(c)!=int or not 0<=c<p['grid']**2 or c in p['cores'] for c in ranks)
                    or len(set(ranks))!=len(ranks) or m['expert_inter_dim']%len(ranks)):
                    raise ValueError('invalid FFN TP layer group')
            p.update(ffn_tp_map=groups,ffn_tp=list(dict.fromkeys(c for ranks in groups for c in ranks)))
        if a.ffn_tp:
            ranks=a.ffn_tp
            if (not 2<=len(ranks)<=16 or len(set(ranks))!=len(ranks)
                or set(ranks)&set(p['cores']) or min(ranks)<0 or max(ranks)>=p['grid']**2
                or m['expert_inter_dim']%len(ranks)):
                raise ValueError('FFN TP requires 2-16 distinct dedicated mesh cores dividing expert_inter_dim')
            p['ffn_tp']=ranks
        if a.ep:
            ranks=a.ep
            if (a.ffn_tp or not 2<=len(ranks)<=16 or len(set(ranks))!=len(ranks)
                or min(ranks)<0 or max(ranks)>=p['grid']**2 or set(ranks)&set(p['cores']+(a.attn_tp or []))):
                raise ValueError('EP requires 2-16 dedicated cores and excludes FFN TP')
            if a.ep_map and a.ep_policy:raise ValueError('choose --ep-policy or --ep-map')
            from fullsweep import expert_placement
            p['ep']=ranks
            placement=load(a.ep_map) if a.ep_map else None
            if a.ep_map and placement is None:raise ValueError('empty expert map')
            p['expert_map']=expert_placement(m['num_layers'],m['num_experts'],ranks,
                 a.ep_policy or 'round-robin',placement)
        elif a.ep_policy or a.ep_map:raise ValueError('supply --ep cores')
        if a.attn_tp:
            ranks=a.attn_tp
            d=len(ranks); kv=m['num_kv_heads']
            if (not 2<=d<=16 or len(set(ranks))!=d or min(ranks)<0 or max(ranks)>=p['grid']**2
                or set(ranks)&set(p['cores']+p.get('ffn_tp',[])) or m['num_heads']%d
                or max(d,kv)%min(d,kv)):
                raise ValueError('attention TP needs distinct dedicated cores, equal Q shards and whole KV groups')
            p['attn_tp']=ranks
        p.update(kv_block=a.kv_block_tokens,kv_moves=a.kv_move or [])
        p['tp_layout']=a.tp_layout
        if a.tp_reduce!='central':
            if not (p.get('ffn_tp') or a.attn_tp):raise ValueError('--tp-reduce requires a TP group')
            p['tp_reduce']=a.tp_reduce
        routes=load(a.routes) if a.routes else None
        if a.routes and not isinstance(routes,list):raise ValueError('expected a JSON route array')
        if a.routes and a.experts:raise ValueError('choose --routes or --experts')
        if a.routes:p['expert_cycle']=[]
        if p['expert_cycle'] and a.experts:raise ValueError('choose expert_cycle or --experts')
        ids=None
        if a.decode is None:a.decode=0 if a.token_ids else 1
        if a.token_ids:
            ids=load(a.token_ids)
            if not isinstance(ids,list) or not ids:raise ValueError('expected a nonempty JSON array')
            if not isinstance(ids[0],list):ids=[ids]
            if any(not isinstance(row,list) or len(row)<=a.decode for row in ids):
                raise ValueError('each request needs at least one prefill ID plus all decode IDs')
            if a.prompts is None:a.prompts=[len(row)-a.decode for row in ids]
        elif a.prompts is None:a.prompts=[2]
        cost=a.router_cost if a.router_cost in ("none","legacy") else load(Path(a.router_cost))
        jobs=[plan(p,d,a.prompts,a.decode,a.experts or list(range(m['num_activated_experts'])),a.reverse,ids,routes,a.normalize,cost,a.inverse,a.index_ops)
              for d in dict.fromkeys(a.depth or [m['loop_times']])]
    except (ValueError,OSError) as e:parser.error(str(e))
    for w,expected in jobs:
        print({k:v for k,v in w.items() if k not in ("token_ids","routes")},expected,flush=True)
        execute(p,mapping,w,expected,a.timeout,a.plan)
if __name__=='__main__':main()
