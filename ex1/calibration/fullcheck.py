"""Verify per-operator completion and core boundaries against the logical graph."""
from collections import Counter
import re
from profile14 import load,sha

def check(folder,nodes,job,edges,w,p,expected):
    result=load(folder/'result.json')
    log=folder/'run.log'
    if result['sig'][-1]!=sha(log) or load(folder/'workload.json')!=job:
        raise ValueError('checkpoint mismatch')
    events=[]
    sent=[];received=[]
    for line in log.read_text(errors='replace').splitlines():
        if line.startswith('EVENT '):
            events.append(tuple(map(int,line.split()[1:])))
        elif 'end send primitive SEND_DATA' in line:
            sent.append(int(re.search(r'Core (\d+)',line)[1]))
        elif 'end recv primitive RECV_DATA' in line:
            received.append(int(re.search(r'Core (\d+)',line)[1]))
    if sent!=[e['src'] for e in edges] or received!=[e['dst'] for e in edges]:
        raise ValueError('native SEND/RECV boundary mismatch')
    mapped={op['id']:(c['id'],op) for c in job['chips'][0]['cores']
            for item in c['worklist'] for op in item['prims']}
    if not len(events)==len(nodes)==len(mapped):
        raise ValueError(f'expected {len(nodes)} operator events, got {len(events)}')
    totals=Counter()
    for n,event in zip(nodes,events):
        i,core,ops,sfu,vec,cold,hits,read,write=event
        target,op=mapped[n['id']]
        if (i,core,ops,sfu,vec,read,write)!=(n['id'],target,2*n['mac'],n['sfu'],n['vec'],n['kv_read'],n['kv_write']):
            raise ValueError(f"operator mismatch at {n['id']} {n['op']}")
        if cold+hits!=sum(size for _,size in op['weights']) or (hits and not p['retain']):
            raise ValueError(f'weight mismatch at {i}')
        totals.update(mac=ops//2,kv_read=read,kv_write=write,loaded_B=cold,hit_B=hits,
                      layers=int(n['op']=='ffn_add'),rounds=int(n['op']=='inject'))
    for key in ('layers','rounds','kv_write'):
        if totals[key]!=expected[key]:raise ValueError(f'{key} mismatch')
    m=p['model'];h=m['model_dim'];k=m['head_dim']*m['num_kv_heads']
    # Independent formulas for dense projections, causal attention, routed MLPs and last logits.
    ref=0
    layers=m['num_layers']+(w['depth']-1)*m['huginn_recurrent_layers']
    linear=h*(2*h+2*k+m['num_experts']+3*m['num_activated_experts']*m['expert_inter_dim'])
    for prompt in w['prompts']:
        tokens=prompt+w['decode']
        ref+=layers*(tokens*linear+h*tokens*(tokens+1))
        ref+=w['depth']*tokens*h*h+(1+w['decode'])*h*m['vocab_size']
    if totals['mac']!=ref:raise ValueError('graph MAC checksum mismatch')
    return dict(totals,operators=len(events),cores=len(job['chips'][0]['cores']),
                transfers=len(edges),activation_B=sum(e['bytes'] for e in edges if e['kind']=='activation'),
                control_B=sum(e['bytes'] for e in edges if e['kind']=='control'))
