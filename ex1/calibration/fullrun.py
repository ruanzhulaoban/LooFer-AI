"""Huginn inference graph. No core IDs, SRAM addresses, or routing decisions."""
from collections import deque,Counter


def schedule(w, policy):
    ready=deque((i,0) for i in range(len(w["prompts"])))
    if w["reverse"]:
        ready.reverse()
    while ready:
        if policy=="shortest":
            item=min(ready,key=lambda z:1 if z[1] else w["prompts"][z[0]])
        elif policy=="decode_first":
            item=min(ready,key=lambda z:not z[1])
        else:
            item=ready[0]
        ready.remove(item)
        q,s=item
        yield q,s
        if s<w["decode"]:
            ready.append((q,s+1))


def decision_cost(model,route,e,normalize):
    """Return VEC and SFU operations without choosing experts."""
    t=len(route)
    a=sum(map(len,route))
    if model=='legacy':
        vec=t*e+sum(len(row)*(2*e-len(row)-1)//2 for row in route)
        sfu=2*t*e
    else:
        rates={} if model=='none' else model
        units=dict(per_token=t,per_score=t*e,per_assignment=a)
        vec,sfu=(sum(units[key]*rate.get(kind,0) for key,rate in rates.items())
                 for kind in ('vec','sfu'))
    if normalize:
        vec+=2*a-t
        sfu+=t
    if max(vec,sfu)>=2**64:raise ValueError('router cost exceeds uint64')
    return vec,sfu


def inverse_cost(w,assignments):
    """One uint32 row offset per assignment in the logical receive buffer.
    The trace compiler prepares offsets. Charge one write and one lookup.
    """
    mode=w.get('inverse','ideal')
    if mode=='ideal':return mode,0,0
    return mode,4*assignments,w['index_ops']*assignments


def graph(m,w,cycle,policy):
    h=m["model_dim"]; k=m["head_dim"]*m["num_kv_heads"]
    f=m["expert_inter_dim"]; v=m["vocab_size"]; heads=m["num_heads"]
    e=m["num_experts"]
    pre=m["huginn_prelude_layers"]; stop=pre+m["huginn_recurrent_layers"]
    layers=m["num_layers"]; depth=w["depth"]
    traces={(r['request'],r['step'],r['round'],r['layer']):r['ids'] for r in w.get('routes',[])}
    nodes=[]
    sequence=list(schedule(w,policy))
    for turn,(q,step) in enumerate(sequence):
        t=1 if step else w["prompts"][q]
        history=(w["prompts"][q]+step-1) if step else 0
        n=t*h
        pairs=t*(2*history+t+1)//2
        scores=pairs*heads
        layer=-1; iteration=-1; group="embed"

        def op(name,rd,wr,mac=0,vec=0,sfu=0,weights=(),kv_read=0,kv_write=0):
            nodes.append(dict(id=len(nodes),op=name,request=q,step=step,round=iteration,
                              layer=layer,group=group,tokens=t,read_bytes=rd,output_bytes=wr,
                              mac=mac,vec=vec,sfu=sfu,parameters=list(weights),
                              kv_read=kv_read,kv_write=kv_write))

        if "token_ids" in w:
            ids=w["token_ids"][q][history:history+t]
        else:
            ids=[(q*32+step*8+i)%v for i in range(t)]
        op("embed",4*t,2*n,weights=[("embed",2*h*token,2*h) for token in ids])
        for iteration in range(depth):
            for layer in range(pre if iteration else 0,layers if iteration+1==depth else stop):
                group=f"{layer}.attention"
                prefix=f"{layer}."
                if layer==pre and m.get('injection','diagonal')=='diagonal':
                    if not iteration:
                        op("state_init",0,2*n,vec=10*n,sfu=2*n)
                    op("inject",4*n,2*n,t*h*h,3*n+h,3*h,["adapter","A_log","dt_bias"])
                op("attn_norm",2*n,2*n,weights=[prefix+"attn_norm"])
                op("qkv",2*n,2*t*(h+2*k),t*h*(h+2*k),weights=[prefix+x for x in "qkv"])
                keep=m.get('independent_kv') or layer<pre or layer>=stop or iteration+1==depth
                rotary=m["rope_head_dim"]
                op("rope",2*t*(h+k),2*t*(h+k))
                nodes[-1]["native"]=dict(kind="rope_forward",params=dict(
                    B=1,T=t,C=rotary*(heads+m["num_kv_heads"]),NH=heads+m["num_kv_heads"]),offset=4*history*rotary)
                # Attention_f uses square sequences. Pack valid causal pairs as
                # independent unit-length lanes for its aggregate cost model.
                op("attention",2*t*(h+2*k),2*n,2*pairs*h,kv_read=history*k*4,kv_write=t*k*4 if keep else 0)
                nodes[-1]["native"]=dict(kind="Attention_f_pd",params=dict(DH=m["head_dim"],B=pairs,T=1,C=h,NH=heads,R=heads//m["num_kv_heads"]))
                op("out",2*n,2*n,n*h,weights=[prefix+"out"])
                op("attn_add",4*n,2*n)
                group=f"{layer}.ffn"
                op("ffn_norm",2*n,2*n,weights=[prefix+"ffn_norm"])
                if not e:
                    for proj in ('gate','up'):
                        op(proj,2*n,2*t*f,n*f,weights=[prefix+proj])
                    op('swiglu',4*t*f,2*t*f)
                    op('down',2*t*f,2*n,n*f,weights=[prefix+'down'])
                    op('ffn_add',4*n,2*n)
                    continue
                if 'routes' in w:
                    route=traces[q,step,iteration,layer]
                else:
                    route=[cycle[iteration%len(cycle)] if cycle else w["experts"]]*t
                selected=sorted({expert for row in route for expert in row})
                op("router",2*n,2*t*e,n*e,weights=[prefix+"router"])
                a=sum(map(len,route))
                vec,sfu=decision_cost(w.get('router_cost','legacy'),route,e,w.get('normalize'))
                mode,index_bytes,address_ops=inverse_cost(w,a)
                op("topk",2*t*e,6*a+index_bytes,vec=vec,sfu=sfu)
                for proj in ("gate","up","down"):
                    if proj=="down":
                        op("swiglu",4*a*f,2*a*f)
                    x,y=(f,h) if proj=="down" else (h,f)
                    op(proj,a*2*x,a*2*y,a*x*y,
                       weights=[f"{layer}.{proj}.{i}" for i in selected])
                    nodes[-1].update(routes=route,expert_count=e)
                if mode=='separate':
                    op("inverse",2*a*h+index_bytes,2*a*h,vec=address_ops)
                    index_bytes=address_ops=0
                op("merge",2*a*h+6*a+index_bytes,2*n,vec=(2*a-t)*h+address_ops)
                if 'inverse' in w:nodes[-2 if mode=='separate' else -1]['inverse_mode']=mode
                op("ffn_add",4*n,2*n)
            if m.get('round_gate'):
                # Gate on normalized states, retaining the full stream for the next pass.
                op('round_norm',2*n,2*n,n,vec=3*t,sfu=t,weights=['final_norm','exit_gate','exit_bias'])
        group="output";layer=-1;iteration=-1
        if not m.get("round_gate"):op("final_norm",2*h,2*h,weights=["final_norm"])
        op("head",2*h,4*v,h*v,weights=["head"])
        if turn+1<len(sequence):op("release",0,16)
    for node in nodes:describe_kernels(node,m,w)
    return nodes


def describe_kernels(op,m,w):
    # Each entry is [rows, inner width, output width (0 for RMSNorm), repetitions].
    name=op['op']
    h=m['model_dim']; d=m['head_dim']; k=d*m['num_kv_heads']
    t=op['tokens']; f=m['expert_inter_dim']
    if name=='round_norm':shapes=[[t,h,0,1],[t,h,1,1]]
    elif name.endswith('_norm'):
        shapes=[[1 if name=='final_norm' else t,h,0,1]]
    elif name in ('attn_add','ffn_add','swiglu'):
        op['native']=dict(kind='swiglu_forward' if name=='swiglu' else 'Residual_f',
                          params=dict(N=op['output_bytes']//2))
        return
    else:
        shapes={'inject':[[t,h,h,1]],'out':[[t,h,h,1]],'qkv':[[t,h,h,1],[t,h,k,2]],
                'router':[[t,h,m['num_experts'],1]],'head':[[1,h,m['vocab_size'],1]],
                'gate':[[t,h,f,1]],'up':[[t,h,f,1]],'down':[[t,f,h,1]]}.get(name)
    if 'routes' in op:
        counts=Counter(e for row in op['routes'] for e in row)
        shapes=[[counts[e],*shapes[0][1:3],1] for e in sorted(counts)]
    if shapes:
        if sum(a*b*c*n for a,b,c,n in shapes)!=op['mac']:
            raise ValueError(f'native shape mismatch for {name}')
        op['kernels']=shapes
