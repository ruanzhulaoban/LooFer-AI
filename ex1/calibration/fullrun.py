"""Huginn inference graph. No core IDs, SRAM addresses, or routing decisions."""
from collections import deque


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


def graph(m,w,cycle,policy):
    h=m["model_dim"]; k=m["head_dim"]*m["num_kv_heads"]
    f=m["expert_inter_dim"]; v=m["vocab_size"]; heads=m["num_heads"]
    e=m["num_experts"]; j=m["num_activated_experts"]
    pre=m["huginn_prelude_layers"]; stop=pre+m["huginn_recurrent_layers"]
    layers=m["num_layers"]; depth=w["depth"]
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

        op("embed",4*t,2*n,weights=[("embed",2*h*((q*32+step*8+i)%v),2*h) for i in range(t)])
        for iteration in range(depth):
            selected=cycle[iteration%len(cycle)] if cycle else w["experts"]
            for layer in range(pre if iteration else 0,layers if iteration+1==depth else stop):
                group=f"{layer}.attention"
                prefix=f"{layer}."
                if layer==pre:
                    if not iteration:
                        op("state_init",0,2*n,vec=10*n,sfu=2*n)
                    op("inject",4*n,2*n,t*h*h,3*n+h,3*h,["adapter","A_log","dt_bias"])
                op("attn_norm",2*n,2*n,vec=4*n+t,sfu=t,weights=[prefix+"attn_norm"])
                op("qkv",2*n,2*t*(h+2*k),t*h*(h+2*k),weights=[prefix+x for x in "qkv"])
                keep=layer<pre or layer>=stop or iteration+1==depth
                op("rope",2*t*(h+k+m["rope_head_dim"]),2*t*(h+k),
                   vec=3*t*(h+k),kv_read=history*k*4,kv_write=t*k*4 if keep else 0)
                op("qk",2*t*(h+k),2*scores,pairs*h)
                op("softmax",2*scores,2*scores,vec=2*scores,sfu=scores)
                op("av",2*scores+2*t*k,2*n,pairs*h)
                op("out",2*n,2*n,n*h,weights=[prefix+"out"])
                op("attn_add",4*n,2*n,vec=n)
                group=f"{layer}.ffn"
                op("ffn_norm",2*n,2*n,vec=4*n+t,sfu=t,weights=[prefix+"ffn_norm"])
                op("router",2*n,2*t*e,n*e,sfu=t*e,weights=[prefix+"router"])
                op("topk",2*t*e,6*j*t,vec=t*sum(e-i for i in range(j)))
                for proj in ("gate","up","down"):
                    if proj=="down":
                        op("swiglu",4*j*t*f,2*j*t*f,vec=2*j*t*f,sfu=j*t*f)
                    x,y=(f,h) if proj=="down" else (h,f)
                    op(proj,j*t*2*x,j*t*2*y,j*t*x*y,
                       weights=[f"{layer}.{proj}.{i}" for i in selected])
                op("merge",2*j*n+6*j*t,2*n,vec=(2*j-1)*n)
                op("ffn_add",4*n,2*n,vec=n)
        group="output";layer=-1;iteration=-1
        op("final_norm",2*h,2*h,vec=4*h+1,sfu=1,weights=["final_norm"])
        op("head",2*h,4*v,h*v,weights=["head"])
        if turn+1<len(sequence):op("release",0,16)
    return nodes
