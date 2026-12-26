"""Partition a logical graph, assign groups, then lower to wafer-sim worklists."""
from collections import defaultdict
from itertools import groupby
from profile14 import Path,load,save,sha
import os,subprocess

root=Path(__file__).resolve().parent
sim=Path(os.environ.get("WAFER_SIM",root.parents[2]/"wafer-sim/upstream")).resolve()
exe=sim/'build/npusim-loofer'


def partition(nodes,policy):
    # Residual and branching tensors stay within their owning sublayer.
    def unit(node):
        return str(node['layer']) if policy=='layer' and node['layer']>=0 else node['group']
    return [(name,list(block)) for name,block in groupby(nodes,key=unit)]


def place(blocks,cores,overrides):
    names=list(dict.fromkeys(name for name,_ in blocks))
    if set(overrides)-set(names):
        raise ValueError(f"unknown placement groups {set(overrides)-set(names)}")
    return {key:overrides.get(key,cores[i%len(cores)]) for i,key in enumerate(names)}


def bind_activation_views(work,p,w):
    """Use producer allocations for native reads, including slices and repeated rows."""
    for core,jobs in work.items():
        anchors={}
        for job in jobs:
            ops=job['prims']
            for i,op in enumerate(ops):
                if op['type']!='TensorEvent' or op.get('collective'):continue
                kind=op['op']
                size=op['read_bytes']
                addr=op['sram_address']
                caps=op.get('operand_bytes',[size])
                spans=[[[0,n]] if n else [] for n in caps]
                if kind=='kv_send':
                    addr['indata']+=' '+op['move_key']
                    caps=[16,size]
                    spans=[[],[[0,size]]]
                elif kind in ('attn_norm','ffn_norm') and addr['indata']=='_input_label':
                    # A subsequent fan-in will overwrite the native receive slot.
                    # Move its label only, preserving the original allocation.
                    op['anchor']='residual'+str(op['id'])
                    residual=op['anchor']
                elif kind in ('attn_add','ffn_add') and addr['indata'].endswith(' input_label'):
                    addr['indata']=addr['indata'].split()[0]+' '+residual
                elif kind=='state_init':
                    caps=[op['output_bytes']]
                    spans=[[]]
                    op['anchor']='anchor'+str(op['id'])
                elif kind=='inject':
                    # All passes enter through the same physical layer.
                    key=op['request'],op['step']
                    if not op['round']:anchors[key]=ops[i-1]['anchor']
                    anchor=anchors[key]
                    addr['indata']+=' '+('_' if op['round']+1<w['depth'] else '')+anchor
                    caps=[size//2]*2
                    spans=[[[0,n]] for n in caps]
                elif kind=='rope':
                    caps=[ops[i-1]['output_bytes']]
                    addr['indata']='_'+addr['indata']
                elif kind=='attention':
                    qkv,rope=ops[i-2:i]
                    addr['indata']+=' '+qkv['sram_address']['outdata']
                    qk=rope['output_bytes']
                    caps=[qk,qkv['output_bytes']]
                    spans=[[[0,qk]],[[qk,size-qk]]]
                elif kind=='final_norm' or (kind=='head' and p['model'].get('round_gate')):
                    caps=[size*op['tokens']]
                    spans=[[[caps[0]-size,size]]]
                elif 'routes' in op and kind in ('gate','up') and core not in p.get('ep',[]):
                    unit=2*p['model']['model_dim']
                    caps=[len(op['routes'])*unit]
                    spans=[[[token*unit,unit] for row in dispatch(op['routes'],[0]*op['expert_count']).values()
                            for _,token,_ in row]]
                elif kind in ('inverse','merge'):
                    # The metadata buffer contains IDs/weights then optional offsets.
                    length=size-caps[0]
                    spans=[[[0,caps[0]]],[[caps[1]-length if kind=='inverse' else 0,length]]]
                reads=[sum(n for _,n in v) for v in spans]
                if len(addr['indata'].split())!=len(caps) or sum(reads)!=size or any(
                    start<0 or n<=0 or start+n>cap for cap,v in zip(caps,spans,strict=True) for start,n in v):
                    raise ValueError(f'invalid activation view at {kind} {op["id"]}')
                op.update(operand_bytes=caps,input_spans=spans,input_reads=reads)


def lower(blocks,assignment,p,w,weights):
    model=p['model']
    table=(max(a+n for a,n,*_ in weights.values())+63)//64*64
    slots={}
    work=defaultdict(list)
    edges=[]
    last=None
    residual=None
    for name,block in blocks:
        core=assignment[name]
        for node in block:
            if last!=core:
                if last is not None:
                    prev=work[last][-1]
                    prev['cast']=[dict(dest=core)]
                    src=prev['prims'][-1]
                    length=src['output_bytes']
                    if (length+15)//16>65535:
                        raise ValueError('edge exceeds native packet ID width')
                    edges.append(dict(src=last,dst=core,bytes=length,after=src['id'],
                                      kind={'release':'control','kv_recv':'control','kv_send':'kv_migration'}.get(src['op'],'activation')))
                work[core].append(dict(recv_cnt=1,recv_tag=core,cast=[],prims=[]))
                last=core
            item=dict(node)
            if item['op']=='kv_recv':slots[item['request'],item['layer']]=core
            regions=[]
            for param in item.pop('parameters'):
                key,skip,length=(param,0,weights[param][1]) if isinstance(param,str) else param
                addr,size,*_=weights[key]
                if skip+length>size:raise ValueError(key)
                regions.append([addr+skip,length])
            if item.get('native',{}).get('kind')=='rope_forward':
                spec=dict(item['native'])
                spec['table']=table+spec.pop('offset')
                item['native']=spec
            if item.get('native',{}).get('kind')=='Attention_f_pd':
                q=item['request']
                if slots.setdefault((q,item['layer']),core)!=core:
                    raise ValueError('KV migration unsupported')
                slot=item.get('logical_slot',q*model['num_layers']+item['layer'])
                if slot>=2**31 or item['kv_read']+item['kv_write']>=2**29:
                    raise ValueError('native PD slot or KV size overflow')
                item['kv_slot']=slot
            if max(item['read_bytes'],item['output_bytes'])>=2**28:
                raise ValueError('operator exceeds 32-bit native bit counter')
            prims=work[core][-1]['prims']
            inp='input_label' if not prims else prims[-1]['sram_address']['outdata']
            item.update(type='TensorEvent',weights=regions,
                        tile_bytes=p['tile_bytes'],retain=p['retain'],dram_address=dict(input=0,data=0,output=0),
                        sram_address=dict(indata=inp,outdata=f"x{item['id']}"))
            # Preserve both operands until the native binary primitive consumes them.
            kind=item.get('native',{}).get('kind')
            if item['op'] in ('attn_norm','ffn_norm'):
                residual=(core,inp)
                item['sram_address']['indata']='_'+inp
            elif kind=='Residual_f':
                if not residual or residual[0]!=core:raise ValueError('missing local residual')
                item['sram_address']['indata']+=' '+residual[1]
                item['operand_bytes']=[item['output_bytes']]*2
                residual=None
            elif kind=='swiglu_forward' and not (p.get('ffn_tp') or p.get('ep')):
                gate,up=prims[-2:]
                if [gate['op'],up['op']]!=['gate','up']:raise ValueError('missing gated inputs')
                norm,router,top=prims[-5:-2] if 'routes' in gate else (prims[-3],None,None)
                source=norm['sram_address']['outdata']
                if router:router['sram_address']['indata']='_'+source
                gate['sram_address']['indata']='_'+source
                up['sram_address']['indata']=source
                item['sram_address']['indata']=gate['sram_address']['outdata']+' '+inp
                item['operand_bytes']=[item['output_bytes']]*2
            elif item['op'] in ('inverse','merge') and not (p.get('ffn_tp') or p.get('ep')):
                if prims[-1]['op']!='inverse':
                    top,gate=prims[-5:-3]
                    bind_return(item,top,inp,prims[-1]['output_bytes'],gate,core)
                else:
                    bind_reordered(item,prims[-6],prims[-1])
            validate_kernels(item)
            prims.append(item)
        if block[-1]['op']=='head' and block[-1]['id']!=blocks[-1][1][-1]['id']:
            raise ValueError('missing request release')
    work[last][-1]['cast']=[dict(dest=-1)]
    if p.get('ffn_tp') or p.get('attn_tp') or p.get('ep'):
        work=bind_tp(work,p,edges,model,{n['id']:n for _,block in blocks for n in block})
    if p.get('native_inputs'):bind_activation_views(work,p,w)
    job=dict(vars=dict(B=1,T=1,start_words=4),pipeline=1,
             source=[dict(dest=next(iter(work)),size='start_words')],
             chips=[dict(chip_id=0,cores=[dict(id=c,loop=1,worklist=jobs) for c,jobs in work.items()])])
    return job,edges


def validate_kernels(op):
    if 'native' in op:
        params=op['native']['params']
        if min(params.values())<=0:raise ValueError('invalid native dimensions')
        if op['native']['kind']=='Attention_f_pd':
            scores=params['B']*params['NH']*params['T']**2
            if scores>=2**27 or params["B"]*params["C"]>=2**31 or 2*scores*params['C']//params['NH']!=op['mac']:
                raise ValueError('invalid attention shape')
        return
    shapes=op.get('kernels',[])
    for t,c,o,n in shapes:
        if min(t,c,n)<1 or o<0 or max(t*c,c*o,t*o,t*(4*c+1) if not o else 0,n)>=2**31:
            raise ValueError('unsupported native kernel dimensions')
    if sum(t*c*o*n for t,c,o,n in shapes)!=op['mac']:
        raise ValueError('native kernel MAC mismatch')


def kv_schedule(nodes,p,w,assignment):
    """Expand explicit ownership changes into serialized native transfers."""
    m=p['model']
    block=p['kv_block']
    length=max(w['prompts'])+w['decode']
    layers=m['num_layers']
    unit=4*m['head_dim']*m['num_kv_heads']
    degree=len(p['attn_tp_map'][0]) if p.get('attn_tp_map') else len(p.get('attn_tp',[])) or 1
    if m.get('independent_kv'):layers+=(w['depth']-1)*m['huginn_recurrent_layers']
    if block<0 or block*unit>=2**31:raise ValueError('invalid KV block size')
    stride=(length+block-1)//block if block else 1
    if stride*degree*len(w['prompts'])*layers>=2**31:raise ValueError('KV slot overflow')
    moves=defaultdict(dict)
    if p['kv_moves'] and p.get('attn_tp'):raise ValueError('moving a TP attention group is unsupported')
    for q,step,layer,dst in p['kv_moves']:
        if (not 0<=q<len(w['prompts']) or not 1<=step<=w['decode'] or not 0<=layer<layers
            or dst not in p['cores'] or layer in moves[q,step]):
            raise ValueError('invalid or duplicate KV move')
        moves[q,step][layer]=dst
    owners={}
    result=[]
    for name,chunk in partition(nodes,p['partition']):
        for n in chunk:
            q,step,l=n['request'],n['step'],n['layer']
            if n['op']=='embed':
                for layer,dst in moves[q,step].items():
                    src=owners[q,layer]
                    if src==dst:raise ValueError('KV move requires distinct cores')
                    prior=w['prompts'][q]+step-1
                    for b,start in enumerate(range(0,prior,block or prior)):
                        size=min(block or prior,prior-start)*unit//2
                        if size>65535*16:raise ValueError('reduce --kv-block-tokens for migration packet size')
                        for v in 'kv':
                            key=f'eternal_kvcache_{v}#{(q*layers+layer)*stride+b}'
                            for kind,c,rd,wr in [('kv_send',src,size,size),('kv_recv',dst,size,16)]:
                                result.append(dict(n,op=kind,layer=layer,group=kind,parameters=[],read_bytes=rd,
                                                   output_bytes=wr,move_key=key,move_bytes=size,owner=c))
                    owners[q,layer]=dst
            if n['group'].endswith('.attention'):
                core=owners.setdefault((q,l),assignment[name])
            else:core=assignment[name]
            if n['op']=='attention':
                if m.get('independent_kv'):n['logical_slot']=q*layers+l+n['round']*m['huginn_recurrent_layers']
                n.update(kv_final=step==w['decode'] and bool(n['kv_write']),kv_block=block,kv_stride=stride)
                shard=unit//min(degree,m['num_kv_heads'])
                if min(block or length,length)*shard>p['sram_bytes']:
                    raise ValueError('KV working set exceeds SRAM, reduce --kv-block-tokens')
            n['owner']=core
            result.append(n)
    for i,n in enumerate(result):n['id']=i
    return result,[(c,list(g)) for c,g in groupby(result,key=lambda n:n['owner'])]


def compile_job(p,w,weights):
    from fullrun import graph
    nodes=graph(p['model'],w,p['expert_cycle'],p['scheduler'])
    blocks=partition(nodes,p['partition'])
    assignment=place(blocks,p['cores'],p['placement'])
    if 'kv_block' in p:
        nodes,blocks=kv_schedule(nodes,p,w,assignment)
        job,edges=lower(blocks,{c:c for c in p['cores']},p,w,weights)
    else:job,edges=lower(blocks,assignment,p,w,weights)
    if 'tp_layout' in p:describe_layouts(nodes,job,p)
    return nodes,assignment,job,edges


def run(folder,job,p,timeout):
    folder.mkdir(exist_ok=True,parents=True)
    hw=load(root.parent/'counts/hw.json')
    hw['x']=p['grid'];hw['memory']['sram_size']=p['sram_bytes']
    spec=load(root.parent/'counts/spec.json')
    if p.get('fast_warmup'):spec['noc']['fast_warmup']=True
    binary=exe
    resources=[]
    mode=p.get('dramsys')
    if mode:
        binary=exe.with_name('npusim-loofer-dram')
        spec['memory'].update(use_beha_dram=False,use_dramsys=True)
        cfg=sim/'DRAMSys/configs/ddr4-example-df.json'
        config=load(cfg)['simulation']
        resources=[cfg]+[cfg.parent/key/config[key] for key in
                         ('memspec','addressmapping','mcconfig','simconfig')]
        if load(resources[1])['memspec']['memoryType']!='DDR4':
            raise ValueError('unexpected DRAMSys memory spec')
        for core in hw['cores']:core['dram_config']=str(cfg)
    paths=[folder/f'{key}.json' for key in ('workload','hardware','simulation')]
    for path,obj in zip(paths,[job,hw,spec]):save(path,obj)
    sig=[sha(x) for x in paths+[binary]+resources]
    log=folder/'run.log';res=folder/'result.json'
    if res.exists() and log.exists() and load(res).get('sig')==sig+[sha(log)]:
        return log
    env=dict(os.environ,LD_LIBRARY_PATH=str(sim.parent/'deps/systemc-2.3.3/lib-linux64'))
    if mode:
        env.pop('LOOFER_PRIVATE_DRAM',None)
        if mode=='private':env['LOOFER_PRIVATE_DRAM']='1'
        high=max([p['weight_end']]+[o['native']['table']+4*o['tokens']*p['model']['rope_head_dim']
                   for c in job['chips'][0]['cores'] for task in c['worklist'] for o in task['prims']
                   if 'table' in o.get('native',{})])
        env.update(LOOFER_SPILL_BASE=str((high+2047)//2048*2048),LOOFER_DRAM_SIZE=str(16<<30))
    tmp=folder/'run.part'
    with tmp.open('w') as f:
        rc=subprocess.call(['timeout','-k','1',str(timeout),binary,'--workload-config',paths[0],
                            '--hardware-config',paths[1],'--simulation-config',paths[2]],
                            env=env,cwd=sim/'build',stdout=f,stderr=subprocess.STDOUT)
    tmp.replace(log)
    s=log.read_text(errors='replace')
    if rc or '[ERROR]' in s or 'All requests finished' not in s:
        raise RuntimeError(f'rc={rc}, inspect {log}')
    save(res,dict(sig=sig+[sha(log)]))
    return log


def native_gated_plan(native,m,t,copies,degree):
    """Read the two post-merge channels, activation and row projection from
    wafer-sim's gated MLP template. Only consume its local tensor layouts.
    The surrounding graph owns the input broadcast and final reduction.
    """
    v=dict(dp=1,mn=1,k=degree,B=copies,T=t,DH=m['head_dim'],NH=m['num_heads'],
           KVH=m['num_kv_heads'],HS=m['model_dim'],IS=m['expert_inter_dim'],avg_output=0)
    native.init_vars(v)
    # Logical rank zero represents all equal-sized ranks. No physical IDs here.
    ops=native.process_one_work_mnk(v,native.qwen,1,0,None,None,1,degree-1,False)
    def fields(op,*names):
        return tuple(v.get(op[k],op[k]) for k in names)
    act,=[i for i,p in enumerate(ops) if p['type']=='swiglu_forward']
    merges=[p for p in ops[:act] if p['type']=='Merge_matmul'][-2:]
    down=next(p for p in ops[act+1:] if p['type']=='Matmul_f')
    b,rows,width,out=fields(down,'B','T','C','OC')
    n,=fields(ops[act],'N')
    if (len(merges)!=2 or (b,rows,out)!=(copies,t,v['HS']) or width*degree!=v['IS']
        or n!=b*rows*width or any(fields(p,'T','C','slice','dim')!=(rows,width,degree,2)
                                 for p in merges)):
        raise ValueError('incompatible upstream gated TP layout')
    # The owner broadcasts the full input. Bind each producer to the native
    # post-merge output layout, avoiding a hidden-axis reduction on workers.
    return (*[(rows,out,fields(p,'C')[0],b) for p in merges],n,(rows,width,out,b))


def attention_shard(group,m,rank,degree):
    """Local GQA. KV replicas recompute projections, with no free multicast."""
    from copy import deepcopy
    shard=deepcopy(group)
    qkv,rope,att,out=shard
    if [op['op'] for op in shard]!=['qkv','rope','attention','out']:
        raise ValueError('unsupported attention dependencies')
    t=qkv['tokens']; h=m['model_dim']; d=m['head_dim']
    nh=m['num_heads']//degree
    groups=min(degree,m['num_kv_heads'])
    nk=m['num_kv_heads']//groups
    kv_rank=rank//(degree//groups)
    q=nh*d; k=nk*d
    def span(region,index,size):
        return [region[0]+index*size,size]
    wq,wk,wv=qkv['weights']
    qkv.update(kernels=[[t,h,q,1],[t,h,k,2]],output_bytes=2*t*(q+2*k),
               mac=t*h*(q+2*k),weights=[span(wq,rank,2*h*q),span(wk,kv_rank,2*h*k),span(wv,kv_rank,2*h*k)])
    qkv['sram_address']['indata']='input_label'
    rope['native']['params'].update(NH=nh+nk,C=(nh+nk)*m['rope_head_dim'])
    rope.update(read_bytes=2*t*(q+k),output_bytes=2*t*(q+k))
    att['native']['params'].update(C=q,NH=nh,R=nh//nk)
    att.update(read_bytes=2*t*(q+2*k),output_bytes=2*t*q,mac=att['mac']//degree,
               kv_read=att['kv_read']//groups,kv_write=att['kv_write']//groups,
               kv_slot=att['kv_slot']*degree+rank)
    if att['kv_slot']>=2**31:raise ValueError('attention KV slot overflow')
    # Offline packed output projection, contiguous by input head.
    out.update(kernels=[[t,q,h,1]],read_bytes=2*t*q,mac=t*q*h,
               weights=[span(out['weights'][0],rank,2*h*q)])
    for op in shard:validate_kernels(op)
    return shard


def expert_placement(layers,experts,cores,policy,explicit=None):
    """Static ownership is independent of the evaluated trace and loop depth."""
    if explicit is None:
        explicit=[cores[e%len(cores) if policy=='round-robin' else e*len(cores)//experts]
                  for e in range(experts)]
    if not isinstance(explicit,list) or not explicit:raise ValueError('expected expert map array')
    tables=explicit if isinstance(explicit[0],list) else [explicit]*layers
    if len(tables)!=layers or any(not isinstance(row,list) or len(row)!=experts or
            any(type(c)!=int or c not in cores for c in row) for row in tables):
        raise ValueError('expected one EP core per expert, globally or per physical layer')
    return tables


def dispatch(routes,owners):
    """One vector per (token, top-k slot). Stable expert-major packing.
    The trace compiler supplies the permutation, so no IDs cross the wire.
    """
    buckets=defaultdict(list)
    for token,row in enumerate(routes):
        for slot,expert in enumerate(row):
            buckets[owners[expert]].append((expert,token,slot))
    return {core:sorted(rows) for core,rows in buckets.items()}


def expert_job(group,rows):
    from copy import deepcopy
    from collections import Counter
    result=deepcopy(group)
    counts=Counter(e for e,_,_ in rows)
    n=len(rows)
    for op in result:
        op['tokens']=n
        if 'routes' in op:
            ids=sorted({e for row in op['routes'] for e in row})
            weights=dict(zip(ids,op['weights'],strict=True))
            _,ic,oc,_=op['kernels'][0]
            op.update(routes=[[e] for e,_,_ in rows],weights=[weights[e] for e in counts],
                      kernels=[[size,ic,oc,1] for size in counts.values()],
                      mac=n*ic*oc,read_bytes=2*n*ic,output_bytes=2*n*oc)
        else:
            size=n*group[0]['kernels'][0][2]
            op['native']['params']['N']=size
            op.update(read_bytes=4*size,output_bytes=2*size,operand_bytes=[2*size]*2)
        validate_kernels(op)
    gate,up,act,down=result
    gate['sram_address']['indata']='_input_label'
    up['sram_address']['indata']='input_label'
    act['sram_address']['indata']=' '.join(x['sram_address']['outdata'] for x in (gate,up))
    return result


def combine_plan(buckets,routes):
    from itertools import accumulate
    offsets=list(accumulate(map(len,routes),initial=0))
    # Inverse map from original token-major slots to (source, result row).
    inverse=[None]*offsets[-1]
    for core,rows in buckets.items():
        for idx,(_,token,slot) in enumerate(rows):
            inverse[offsets[token]+slot]=[core,idx]
    if None in inverse:raise ValueError('incomplete expert return')
    return inverse


def bind_return(first,top,label,size,gate,owner,buckets=None):
    """Bind the first consumer of expert-major rows, independent of transport."""
    if buckets is None and 'inverse_mode' in first:
        buckets=dispatch(gate['routes'],[owner]*gate['expert_count'])
    if buckets is not None:first['combine_order']=combine_plan(buckets,gate['routes'])
    # Keep the routing buffer until merge. In separate mode gather only
    # reads its index field, merge only reads the original ID/weight fields.
    keep='_' if first['op']=='inverse' else ''
    first['sram_address']['indata']=label+' '+keep+top['sram_address']['outdata']
    first['operand_bytes']=[size,top['output_bytes']]


def bind_reordered(mix,top,gather):
    mix['sram_address']['indata']=gather['sram_address']['outdata']+' '+top['sram_address']['outdata']
    mix['operand_bytes']=[gather['output_bytes'],top['output_bytes']]


def tensor_layout(shape,cores,axis=None,state='complete'):
    """Each local shape and offset corresponds to the same index in placement."""
    if not cores or len(set(cores))!=len(cores) or min(shape)<=0:
        raise ValueError('invalid tensor placement or shape')
    local=[]; offsets=[]
    for j in range(len(cores)):
        dims=list(shape)
        offset=0
        if axis is not None:
            offset=j*shape[axis]//len(cores)
            dims[axis]=(j+1)*shape[axis]//len(cores)-offset
            if not dims[axis]:raise ValueError('empty shard')
        local.append(dims); offsets.append(offset)
    return dict(global_shape=list(shape),local_shape=local,shard_dimension=axis,
                placement=list(cores),reduction_state=state,offsets=offsets)


def consumer_plan(layout,ops,policy):
    """Only complete values can flow into nonlinear operators without a reduction."""
    if layout['reduction_state']=='partial_sum':raise ValueError('unreduced consumer input')
    if policy!='auto' or layout['shard_dimension']!=1:return []
    if ops[0]['op']=='attn_add':return ops[:1]
    if ops[0]['op']=='merge':return ops[:1]
    if [x['op'] for x in ops[:2]]==['inverse','merge']:return ops[:2]
    return []


def describe_layouts(nodes,job,p):
    """Record the compute layout and the placement presented to the next consumer."""
    from math import prod
    parts=defaultdict(list)
    for core in job['chips'][0]['cores']:
        for task in core['worklist']:
            for op in task['prims']:
                if op['type']!='TensorEvent':continue
                idx=op.get('logical_id',op['id'])
                if idx>=0:parts[idx].append((core['id'],op))
    for node in nodes:
        group=parts[node['id']]
        cores=[c for c,_ in group]
        if len(cores)>1:
            order=p.get('attn_tp',[])+p.get('ffn_tp',[])+p.get('ep',[])
            if 'ffn_tp_map' in p and cores[0] in p['ffn_tp']:order=p['ffn_tp_map'][node['layer']]
            if 'attn_tp_map' in p and cores[0] in p['attn_tp']:order=p['attn_tp_map'][node['layer']]
            if node['op']=='head':order=p['head_tp']
            group.sort(key=lambda pair:order.index(pair[0]))
            cores=[c for c,_ in group]
        if 'layout' not in node:
            size=node['output_bytes']
            rows=node['tokens']
            if node['op'] in ('head','final_norm','release'):rows=1
            if p['model']['num_experts'] and node['op'] in ('gate','up','swiglu','down','inverse','topk'):
                start=node['id']
                while nodes[start]['op']!='topk':start-=1
                rows=sum(map(len,nodes[start+1]['routes']))
            unit=4 if node['op']=='head' else 1 if node['op'] in ('topk','kv_send','kv_recv','release') else 2
            if size%(unit*rows):rows=1
            shape=[rows,size//(unit*rows)]
            sizes=[op['output_bytes'] for _,op in group]
            ep=cores[0] in p.get('ep',[])
            axis=(0 if ep else 1) if len(cores)>1 else None
            layout=tensor_layout(shape,cores,axis)
            if axis is not None:
                widths=[n//(unit*shape[1-axis]) for n in sizes]
                for j,width in enumerate(widths):
                    layout['local_shape'][j][axis]=width
                    layout['offsets'][j]=sum(widths[:j])
                if node['op'] in ('qkv','rope'):
                    # Packed Q/K/V contains replicated KV heads.
                    layout['packed_components']=True
                    layout['offsets']=[]
                    for j,(_,part) in enumerate(group):
                        q=p['model']['model_dim']//len(cores)
                        k=p['model']['head_dim']*(p['model']['num_kv_heads']//min(len(cores),p['model']['num_kv_heads']))
                        q0=p['model']['model_dim']
                        k0=p['model']['num_kv_heads']*p['model']['head_dim']
                        g=j//(len(cores)//(k0//k))
                        layout['offsets'].append([j*q,q0+g*k]+([q0+k0+g*k] if node['op']=='qkv' else []))
                if ep:layout['row_experts']=[op.get('routes') for _,op in group]
            layout['element_bytes']=unit
            node['layout']=layout
        layout=node['layout']
        for c,op in group:
            idx=layout['placement'].index(c)
            if prod(layout['local_shape'][idx])*layout.get('element_bytes',2)!=op['output_bytes']:
                raise ValueError(f'layout size mismatch at {node["id"]}')
            op['layout']=layout
        node.setdefault('result_layout',layout)


def reduction_plan(mode,ranks,size):
    """Logical reduction steps independent of SystemC and core placement.
    Each step consumes a local partial or ring chunk, optionally receives
    from a peer, and sends to a peer or the downstream owner.
    """
    n=len(ranks)
    if mode=='tree':
        for r in range(n):
            children=[j for j in (2*r+1,2*r+2) if j<n]
            for j,child in enumerate(children or [None]):
                target=(r-1)//2 if r else -1
                yield r,child,target if j+1>=len(children) else None,0,0,size,'tree'
        return
    if mode not in ('ring-all-reduce','reduce-scatter'):raise ValueError('unknown collective')
    if size%2 or size<2*n:raise ValueError('need at least one BF16 element per rank')
    # A blocking REQ/ACK transport requires an open chain per chunk.
    # Rotate the first rank so every link carries reduction traffic.
    for k in range(n):
        lo=2*(k*(size//2)//n)
        length=2*((k+1)*(size//2)//n)-lo
        for hop in range(n):
            r=(k+hop)%n
            dst=(r+1)%n if hop<n-1 else (-1 if mode=='reduce-scatter' else None)
            yield r,(r-1)%n if hop else None,dst,k,lo,length,'reduce'
    if mode=='ring-all-reduce':
        # The last gather chain terminates at rank zero, which hands off to the owner.
        for index in range(n):
            k=(index+3)%n
            yield (k-1)%n,None,k,k,0,2*((k+1)*(size//2)//n-k*(size//2)//n),'publish'
            for hop in range(n-1):
                r=(k+hop)%n
                yield r,(r-1)%n,(r+1)%n if hop<n-2 else None,k,0,2*((k+1)*(size//2)//n-k*(size//2)//n),'gather'


def bind_tp(work,p,edges,model,logical):
    """Broadcast normalized tokens. Sum per-expert partials before expert mixing."""
    from importlib.util import spec_from_file_location,module_from_spec
    spec=spec_from_file_location('autogen',sim/'llm/test/tool_script/workload_autogen.py')
    native=module_from_spec(spec)
    spec.loader.exec_module(native)
    out=defaultdict(list)
    plans={}

    def emit(core,ops,count,cast):
        ops[0].update(recv_cnt=count,recv_tag=core)
        ops[-1]['cast']=cast
        out[core].extend(native.split_prims(ops,core))

    def boundary(kind,t,size,src,dst):
        if size>65535*16:
            raise ValueError('TP edge exceeds packet ID width')
        return dict(type=kind,B=1,T=t,C=size//t,dim=1,slice=degree,
                    dram_address=dict(input=0,data=0,output=0),
                    sram_address=dict(indata=src,outdata=dst))

    serial=0

    def broadcast(owner,ops,count,ranks,gate,t,x):
        relays=p.get('tp_relays',{}).get(gate['op'],[])
        if not relays:
            emit(owner,ops,count,[dict(dest=r) for r in ranks])
            return {}
        if (not set(relays)<=set(p.get('attn_tp',[])+p.get('ffn_tp',[])) or
            len(set(relays))!=len(relays) or len(relays)>len(ranks) or
            set(relays)&set(ranks+[owner]) or p.get('tp_reduce','central')!='central'):
            raise ValueError('invalid TP relay cores or reduction')
        emit(owner,ops,count,[dict(dest=r) for r in relays])
        parents={}
        order=p.get('tp_relay_index',{}).get(gate['op'])
        if order is None:order=[i%len(relays) for i in range(len(ranks))]
        if len(order)!=len(ranks) or any(type(i)!=int for i in order) or set(order)!=set(range(len(relays))):
            raise ValueError('one relay index per broadcast destination, no empty groups')
        for j,r in enumerate(relays):
            leaves=[c for c,k in zip(ranks,order) if k==j]
            msg=boundary('Split_matmul',t,x,'input_label','relay'+str(gate['id']))
            msg['slice']=len(leaves)
            emit(r,[msg],1,[dict(dest=c) for c in leaves])
            edges.append(dict(src=owner,dst=r,bytes=x,after=gate['id']-1,kind='activation'))
            parents.update({c:r for c in leaves})
        return parents

    def collective(group,shards,owner,ranks,x,size,rows,following,side,parents):
        nonlocal serial
        mode=p.get('tp_reduce','central')
        last=group[-1]
        label=last['sram_address']['outdata']
        after=last['id']
        n=len(ranks)
        hidden=size//(2*rows)
        shape=[rows,hidden]
        scatter=mode=='reduce-scatter'
        placement=ranks[-1:]+ranks[:-1] if scatter else ranks if mode=='ring-all-reduce' else [ranks[0] if mode=='tree' else owner]
        axis=1 if scatter and hidden>=n and p.get('tp_layout')=='auto' else None
        result=tensor_layout(shape if not scatter or axis else [1,rows*hidden],placement,
                             1 if scatter else None,'reduced')
        chain=consumer_plan(result,following,p.get('tp_layout','owner')) if axis else []
        if scatter and not chain:
            result=tensor_layout([1,rows*hidden],placement,1,'reduced')
            result['view_of']=shape
        if 'tp_layout' in p:
            logical[after].update(layout=tensor_layout(shape,ranks,None,'partial_sum'),result_layout=result)
            previous=result
            for c in chain:
                layout=tensor_layout([c['output_bytes']//(2*hidden),hidden],placement,1)
                logical[c['id']].update(layout=layout,shard_local=True,input_layout=previous)
                previous=layout
            boundary_node=logical[chain[-1]['id'] if chain else after]
            boundary_node['materialized_layout']=tensor_layout(boundary_node['layout']['global_shape'],[owner])
        def edge(src,dst,length,stage,k):
            edges.append(dict(src=src,dst=dst,bytes=length,kind='activation',after=after,
                              collective=stage,chunk=k))
        hierarchical=group[0]['op'] in p.get('tp_reduce_via',[])
        if hierarchical and (not parents or mode!='central'):
            raise ValueError('hierarchical reduction needs broadcast relays')
        returns=parents
        indices=p.get('tp_return_index',{}).get(group[0]['op'])
        if indices is not None:
            relays=p.get('tp_relays',{}).get(group[0]['op'],[])
            if (not hierarchical or len(indices)!=len(ranks) or any(type(i)!=int for i in indices)
                or set(indices)!=set(range(len(relays))) or any(indices.count(i)<2 for i in set(indices))):
                raise ValueError('invalid TP return groups')
            returns={r:relays[i] for r,i in zip(ranks,indices)}
        def merge_inputs(fanin,dst):
            if not 2<=fanin<=255 or (fanin>16 and (size%64 or fanin*size>=2**31)):
                raise ValueError('invalid partial fan-in or alignment')
            msg=boundary('MergePartial',rows,size,'_input_label '*(min(fanin,16)-1)+'input_label',dst)
            msg['slice']=fanin
            return msg
        for r,shard in zip(ranks,shards,strict=True):
            src=parents.get(r,owner)
            dst=returns[r] if hierarchical else owner
            gather=group[0]['op']=='qkv' and p.get('qkv_workers')
            if not gather:
                edges.append(dict(src=src,dst=r,bytes=x,after=group[0]['id']-1,kind='activation'))
            emit(r,shard,3 if gather else 1,[dict(dest=dst)] if mode=='central' else [])
            if mode=='central':
                edges.append(dict(src=r,dst=dst,bytes=size,after=after,kind='activation'))
        if mode=='central':
            if hierarchical:
                from collections import Counter
                branches=Counter(returns.values())
                for relay,width in branches.items():
                    emit(relay,[merge_inputs(width,'subtotal'+str(after))],width,[dict(dest=owner)])
                    edges.append(dict(src=relay,dst=owner,bytes=size,after=after,kind='activation'))
                n=len(branches)
            return n,[merge_inputs(n,label)]
        if size>65535*16:raise ValueError('TP return exceeds native packet limit')
        def primitive(stage,inputs,length,dst,adds=0):
            nonlocal serial
            serial+=1
            return dict(id=-serial,op='tp_'+stage,type='TensorEvent',collective=stage,after=after,
                        operand_bytes=[cap for _,cap,_,_ in inputs],
                        input_spans=[[[offset,width]] for _,_,offset,width in inputs],
                        input_reads=[width for _,_,_,width in inputs],
                        read_bytes=sum(width for _,_,_,width in inputs),output_bytes=length,
                        sram_address=dict(indata=' '.join(a for a,_,_,_ in inputs),outdata=dst),
                        dram_address=dict(input=0,data=0,output=0),weights=[],retain=False,
                        tile_bytes=p['tile_bytes'],mac=0,sfu=0,vec=0,partial_add=bool(adds),kv_read=0,kv_write=0)
        def full(key,length):return key,length,0,length
        def release(core,key,length):
            # Drop the send buffer after SEND_DATA without fetching its contents.
            emit(core,[primitive('free',[(key,length,0,0)],0,'tpunused')],0,[])
        if chain:
            att=chain[0]['op']=='attn_add'
            if att:
                source=chain[0]['sram_address']['indata'].split()[1]
                if source=='input_label':source='residual'+str(side['id'])
                capacity=size
            else:
                source=side['sram_address']['outdata']
                capacity=side['output_bytes']
            # Send to the ring initiator last so its first hop cannot be
            # acknowledged by a peer still waiting for its side input.
            for j,core in enumerate(reversed(ranks)):
                k=placement.index(core)
                width=result['local_shape'][k][1]
                length=2*rows*width if att else capacity
                if length>65535*16:raise ValueError('TP side input exceeds native packet limit')
                keep='_' if j+1<n else ''
                pack=primitive('pack',[(keep+source,capacity,0,length)],length,'tpsideout')
                if att:
                    pack['input_spans']=[[[2*(row*hidden+result['offsets'][k]),2*width] for row in range(rows)]]
                emit(owner,[pack],0,[dict(dest=core)])
                edge(owner,core,length,'side',k)
                release(owner,'tpsideout',length)
                emit(core,[primitive('side',[full('input_label',length)],length,'tpside')],1,[])
        local=[label]*n
        pieces={}
        gathered=[]
        for r,src,dst,k,off,length,stage in reduction_plan(mode,ranks,2*hidden if chain else size):
            if chain:length*=rows
            inputs=[]
            if stage=='tree':inputs=[full(local[r],size)]
            if stage=='reduce':inputs=[(('_' if k<n-1 else '')+label,size,off,length)]
            if stage=='publish':inputs=[full('_'+pieces[r,k],length)]
            if src is not None:inputs.append(full('input_label',length))
            adds=length//2 if len(inputs)==2 else 0
            key='tpchunk'+str(k)
            if stage=='tree':
                key='tptree'+str(1 if local[r]=='tptree0' else 0)
                local[r]=key
            elif stage=='publish':key='tppublish'
            elif mode=='ring-all-reduce' and (stage=='gather' or dst is None):
                pieces[r,k]=key
            op=primitive(stage,inputs,length,key,adds)
            batch=[op]
            if chain:
                width=result['local_shape'][k][1]
                op['input_spans'][0]=[[2*(row*hidden+off//2),2*width] for row in range(rows)]
                if dst==-1:
                    for c in chain:
                        stage_name=c['op']
                        out_bytes=c['output_bytes']//hidden*width
                        cap=2*rows*width if att else capacity
                        meta=c['read_bytes']-2*rows*hidden
                        if att:meta=cap
                        is_inverse=stage_name=='inverse'
                        rhs=('_' if is_inverse else '')+'tpside'
                        dest='tplocal'+stage_name
                        part=primitive(stage_name,[full(key,length),(rhs,cap,cap-meta if is_inverse else 0,meta)],out_bytes,dest)
                        part.update(logical_id=c['id'],chunk=k)
                        if att:
                            part['native']=dict(kind='Residual_f',params=dict(N=out_bytes//2))
                        else:
                            base=0 if is_inverse else (2*rows-c['tokens'])
                            part['vec']=c['vec']-base*hidden+base*width
                            if c is chain[0]:
                                part['combine_order']=combine_plan(dispatch(group[0]['routes'],[ranks[r]]*model['num_experts']),group[0]['routes'])
                                part['inverse_mode']=c.get('inverse_mode','ideal')
                        batch.append(part)
                        key,length=dest,out_bytes
            target=owner if dst==-1 else ranks[dst] if dst is not None else None
            emit(ranks[r],batch,int(src is not None),[] if target is None else [dict(dest=target)])
            if target is not None:
                phase='return' if dst==-1 else 'gather' if stage=='publish' else stage
                edge(ranks[r],target,length,phase,k)
                if stage!='gather':release(ranks[r],key,length)
            if dst==-1 and mode=='reduce-scatter':
                part='tppart'+str(k)
                emit(owner,[primitive('collect',[full('input_label',length)],length,part)],1,[])
                gathered.append(full(part,length))
        if mode=='ring-all-reduce':
            for r,core in enumerate(ranks):
                parts=[full(pieces[r,k],2*((k+1)*(size//2)//n-k*(size//2)//n)) for k in range(n)]
                emit(core,[primitive('replica',parts,size,'tpreplica')],0,[dict(dest=owner)] if not r else [])
                release(core,'tpreplica',size)
            edge(ranks[0],owner,size,'return',0)
        if chain:
            final=chain[-1]
            joined=primitive('join',gathered,final['output_bytes'],final['sram_address']['outdata'])
            joined['input_layout']=logical[final['id']]['layout']
            return 0,[joined]
        if gathered:return 0,[primitive('join',gathered,size,label)]
        return 1,[primitive('result',[full('input_label',size)],size,label)]

    # Worker worklists must follow execution order even when owners alternate.
    jobs=sorted((j['prims'][0]['id'],c,j) for c,items in work.items() for j in items)
    for _,owner,job in jobs:
        ops=job['prims']
        count=job['recv_cnt']
        start=0
        prefix=[]
        for i,gate in enumerate(ops):
            if gate['op']=='head' and p.get('head_tp'):
                from copy import deepcopy
                ranks=p['head_tp']
                degree=len(ranks)
                h,v=model['model_dim'],model['vocab_size']
                if (degree<2 or len(set(ranks))!=degree or v%degree or
                    not set(ranks)<=set(p.get('ffn_tp',[])+p.get('attn_tp',[])) or
                    not i or ops[i-1]['op'] not in ('round_norm','final_norm')):
                    raise ValueError('head_tp needs distinct TP workers, divisible vocabulary and local norm')
                norm=ops[i-1]
                x=norm['output_bytes']
                width=v//degree
                y=4*width
                base,total=gate['weights'][0]
                if total!=2*h*v or y>65535*16 or y%16:raise ValueError('invalid packed vocabulary shard')
                split=boundary('Split_matmul',1,x,norm['sram_address']['outdata'],'b'+str(gate['id']))
                emit(owner,prefix+ops[start:i]+[split],count,[dict(dest=r) for r in ranks])
                for j,r in enumerate(ranks):
                    part=deepcopy(gate)
                    part.update(weights=[[base+j*2*h*width,2*h*width]],kernels=[[1,h,width,1]],
                                mac=h*width,output_bytes=y)
                    part['sram_address']['indata']='input_label'
                    emit(r,[part],1,[dict(dest=owner)])
                    edges.extend([dict(src=owner,dst=r,bytes=x,after=gate['id']-1,kind='activation'),
                                  dict(src=r,dst=owner,bytes=y,after=gate['id'],kind='activation')])
                # One native multi-source receive, then materialize the FP32 logits.
                serial+=1
                length=y*degree
                prefix=[dict(id=-serial,op='tp_logits',type='TensorEvent',collective='logits',
                    after=gate['id'],operand_bytes=[length],input_spans=[[[0,length]]],
                    input_reads=[length],read_bytes=length,output_bytes=length,
                    sram_address=dict(indata='input_label',outdata=gate['sram_address']['outdata']),
                    dram_address=dict(input=0,data=0,output=0),weights=[],retain=False,
                    tile_bytes=p['tile_bytes'],mac=0,sfu=0,vec=0,partial_add=False,kv_read=0,kv_write=0)]
                count,start=degree,i+1
                logical[gate['id']]['materialized_layout']=dict(tensor_layout([1,v],[owner]),element_bytes=4)
                continue
            if gate['op']=='qkv' and p.get('attn_tp'):
                ranks=p['attn_tp_map'][gate['layer']] if 'attn_tp_map' in p else p['attn_tp']
                degree=len(ranks)
                norm=ops[i-1]
                if norm['op']!='attn_norm':raise ValueError('expected attention norm')
                group=ops[i:i+4]
                t=gate['tokens']; size=norm['output_bytes']
                split=boundary('Split_matmul',t,size,norm['sram_address']['outdata'],'b'+str(gate['id']))
                workers=p.get('qkv_workers',[])
                if workers and (len(workers)!=degree*3 or len(set(workers))!=len(workers)
                                or not set(workers)<=set(p['ffn_tp']) or set(workers)&set(ranks)
                                or model['num_heads']!=model['num_kv_heads'] or not p.get('native_inputs')):
                    raise ValueError('separate QKV needs three distinct worker groups for MHA')
                parents=broadcast(owner,prefix+ops[start:i]+[split],count,workers or ranks,gate,t,size)
                shards=[attention_shard(group,model,rank,degree) for rank in range(degree)]
                if workers:
                    h=model['model_dim']
                    for j,c in enumerate(workers):
                        dest=ranks[j%degree]
                        q=shards[j%degree][0]
                        span=q['weights'][j//degree]
                        width=span[1]//(2*h)
                        length=2*t*width
                        if length%16 or length>65535*16:raise ValueError('QKV transfer size')
                        serial+=1
                        proj=dict(q,id=-serial,op='qkv_projection',collective='projection',after=q['id'],
                            partial_add=False,weights=[span],mac=t*h*width,kernels=[[t,h,width,1]],
                            output_bytes=length,operand_bytes=[size],input_reads=[size],input_spans=[[[0,size]]],
                            sram_address=dict(indata='input_label',outdata='proj'+str(serial)))
                        validate_kernels(proj)
                        emit(c,[proj],1,[dict(dest=dest)])
                        edges.extend([dict(src=parents.get(c,owner),dst=c,bytes=size,after=q['id']-1,kind='activation'),
                                      dict(src=c,dst=dest,bytes=length,after=q['id'],kind='activation')])
                    relays=p.get('tp_relays',{}).get('qkv',[])
                    parents={r:relays[j%len(relays)] for j,r in enumerate(ranks)} if relays else {}
                    for shard in shards:
                        q=shard[0]
                        q.update(mac=0,weights=[],kernels=[],read_bytes=q['output_bytes'],operand_bytes=[q['output_bytes']])
                count,prefix=collective(group,shards,owner,ranks,size,size,t,ops[i+4:],norm,parents)
                start=i+4+int(logical[ops[i+4]["id"]].get("shard_local",False))
                continue
            if gate['op']=='gate' and p.get('ep'):
                norm,router,top=ops[i-3:i]
                group=ops[i:i+4]
                if [z['op'] for z in group]!=['gate','up','swiglu','down']:
                    raise ValueError('unsupported EP dependencies')
                buckets=dispatch(gate['routes'],p['expert_map'][gate['layer']])
                degree=len(buckets)
                unit=norm['output_bytes']//gate['tokens']
                sizes={r:unit*len(rows) for r,rows in buckets.items()}
                if max(sizes.values())>65535*16:raise ValueError('EP message exceeds native packet limit')
                label=norm['sram_address']['outdata']
                if router:router['sram_address']['indata']='_'+label
                total=sum(sizes.values())
                if total>=2**28:raise ValueError('EP pack overflow')
                split=boundary('Split_matmul',1,unit,label,'b'+str(gate['id']))
                split['C']=total
                emit(owner,prefix+ops[start:i]+[split],count,[dict(dest=r,weight=-size) for r,size in sizes.items()])
                for r,rows in buckets.items():
                    emit(r,expert_job(group,rows),1,[dict(dest=owner)])
                    for src,dst,after,direction in [(owner,r,top['id'],'dispatch'),(r,owner,group[-1]['id'],'return')]:
                        edges.append(dict(src=src,dst=dst,bytes=sizes[r],after=after,kind='activation',
                                          ep=direction,assignments=[list(row) for row in rows]))
                start=i+4
                count=degree
                prefix=[]
                mix=ops[start]
                bind_return(mix,top,'input_label',total,gate,owner,buckets)
                if mix['op']=='inverse':bind_reordered(ops[start+1],top,mix)
                continue
            if gate['op']!='gate' or not p.get('ffn_tp'):continue
            ranks=p['ffn_tp_map'][gate['layer']] if 'ffn_tp_map' in p else p['ffn_tp']
            degree=len(ranks)
            dense='routes' not in gate
            norm,router,top=(ops[i-1],None,None) if dense else ops[i-3:i]
            group=ops[i:i+4]
            if not dense and [x['op'] for x in [norm,router,top,*group]]!=[
                    'ffn_norm','router','topk','gate','up','swiglu','down']:
                raise ValueError('unsupported FFN dependency order')
            t=gate['tokens']
            x=norm['output_bytes']
            y=group[-1]['output_bytes']
            label=norm['sram_address']['outdata']
            if router:router['sram_address']['indata']='_'+label
            split=boundary('Split_matmul',t,x,label,'b'+str(gate['id']))
            parents=broadcast(owner,prefix+ops[start:i]+[split],count,ranks,gate,t,x)
            assignments=t if dense else sum(map(len,gate['routes']))
            if (assignments,degree) not in plans:
                plans[assignments,degree]=native_gated_plan(native,model,assignments,1,degree)
            plan=plans[assignments,degree]
            shards=[]
            for rank,r in enumerate(ranks):
                shard=[]
                for op,layout in zip(group,plan,strict=True):
                    part=dict(op,sram_address=dict(op['sram_address']))
                    if isinstance(layout,int):
                        part.update(native=dict(kind='swiglu_forward',params=dict(N=layout)),
                                    read_bytes=4*layout,output_bytes=2*layout)
                    else:
                        rows,ic,oc,b=layout
                        size=2*ic*oc
                        if len(op['weights'])!=len(op['kernels']) or any(length!=degree*size for _,length in op['weights']):
                            raise ValueError('packed weights disagree with native TP layout')
                        part.update(kernels=[[row[0],ic,oc,1] for row in op["kernels"]],mac=rows*ic*oc*b,
                                    read_bytes=2*rows*ic*b,output_bytes=2*rows*oc*b,
                                    weights=[[addr+rank*size,size] for addr,_ in op['weights']])
                    validate_kernels(part)
                    shard.append(part)
                shard[0]['sram_address']['indata']='_input_label'
                shard[1]['sram_address']['indata']='input_label'
                shard[2]['sram_address']['indata']=' '.join(z['sram_address']['outdata'] for z in shard[:2])
                shard[2]['operand_bytes']=[z['output_bytes'] for z in shard[:2]]
                shards.append(shard)
            start=i+4
            count,prefix=collective(group,shards,owner,ranks,x,y,assignments,ops[start:],top,parents)
            if dense:continue
            if logical[ops[start]['id']].get('shard_local'):
                start+=2 if ops[start]['op']=='inverse' else 1
                continue
            mix=ops[start]
            bind_return(mix,top,group[-1]['sram_address']['outdata'],y,gate,owner)
            if mix['op']=='inverse':bind_reordered(ops[start+1],top,mix)
        emit(owner,prefix+ops[start:],count,job['cast'])
    return out
