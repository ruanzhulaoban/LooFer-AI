"""Verify per-operator completion and core boundaries against the logical graph."""
from collections import Counter
import re
from profile14 import load,sha

def check_inverse(nodes,mapped,i,core,w,p,totals):
    mode=w['inverse']
    top=nodes[i]
    rows=nodes[i+1]['routes']
    ids=[e for row in rows for e in row]
    a=len(ids)
    payload=2*a*p['model']['model_dim']
    index=0 if mode=='ideal' else 4*a
    address=w['index_ops']*a
    separate=mode=='separate'
    first=mapped[i+5,core]
    mix=mapped[i+5+int(separate),core]
    if not p.get('ep'):
        order=sorted(range(a),key=ids.__getitem__)
        inverse=first['combine_order']
        if len(inverse)!=a or any(inverse[j]!=[core,r] for r,j in enumerate(order)):
            raise ValueError('invalid local inverse permutation')
    base=(2*a-len(rows))*p['model']['model_dim']
    if (first['inverse_mode']!=mode or top['output_bytes']!=6*a+index
        or first['operand_bytes']!=[payload,6*a+index] or mix['op']!='merge'
        or mix['read_bytes']!=payload+6*a+(0 if separate else index)
        or mix['vec']!=base+(0 if separate else address)):
        raise ValueError('inverse merge cost mismatch')
    if separate and (first['op']!='inverse' or first['read_bytes']!=payload+index
                     or first['output_bytes']!=payload or first['vec']!=address
                     or mix['sram_address']['indata'].split()[0]!=first['sram_address']['outdata']):
        raise ValueError('inverse gather mismatch')
    totals.update(inverse_index_read_B=index,inverse_index_write_B=index,
                  inverse_extra_read_B=payload if separate else 0,
                  inverse_extra_write_B=payload if separate else 0,inverse_vec_ops=address)


def check_cache(nodes,mapped,edges,p,w,blocks,freed,moves,totals,groups):
    m=p['model']
    unit=4*m['head_dim']*m['num_kv_heads']//groups
    width=p['kv_block']
    reads=[];release=[];transport=[]
    for (i,c),op in mapped.items():
        if op['op']=='attention':
            q=op['request']
            prior=w['prompts'][q]+op['step']-1 if op['step'] else 0
            slot=op['kv_slot']
            for b,start in enumerate(range(0,prior,width or max(1,prior))):
                reads.append((i,slot,b,min(width or prior,prior-start)*unit))
            if op['step']==w['decode'] and op['kv_write']:
                release.append((i,slot,(w['prompts'][q]+w['decode'])*unit))
        elif 'move_key' in op:
            transport.append((i,c,op['move_key'],op['move_bytes']))
    if sorted(reads)!=sorted(blocks) or sorted(release)!=sorted(freed):
        raise ValueError('KV block or release mismatch')
    if sorted(moves)!=sorted(transport):raise ValueError('KV transfer execution mismatch')
    packets=[e for e in edges if e['kind']=='kv_migration']
    if len(moves)!=2*len(packets):raise ValueError('KV packet count mismatch')
    for e in packets:
        i=e['after']
        a,b=nodes[i:i+2]
        if (a['op'],b['op'],a['move_key'],a['move_bytes'],a['owner'],b['owner'])!=(
            'kv_send','kv_recv',b['move_key'],e['bytes'],e['src'],e['dst']):
            raise ValueError('bad KV migration edge')
    payload=sum(e['bytes'] for e in packets)
    if payload!=sum((w['prompts'][q]+step-1)*unit for q,step,_,_ in p['kv_moves']):
        raise ValueError('KV migration volume mismatch')
    totals.update(kv_block_reads=len(reads),kv_released_B=sum(x[-1] for x in freed),
                  kv_migration_B=payload,kv_migration_messages=len(packets),
                  kv_migration_restored_B=0)


def check_collective(mode,ranks,owner,after,size,ops,edges,traffic,metrics,nodes):
    n=len(ranks)
    items=[op for op in ops.values() if op['after']==after]
    if sum(op['output_bytes']//2 for op in items if op['partial_add'])!=size//2*(n-1):
        raise ValueError('TP additions mismatch')
    chain=[node for node in nodes[after+1:after+3] if node.get('shard_local')]
    if chain:
        layout=nodes[after]['result_layout']
        rows,h=layout['global_shape']
        if layout['reduction_state']!='reduced' or layout['placement']!=ranks[-1:]+ranks[:-1]:
            raise ValueError('invalid reduced placement')
        for node in chain:
            local=[o for o in items if o.get('logical_id')==node['id']]
            if (sorted(o['chunk'] for o in local)!=list(range(n)) or
                sum(o['output_bytes'] for o in local)!=node['output_bytes']):
                raise ValueError('distributed output coverage')
            for o in local:
                k=o['chunk']
                if ops[o['id'],ranks[k-1]]!=o:raise ValueError('misplaced consumer')
            if node['op']=='merge':
                extra=nodes[after+1]['vec'] if chain[0]['op']=='inverse' else node['vec']-(2*rows-node['tokens'])*h
                if sum(o['vec'] for o in local)!=node['vec']+(0 if len(chain)>1 else (n-1)*extra):
                    raise ValueError('distributed combine cost')
        metrics.update(tp_local_ops=len(chain),tp_preconsumer_gather_avoided_B=size)
    expected=Counter()
    if mode=='tree':
        for j in range(1,n):expected[ranks[j],ranks[(j-1)//2],size,'tree',0]+=1
    else:
        for k in range(n):
            width=2*((k+1)*(size//2)//n-k*(size//2)//n)
            if chain:
                cols=(k+1)*h//n-k*h//n
                width=2*rows*cols
                side=width if chain[0]['op']=='attn_add' else nodes[after-4]['output_bytes']
                expected[owner,ranks[k-1],side,'side',k]+=1
            for j in range(n):
                a,b=ranks[j],ranks[(j+1)%n]
                if (j+1)%n!=k:expected[a,b,width,'reduce',k]+=1
                if mode=='ring-all-reduce' and (j+2)%n!=k:expected[a,b,width,'gather',k]+=1
            if mode=='reduce-scatter':
                ret=chain[-1]['output_bytes']//h*cols if chain else width
                expected[ranks[k-1],owner,ret,'return',k]+=1
        if mode=='ring-all-reduce' and sum(o['collective']=='replica' for o in items)!=n:
            raise ValueError('missing AllReduce replica')
    if mode!='reduce-scatter':expected[ranks[0],owner,size,'return',0]+=1
    actual=Counter((e['src'],e['dst'],e['bytes'],e['collective'],e['chunk'])
                   for e in edges if e['after']==after and 'collective' in e)
    if actual!=expected:raise ValueError('collective schedule mismatch')
    for (a,b,width,stage,k),count in expected.items():
        traffic[a,b,width,after]+=count
        metrics[{'return':'tp_return_B','side':'tp_side_B'}.get(stage,'tp_collective_B')]+=width*count


def check(folder,nodes,job,edges,w,p,expected):
    result=load(folder/'result.json')
    log=folder/'run.log'
    if result['sig'][-1]!=sha(log) or load(folder/'workload.json')!=job:
        raise ValueError('checkpoint mismatch')
    blocks=[];freed=[];moves=[];tail_bytes=0
    samples={}
    activations={}
    expert_rows={}
    kernels={};native={};pd={}
    ep_sent=Counter()
    transfers=[]
    aux=[];events=[];reductions=[];splits=[]
    sent=[];received=[]
    for line in log.read_text(errors='replace').splitlines():
        if line.startswith('SRAMSTAT '):
            i,c,block,occupied,slack=map(int,line.split()[1:])
            if ((i,c) in samples or block!=p['sram_block_bytes'] or occupied%block or
                not 0<=slack<=occupied<=p['sram_bytes']):
                raise ValueError('invalid native SRAM block sample')
            samples[i,c]=occupied,slack
        elif line.startswith('KVTAIL '):tail_bytes+=int(line.split()[-1])
        elif line.startswith('KVB '):blocks.append(tuple(map(int,line.split()[1:])))
        elif line.startswith('KVFREE '):freed.append(tuple(map(int,line.split()[1:])))
        elif line.startswith('KVMOVE '):
            _,i,c,key,size=line.split()
            moves.append((int(i),int(c),key,int(size)))
        elif line.startswith('ACT '):
            _,i,c,j,label,capacity,length,spill=line.split()
            key=int(i),int(c),int(j)
            if key in activations:raise ValueError('duplicate activation read')
            activations[key]=label,int(capacity),int(length),int(spill)
        elif line.startswith('EP_SEND '):
            ep_sent[tuple(map(int,line.split()[1:]))]+=1
        elif line.startswith('DMA '):
            transfers.append(tuple(map(int,line.split()[1:])))
        elif line.startswith('EVENT '):
            row=tuple(map(int,line.split()[1:]))
            (aux if row[0]<0 else events).append(row)
        elif line.startswith('PDKV '):
            i,*row=map(int,line.split()[1:])
            if (i,row[0]) in pd:raise ValueError('duplicate PD record')
            pd[i,row[0]]=row
        elif line.startswith('NATIVE '):
            _,i,c,name,*args=line.split()
            key=int(i),int(c)
            if key in native:raise ValueError('duplicate primitive')
            native[key]=(name,*map(int,args))
        elif line.startswith('EXPERT '):
            i,c,e,t=map(int,line.split()[1:])
            expert_rows.setdefault((i,c),[]).append((e,t))
        elif line.startswith('KERNEL '):
            _,i,c,name,*args=line.split()
            kernels.setdefault((int(i),int(c)),[]).append((name,list(map(int,args))))
        elif line.startswith('REDUCE '):
            reductions.append((len(events),*map(int,line.split()[1:])))
        elif 'end compute primitive Split_matmul' in line:
            splits.append((len(events),int(re.search(r'Core (\d+)',line)[1])))
        elif 'end send primitive SEND_DATA' in line:
            sent.append(int(re.search(r'Core (\d+)',line)[1]))
        elif 'end recv primitive RECV_DATA' in line:
            received.append(int(re.search(r'Core (\d+)',line)[1]))
    cores=job['chips'][0]['cores']
    ffn=p.get('ffn_tp',[])
    attn=p.get('attn_tp',[])
    ep=p.get('ep',[])
    workers=ffn+attn+ep
    ep_load=Counter({r:0 for r in ep})
    expected_sends=Counter()
    ep_rows={}
    tp=len(p['attn_tp_map'][0]) if p.get('attn_tp_map') else len(attn) or 1
    groups=min(tp,p['model']['num_kv_heads'])
    replicas=tp//groups
    mapped={(op['id'],c['id']):op for c in cores for item in c['worklist']
            for op in item['prims'] if op['type']=='TensorEvent'}
    extra_ops={k:mapped.pop(k) for k in list(mapped) if k[0]<0}
    mode=p.get('tp_reduce','central')
    collective=Counter()
    projections={}
    for i,c,ops,sfu,vec,cold,hits,read,write,mac in aux:
        op=extra_ops[i,c]
        expected_vec=op['vec']
        if 'native' in op:
            expected_vec=op['output_bytes']//2
            if native.pop((i,c))!=('Residual_f',0,0,expected_vec):raise ValueError('local residual')
        if op['collective']=='projection':
            key=(op['after'],c)
            if key in projections:raise ValueError('duplicate QKV projection')
            projections[key]=op
            h=p['model']['model_dim']
            width=h//tp
            t=nodes[op['after']]['tokens']
            row=kernels.pop((i,c),[])
            if len(row)!=1 or row[0][0]!='Matmul_f' or row[0][1]!=[t,h,width,1,ops,sfu,vec]:
                raise ValueError('projection kernel mismatch')
            if (mac,cold+hits,op['output_bytes'])!=(t*h*width,2*h*width,2*t*width) or read or write or (hits and not p['retain']):
                raise ValueError('projection traffic or MAC mismatch')
            collective.update(mac=mac,loaded_B=cold,hit_B=hits,sfu_ops=sfu,projection_calls=1)
        elif vec!=expected_vec or any((sfu,cold,hits,read,write,mac)) or ops!=(op['output_bytes']//2 if op['partial_add'] else 0):
            raise ValueError('collective compute mismatch')
        if op['collective']=='free':continue
        for j,key in enumerate(op['sram_address']['indata'].split()):
            label,cap,length,spill=activations.pop((i,c,j))
            if (label,cap,length)!=(key.lstrip('_'),op['operand_bytes'][j],op['input_reads'][j]):
                raise ValueError('collective input mismatch')
            collective.update(tp_sram_read_B=length,tp_restored_B=spill)
        collective.update(vec_ops=vec,tp_sram_write_B=op['output_bytes'],reduction_adds=ops if op['partial_add'] else 0,exu_ops=ops)
    if Counter((a[0],a[1]) for a in aux)!=Counter(extra_ops.keys()):
        raise ValueError('missing collective event')
    if workers:
        # One native RECV_DATA completes a whole gather, SEND_DATA is per destination.
        recv=Counter(e['dst'] for e in edges)
        from profile14 import layout
        regions=layout(p['model'])[0]
        pos=0
        traffic=Counter()
        broadcasts=[];sums=[]
        for n in nodes:
            if n.get('shard_local'):continue
            i=n['id']
            is_att=n['op']=='qkv'
            ranks=(p['attn_tp_map'][n['layer']] if 'attn_tp_map' in p else attn) if is_att else (p['ffn_tp_map'][n['layer']] if 'ffn_tp_map' in p else ffn)
            if ep and n['op']=='gate':
                owner=events[pos-1][1]
                broadcasts.append((pos,owner))
                placement=p['expert_map'][n['layer']]
                slots=[(e,t,j) for t,row in enumerate(n['routes']) for j,e in enumerate(row)]
                positions={slot:j for j,slot in enumerate(slots)}
                active={placement[e] for e,_,_ in slots}
                block=events[pos:pos+4*len(active)]
                inverse=mapped[i+4,owner]['combine_order']
                if len(inverse)!=len(slots):raise ValueError('bad combine size')
                for r in active:
                    rows=sorted(row for row in slots if placement[row[0]]==r)
                    if [ev[0] for ev in block if ev[1]==r]!=list(range(i,i+4)):
                        raise ValueError('EP worker order')
                    for index,slot in enumerate(rows):
                        if inverse[positions[slot]]!=[r,index]:
                            raise ValueError('EP return permutation')
                    seq=[[e] for e,_,_ in rows]
                    for part in nodes[i:i+4]:
                        local=mapped[part['id'],r]
                        ep_rows[part['id'],r]=len(rows)
                        if 'routes' in part:
                            spans=[regions[key][:2] for key in part['parameters']
                                   if placement[int(key.split('.')[-1])]==r]
                            if local['routes']!=seq or local['weights']!=spans:
                                raise ValueError('EP expert ownership')
                    size=2*p['model']['model_dim']*len(rows)
                    traffic[owner,r,size,i-1]+=1
                    traffic[r,owner,size,i+3]+=1
                    # config_helper_core calculates both in-loop and last-loop packet lists.
                    expected_sends[r,size]+=2
                    ep_load[r]+=len(rows)
                pos+=len(block)
                recv[owner]-=len(active)-1
            elif n['op']=='head' and p.get('head_tp'):
                ranks=p['head_tp']
                owner=events[pos-1][1]
                broadcasts.append((pos,owner))
                block=events[pos:pos+len(ranks)]
                if sorted((e[0],e[1]) for e in block)!=sorted((i,r) for r in ranks):
                    raise ValueError('missing vocabulary rank')
                a,size,*_=regions['head']
                part=size//len(ranks)
                x=nodes[i-1]['output_bytes']
                y=n['output_bytes']//len(ranks)
                for j,r in enumerate(ranks):
                    if mapped[i,r]['weights']!=[[a+j*part,part]] or mapped[i,r]['output_bytes']!=y:
                        raise ValueError('incorrect vocabulary shard')
                    traffic[owner,r,x,i-1]+=1
                    traffic[r,owner,y,i]+=1
                recv[owner]-=len(ranks)-1
                if sum(o['output_bytes'] for (_,c),o in extra_ops.items() if c==owner and o['collective']=='logits' and o['after']==i)!=n['output_bytes']:
                    raise ValueError('missing logits gather')
                pos+=len(block)
            elif ranks and n['op'] in ('gate','qkv'):
                owner=events[pos-1][1]
                broadcasts.append((pos,owner))
                separate=p.get('qkv_workers',[]) if is_att else []
                block=events[pos:pos+4*len(ranks)]
                for rank,r in enumerate(ranks):
                    if [e[0] for e in block if e[1]==r]!=list(range(i,i+4)):
                        raise ValueError(f'bad FFN rank sequence at {i}')
                    for part in nodes[i:i+4]:
                        spans=[]
                        for key in part['parameters']:
                            a,size,*_=regions[key]
                            kv=is_att and key.rsplit('.',1)[-1] in ('k','v')
                            size,rem=divmod(size,groups if kv else len(ranks))
                            if rem:raise ValueError('unequal weight shards')
                            spans.append([a+(rank//replicas if kv else rank)*size,size])
                        if separate and part['id']==i:
                            for z,span in enumerate(spans):
                                worker=separate[rank+z*len(ranks)]
                                if projections.pop((i,worker))['weights']!=[span]:raise ValueError('bad projection weights')
                            spans=[]
                        if mapped[part['id'],r]['weights']!=spans:
                            raise ValueError('incorrect TP weight span')
                x=2*n['tokens']*p['model']['model_dim']
                y=x if is_att or 'routes' not in n else 2*p['model']['model_dim']*sum(map(len,n['routes']))
                relays=p.get('tp_relays',{}).get(n['op'],[])
                routes=p.get('tp_relay_index',{}).get(n['op'])
                if relays:
                    if routes is None:routes=[k%len(relays) for k in range(len(separate or ranks))]
                    # Other branches may start computing before this relay finishes.
                    split_cursor=len(broadcasts)
                    observed=splits[split_cursor:split_cursor+len(relays)]
                    if Counter(r for _,r in observed)!=Counter(relays):
                        raise ValueError('missing or duplicated relay')
                    for j,relay in enumerate(relays):
                        targets={ranks[k%len(ranks)] for k,b in enumerate(routes) if b==j}
                        first=next(k for k,event in enumerate(block) if event[1] in targets)
                        at=next(k for k,r in observed if r==relay)
                        if not pos<=at<=pos+first:raise ValueError('relay after consumer or before producer')
                        traffic[owner,relay,x,i-1]+=1
                    broadcasts.extend(observed)
                hierarchical=n['op'] in p.get('tp_reduce_via',[])
                back=p.get('tp_return_index',{}).get(n['op'])
                if hierarchical and back is None:
                    back=[j%len(relays) for j in range(len(ranks))] if separate else routes
                for j,r in enumerate(ranks):
                    src=relays[j%len(relays) if separate else routes[j]] if relays else owner
                    if separate:
                        for z in range(3):
                            k=j+z*len(ranks)
                            worker=separate[k]
                            traffic[relays[routes[k]] if relays else owner,worker,x,i-1]+=1
                            traffic[worker,r,x//len(ranks),i]+=1
                        recv[r]-=2
                    else:traffic[src,r,x,i-1]+=1
                    if mode=='central':traffic[r,relays[back[j]] if hierarchical else owner,y,i+3]+=1
                pos+=len(block)
                if mode=='central':
                    fanin=len(ranks)
                    if hierarchical:
                        fanin=len(relays)
                        partials=reductions[len(sums):len(sums)+fanin]
                        if Counter(e[1] for e in partials)!=Counter(relays):
                            raise ValueError('incorrect subtotal ranks')
                        for when,relay,adds in partials:
                            leaves=[r for r,b in zip(ranks,back,strict=True) if relays[b]==relay]
                            last=max(k for k,event in enumerate(block) if event[1] in leaves)
                            if not pos-len(block)+last<when<=pos or adds!=y//2*(len(leaves)-1):
                                raise ValueError('invalid subtotal order or arithmetic')
                            recv[relay]-=len(leaves)-1
                            traffic[relay,owner,y,i+3]+=1
                        sums.extend(partials)
                    sums.append((pos,owner,y//2*(fanin-1)))
                    recv[owner]-=fanin-1
                else:
                    check_collective(mode,ranks,owner,i+3,y,extra_ops,edges,traffic,collective,nodes)
            elif not ((attn and n['op'] in ('rope','attention','out')) or
                      ((ffn or ep) and n['op'] in ('up','swiglu','down'))):
                if events[pos][0]!=i:raise ValueError(f'wrong execution order at {i}')
                pos+=1
        if mode!='central':
            for c in cores:recv[c['id']]+=sum(task['recv_cnt']==0 for task in c['worklist'])
        if (pos!=len(events) or sums!=reductions or broadcasts!=splits or
            Counter(sent)!=Counter(e['src'] for e in edges) or Counter(received)!=recv):
            raise ValueError('native TP communication or reduction mismatch')
        actual=Counter((e['src'],e['dst'],e['bytes'],e['after']) for e in edges
                       if e['src'] in workers or e['dst'] in workers)
        if actual!=traffic:raise ValueError('incorrect TP tensor traffic')
    elif sent!=[e['src'] for e in edges] or received!=[e['dst'] for e in edges] or [e[0] for e in events]!=list(range(len(nodes))):
        raise ValueError('native sequence mismatch')
    if len(events)!=len(mapped) or {(e[0],e[1]) for e in events}!=set(mapped):
        raise ValueError('missing or duplicated physical operator')
    if ep_sent!=expected_sends:raise ValueError('EP packetizer sizes differ; rebuild with fullbuild.py')
    totals=Counter(collective)
    if 'sram_block_bytes' in p:
        if set(samples)!=set(mapped)|set(extra_ops):raise ValueError('missing SramManager samples, rebuild with fullbuild.py')
        totals.update(sram_block_B=p['sram_block_bytes'],sram_samples=len(samples),
                      sram_max_sampled_B=max(x for x,y in samples.values()),
                      sram_max_sampled_slack_B=max(y for x,y in samples.values()))
    if 'kv_block' in p:
        check_cache(nodes,mapped,edges,p,w,blocks,freed,moves,totals,groups)
        totals.update(kv_tail_restored_B=tail_bytes)
    if p.get('dramsys'):
        if not transfers:raise ValueError('missing detailed DRAM transactions')
        ends={}
        for core,write,addr,size,start,end in sorted(transfers,key=lambda row:row[4]):
            if end<=start or start<ends.get(core,0) or addr%2048 or size<=0 or size%2048:
                raise ValueError('invalid DRAM transfer')
            totals['dma_overlaps']+=int(any(stop>start for stop in ends.values()))
            ends[core]=end
            totals['dma_write_B' if write else 'dma_read_B']+=size
            totals['dma_service_ticks']+=end-start
        totals['dma_calls']=len(transfers)
    if workers:totals.update(reduction_adds=sum(row[2] for row in reductions),logical_ops=len(nodes))
    for event in events:
        i,core,ops,sfu,vec,cold,hits,read,write,mac=event
        n=nodes[i]
        op=mapped[i,core]
        if p.get('native_inputs') and n['op'] not in ('embed','release'):
            labels=op['sram_address']['indata'].split()
            total=0
            for j,(key,capacity) in enumerate(zip(labels,op['operand_bytes'],strict=True)):
                label,cap,length,spill=activations.pop((i,core,j))
                if (label,cap)!=(key.removeprefix('_'),capacity) or not 0<=spill<=cap:
                    raise ValueError(f'activation label or capacity mismatch at {i}')
                if length!=sum(size for _,size in op['input_spans'][j]):
                    raise ValueError(f'activation view mismatch at {i}')
                total+=length
                if n['op'] in ('kv_send','kv_recv'):
                    totals.update(kv_migration_restored_B=spill)
                else:totals.update(activation_input_B=length,activation_restored_B=spill)
            if total!=op['read_bytes']:raise ValueError(f'activation read mismatch at {i}')
        if 'attn_tp_map' in p:attn=p['attn_tp_map'][n['layer']] if n['layer']>=0 else []
        if 'ffn_tp_map' in p:ffn=p['ffn_tp_map'][n['layer']] if n['layer']>=0 else []
        d=tp if core in attn else len(ffn) if core in ffn else 1
        if n['op']=='head' and p.get('head_tp'):d=len(p['head_tp'])
        slot_id=n['request']*p['model']['num_layers']+n['layer']
        if p['model'].get('independent_kv'):slot_id+=(n['request']*(w['depth']-1)+n['round'])*p['model']['huginn_recurrent_layers']
        if core in attn:slot_id=slot_id*tp+attn.index(core)
        rows=kernels.pop((i,core),[])
        if [args[:4] for _,args in rows]!=op.get('kernels',[]):
            raise ValueError(f'kernel shape mismatch at {i}')
        x,y,z=0,n['sfu']//d,n['vec']//d
        if n['op']=='topk':
            if nodes[i+5].get('shard_local'):
                ids=[e for row in nodes[i+1]['routes'] for e in row]
                order=sorted(range(len(ids)),key=ids.__getitem__)
                for c in ffn:
                    first,=[o for (_,rank),o in extra_ops.items() if rank==c and o.get('logical_id')==i+5]
                    if any(first['combine_order'][j]!=[c,r] for r,j in enumerate(order)):
                        raise ValueError('sharded inverse order')
                index=nodes[i]['output_bytes']-6*len(ids)
                extra=nodes[i+5]['output_bytes'] if nodes[i+5]['op']=='inverse' else 0
                totals.update(inverse_index_read_B=index*len(ffn),inverse_index_write_B=index,
                              inverse_extra_read_B=extra,inverse_extra_write_B=extra,
                              inverse_vec_ops=len(ids)*w.get('index_ops',0)*len(ffn))
            elif 'inverse' in w:check_inverse(nodes,mapped,i,core,w,p,totals)
            e=p['model']['num_experts']
            selected_rows=nodes[i+1]['routes']
            cost=w.get('router_cost','legacy')
            y=z=0
            for group in selected_rows:
                k=len(group)
                if cost=='legacy':
                    y+=2*e
                    z+=e+sum(e-j-1 for j in range(k))
                elif cost!='none':
                    for key,count in [('per_token',1),('per_score',e),('per_assignment',k)]:
                        y+=count*cost.get(key,{}).get('sfu',0)
                        z+=count*cost.get(key,{}).get('vec',0)
                if w.get('normalize'):
                    y+=1
                    z+=2*k-1
        if 'routes' in n:
            counts=Counter(e for group in op['routes'] for e in group)
            if expert_rows.pop((i,core),[])!=sorted(counts.items()):
                raise ValueError(f'expert load mismatch at {i}')
            if n['op']=='gate' and (not ffn or core==ffn[0]):
                totals.update(expert_assignments=sum(counts.values()),active_expert_batches=len(counts))
        if 'native' in op:
            kind,x,y,z=native.pop((i,core))
            if kind!=op['native']['kind'] or not x+y+z:raise ValueError('missing native work')
            if kind=='Attention_f_pd':
                slot,old,new,reload,scores=pd.pop((i,slot_id))
                m=p['model']
                t=n['tokens']
                prior=w['prompts'][n['request']]+n['step']-1 if n['step'] else 0
                expected_scores=m['num_heads']//tp*(t*prior+t*(t+1)//2)
                if (slot!=slot_id or
                    (old,new)!=(read,write) or not 0<=reload<=old or
                    (x,y,z,scores)!=(2*mac,expected_scores,2*expected_scores,expected_scores)):
                    raise ValueError('PD attention mismatch')
                totals.update(pd_calls=1,kv_restored_B=reload,attention_temp_rw_B=8*scores)
        for name,(t,c,o,count,u,v,wvec) in rows:
            if o:
                if name!='Matmul_f' or v or (u>0)==(wvec>0):
                    raise ValueError(f'invalid matmul at {i}')
            elif name!='rmsnorm_forward' or (u,v,wvec)!=(0,t,t*(4*c+1)):
                raise ValueError(f'invalid norm at {i}')
            x+=count*u; y+=count*v; z+=count*wvec
        target=n['mac']
        if core in ep:
            target=target*ep_rows[i,core]//sum(map(len,(nodes[i-1] if n['op']=='swiglu' else n)['routes']))
            if n['op']=='swiglu' and y!=ep_rows[i,core]*p['model']['expert_inter_dim']:
                raise ValueError('EP activation size')
        if n['op']=='qkv':
            model=p['model']
            target+=2*n['tokens']*model['model_dim']*model['head_dim']*model['num_kv_heads']*(replicas-1)
            if p.get('qkv_workers'):target=0
        if (mac*d,ops,sfu,vec,read*groups,write*groups)!=(target,x,y,z,n['kv_read'],n['kv_write']):
            raise ValueError(f"operator mismatch at {i} {n['op']}")
        if cold+hits!=sum(size for _,size in op['weights']) or (hits and not p['retain']):
            raise ValueError(f'weight mismatch at {i}')
        totals.update(mac=mac,exu_ops=ops,vec_ops=vec,sfu_ops=sfu,kv_read=read,kv_write=write,loaded_B=cold,hit_B=hits,
                      layers=int(n['op']=='ffn_add'),rounds=int(n['op']=='qkv' and (not attn or core==attn[0]) and n['layer']==p['model']['huginn_prelude_layers']),
                      injections=int(n['op']=='inject'),state_inits=int(n['op']=='state_init'))
    if kernels or native or pd or expert_rows or projections:raise ValueError('unmatched native kernels')
    for key in ('layers','rounds','kv_write'):
        if totals[key]!=expected[key]*(replicas if key=='kv_write' else 1):raise ValueError(f'{key} mismatch')
    m=p['model'];h=m['model_dim'];k=m['head_dim']*m['num_kv_heads']
    # Independent formulas for dense projections, causal attention, routed MLPs and last logits.
    ref=0
    layers=m['num_layers']+(w['depth']-1)*m['huginn_recurrent_layers']
    linear=h*(2*h+2*k+m['num_experts'])
    assignments=(sum(len(row) for rec in w['routes'] for row in rec['ids']) if 'routes' in w else
                 layers*sum(t+w['decode'] for t in w['prompts'])*m['num_activated_experts'])
    if totals['expert_assignments']!=assignments:raise ValueError('expert assignment checksum mismatch')
    ref+=3*h*m['expert_inter_dim']*assignments
    enabled=m.get('injection','diagonal')=='diagonal'
    calls=len(w['prompts'])*(1+w['decode'])
    if totals['injections']!=enabled*calls*w['depth'] or totals['state_inits']!=enabled*calls:
        raise ValueError('injection count mismatch')
    for prompt in w['prompts']:
        tokens=prompt+w['decode']
        ref+=layers*(tokens*linear+h*tokens*(tokens+1))
        ref+=enabled*w['depth']*tokens*h*h+(1+w['decode'])*h*m['vocab_size']
    gate_mac=sum(t+w['decode'] for t in w['prompts'])*h*w['depth'] if m.get('round_gate') else 0
    ref+=gate_mac
    if not m['num_experts']:ref+=3*h*m['expert_inter_dim']*layers*sum(t+w['decode'] for t in w['prompts'])
    history=sum(w['decode']*prompt+w['decode']*(w['decode']-1)//2 for prompt in w['prompts'])
    if totals['kv_read']!=4*k*layers*history*replicas:raise ValueError('KV read checksum mismatch')
    extra=2*h*k*layers*(sum(w['prompts'])+w['decode']*len(w['prompts']))*(replicas-1)
    inj=enabled*w['depth']*h*h*sum(t+w['decode'] for t in w['prompts'])
    totals.update(logical_mac=ref,injection_mac=inj,backbone_mac=ref-inj-gate_mac,exit_gate_mac=gate_mac)
    if p.get('attn_tp'):totals.update(kv_copies=replicas,kv_replica_mac=extra)
    if 'kv_block' in p and totals['kv_released_B']!=totals['kv_write']:
        raise ValueError('unreleased KV bytes')
    if totals['mac']!=ref+extra:raise ValueError('graph MAC checksum mismatch')
    if ep:
        payload=sum(ep_load.values())*2*h
        totals.update(ep_dispatch_B=payload,ep_return_B=payload)
        totals['ep_assignments_by_core']=dict(ep_load)
    if activations:raise ValueError('unmatched activation reads')
    return dict(totals,operators=len(events)+len(aux),cores=len(job['chips'][0]['cores']),
                transfers=len(edges),activation_B=sum(e['bytes'] for e in edges if e['kind']=='activation'),
                control_B=sum(e['bytes'] for e in edges if e['kind']=='control'))
