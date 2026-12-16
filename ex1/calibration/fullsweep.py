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


def lower(blocks,assignment,p,w,weights):
    model=p['model']
    width=model['num_kv_heads']*model['head_dim']*4
    cursors=defaultdict(lambda:p['kv_start'])
    slots={}
    work=defaultdict(list)
    edges=[]
    last=None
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
                                      kind='control' if src['op']=='release' else 'activation'))
                work[core].append(dict(recv_cnt=1,recv_tag=core,cast=[],prims=[]))
                last=core
            item=dict(node)
            regions=[]
            for param in item.pop('parameters'):
                key,skip,length=(param,0,weights[param][1]) if isinstance(param,str) else param
                addr,size,*_=weights[key]
                if skip+length>size:raise ValueError(key)
                regions.append([addr+skip,length])
            addr=0
            if item['op']=='rope':
                q=item['request'];key=(q,item['layer'])
                if key not in slots:
                    slots[key]=(core,cursors[core])
                    cursors[core]+=width*(w['prompts'][q]+w['decode'])
                owner,addr=slots[key]
                if owner!=core or cursors[core]>p['weight_start']:
                    raise ValueError('KV migration or capacity exceeded')
            if max(item['read_bytes'],item['output_bytes'])>=2**28:
                raise ValueError('operator exceeds 32-bit native bit counter')
            prims=work[core][-1]['prims']
            inp='input_label' if not prims else prims[-1]['sram_address']['outdata']
            item.update(type='TensorEvent',weights=regions,kv_address=addr,weight_start=p['weight_start'],
                        tile_bytes=p['tile_bytes'],retain=p['retain'],dram_address=dict(input=0,data=0,output=0),
                        sram_address=dict(indata=inp,outdata=f"x{item['id']}"))
            prims.append(item)
        if block[-1]['op']=='head' and block[-1]['id']!=blocks[-1][1][-1]['id']:
            raise ValueError('missing request release')
    work[last][-1]['cast']=[dict(dest=-1)]
    job=dict(vars=dict(B=1,T=1,start_words=4),pipeline=1,
             source=[dict(dest=next(iter(work)),size='start_words')],
             chips=[dict(chip_id=0,cores=[dict(id=c,loop=1,worklist=jobs) for c,jobs in work.items()])])
    return job,edges


def compile_job(p,w,weights):
    from fullrun import graph
    nodes=graph(p['model'],w,p['expert_cycle'],p['scheduler'])
    blocks=partition(nodes,p['partition'])
    assignment=place(blocks,p['cores'],p['placement'])
    job,edges=lower(blocks,assignment,p,w,weights)
    return nodes,assignment,job,edges


def run(folder,job,p,timeout):
    folder.mkdir(exist_ok=True,parents=True)
    hw=load(root.parent/'counts/hw.json')
    hw['x']=p['grid'];hw['memory']['sram_size']=p['sram_bytes']
    spec=load(root.parent/'counts/spec.json')
    paths=[folder/f'{key}.json' for key in ('workload','hardware','simulation')]
    for path,obj in zip(paths,[job,hw,spec]):save(path,obj)
    sig=[sha(x) for x in paths+[exe]]
    log=folder/'run.log';res=folder/'result.json'
    if res.exists() and log.exists() and load(res).get('sig')==sig+[sha(log)]:
        return log
    env=dict(os.environ,LD_LIBRARY_PATH=str(sim.parent/'deps/systemc-2.3.3/lib-linux64'))
    tmp=folder/'run.part'
    with tmp.open('w') as f:
        rc=subprocess.call(['timeout','-k','1',str(timeout),exe,'--workload-config',paths[0],
                            '--hardware-config',paths[1],'--simulation-config',paths[2]],
                            env=env,cwd=sim/'build',stdout=f,stderr=subprocess.STDOUT)
    tmp.replace(log)
    s=log.read_text(errors='replace')
    if rc or '[ERROR]' in s or 'All requests finished' not in s:
        raise RuntimeError(f'rc={rc}, inspect {log}')
    save(res,dict(sig=sig+[sha(log)]))
    return log
