"""Configuration and physical layout for the BF16 diagonal Huginn MoE family."""
from pathlib import Path
import hashlib
import json
import math


def load(path):
    return json.loads(Path(path).read_bytes())


def save(path,value):
    path=Path(path)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n', encoding='utf-8')
    tmp.replace(path)


def sha(path):
    with Path(path).open('rb') as f:
        digest=hashlib.sha256()
        for block in iter(lambda:f.read(1048576),b''):
            digest.update(block)
        return digest.hexdigest()


ROOT=Path(__file__).resolve().parent
MODEL_FIELDS=('model_dim num_heads num_kv_heads head_dim rope_head_dim expert_inter_dim '
              'num_experts num_activated_experts vocab_size huginn_prelude_layers '
              'huginn_recurrent_layers huginn_coda_layers loop_times').split()
DEFAULTS=dict(grid=8,cores=[0,7],placement={},partition="layer",sram_bytes=64<<20,
              tile_bytes=8<<20,retain=False,scheduler="fifo",expert_cycle=[])

def layout(m):
    h=m['model_dim']; k=m['num_kv_heads']*m['head_dim']
    v=m['vocab_size']; f=m['expert_inter_dim']; e=m['num_experts']
    d={}
    end=0
    def add(key,*shape):
        nonlocal end
        start=(end+63)//64*64
        size=2*math.prod(shape)
        d[key]=[start,size,*shape]
        end=start+size
    add('embed',v,h)
    for l in range(m['num_layers']):
        for key,shape in [('attn_norm',(h,)),('q',(h,h)),('k',(k,h)),('v',(k,h)),('out',(h,h)),('ffn_norm',(h,)),('router',(e,h))]:
            if key!='router' or e:add(f'{l}.{key}',*shape)
        if not e:
            add(f'{l}.gate',f,h);add(f'{l}.up',f,h);add(f'{l}.down',h,f)
        for j in range(e):
            for key in ('gate','up','down'):
                add(f'{l}.{key}.{j}',*((h,f) if key=='down' else (f,h)))
    if m.get('injection','diagonal')=='diagonal':
        add('adapter',h,h)
        for key in ('A_log','dt_bias'):add(key,h)
    if m.get('round_gate'):add('exit_gate',h);add('exit_bias',1)
    add('final_norm',h)
    add('head',v,h)
    return d,end

def profile(path=None):
    overrides=load(path) if path else {}
    extra=set(overrides)-set(DEFAULTS)-{'model'}
    patch=overrides.get('model',{})
    extra.update(set(patch)-set(MODEL_FIELDS)-{'injection','round_gate','independent_kv'})
    if extra:raise ValueError(f'unknown profile keys {sorted(extra)}')
    base=load(ROOT.parent/'config.json')['model']
    m={key:patch.get(key,base[key]) for key in MODEL_FIELDS}
    if patch.get('num_experts')==0:m['num_activated_experts']=patch.get('num_activated_experts',0)
    p={**DEFAULTS,**overrides,'model':m}
    for k,v in m.items():
        if type(v)!=int or v<(0 if (not m['num_experts'] and k in ('num_experts','num_activated_experts')) or k in ('huginn_prelude_layers','huginn_coda_layers') else 1):
            raise ValueError(f'invalid model.{k}')
    for k,v in DEFAULTS.items():
        if type(p[k])!=type(v):raise ValueError(f'invalid {k}')
    for key in ('round_gate','independent_kv'):
        if key in patch:
            if type(patch[key])!=bool:raise ValueError(key)
            m[key]=patch[key]
    m['injection']=patch.get('injection','diagonal' if m['num_experts'] else 'none')
    if m['injection'] not in ('none','diagonal'):raise ValueError('invalid injection mode')
    m['num_layers']=sum(m[f'huginn_{k}_layers'] for k in ('prelude','recurrent','coda'))
    if m['model_dim']!=m['num_heads']*m['head_dim'] or m['num_heads']%m['num_kv_heads']:
        raise ValueError('require model_dim = heads * head_dim and heads divisible by KV heads')
    if m['rope_head_dim']>m['head_dim'] or m['rope_head_dim']%2:raise ValueError('invalid rotary width')
    if m['num_activated_experts']>m['num_experts']:raise ValueError('top-k exceeds expert count')
    if m['model_dim']%8 or m['head_dim']%2:raise ValueError('align hidden and KV vectors to packets and SRAM words')
    if not 2<=p["grid"]<=256 or not p["cores"] or any(
        type(i)!=int or not 0<=i<p["grid"]**2 for i in p["cores"]):
        raise ValueError("invalid mesh or core list")
    if p["partition"] not in ("layer","sublayer"):
        raise ValueError("partition must be layer or sublayer")
    if any(type(i)!=int or i not in p["cores"] for i in p["placement"].values()):
        raise ValueError("placement must use a listed core")
    if not (0<p['tile_bytes']<=p['sram_bytes']<2**31 and p['tile_bytes']<2**28
            and p['sram_bytes']%64==p['tile_bytes']%64==0):
        raise ValueError('invalid SRAM or tile size')
    if p['scheduler'] not in ('fifo','shortest','decode_first'):raise ValueError('invalid scheduler')
    for ids in p['expert_cycle']:
        if not isinstance(ids,list) or not all(type(e)==int and 0<=e<m['num_experts'] for e in ids) or len(set(ids))!=m['num_activated_experts'] or len(ids)!=len(set(ids)):
            raise ValueError('each expert_cycle entry must contain top-k distinct in-range IDs')
    if p['sram_bytes']%1024:raise ValueError('SramManager requires whole 1024-byte blocks')
    p.update(native_inputs=True,kv_block=0,kv_moves=[],sram_block_bytes=1024)
    mapping,p['weight_end']=layout(m)
    return p,mapping

def plan(p,depth,prompts,decode,experts,reverse,token_ids=None,routes=None,normalize=False,router_cost="legacy",inverse=None,index_ops=1):
    m=p['model'];h=m['model_dim'];k=m['num_kv_heads']*m['head_dim']
    if not 1<=depth<=256 or not 0<=decode<=255:raise ValueError('round and step IDs are 8-bit')
    if not prompts or len(prompts)>65535 or not all(0<t and t*h//8<=65535 for t in prompts):
        raise ValueError('request or packet sequence exceeds 16-bit ranges')
    if len(experts)!=m['num_activated_experts'] or len(set(experts))!=len(experts) or not all(0<=e<m['num_experts'] for e in experts):
        raise ValueError('need top-k distinct in-range expert IDs')
    tokens=sum(prompts)+len(prompts)*decode
    if not m['num_experts'] and (routes or experts or p.get('ep') or p.get('expert_cycle')):raise ValueError('dense model cannot use routing')
    if m.get('independent_kv') and p.get('kv_moves'):raise ValueError('KV migration requires physical-layer slots')
    kv=(m['num_layers']+((depth-1)*m['huginn_recurrent_layers'] if m.get('independent_kv') else 0))*4*k*tokens
    calls=len(prompts)*(decode+1)
    layers=m['num_layers']+(depth-1)*m['huginn_recurrent_layers']
    workload=dict(depth=depth,prompts=prompts,decode=decode,experts=experts,reverse=reverse)
    if inverse not in (None,'ideal','fused','separate') or type(index_ops)!=int or not 0<=index_ops<2**31:
        raise ValueError('invalid inverse policy or index cost')
    if inverse is not None:workload.update(inverse=inverse,index_ops=index_ops if inverse!='ideal' else 0)
    if router_cost!='legacy':
        if router_cost!='none':
            if not isinstance(router_cost,dict) or not router_cost or set(router_cost)-{'per_token','per_score','per_assignment'}:
                raise ValueError('router cost requires per_token, per_score or per_assignment')
            for rates in router_cost.values():
                if (not isinstance(rates,dict) or not rates or set(rates)-{'vec','sfu'}
                    or any(type(v)!=int or v<0 for v in rates.values())):
                    raise ValueError('router rates require nonnegative integer vec or sfu')
        workload['router_cost']=router_cost
    if normalize:workload['normalize']=True
    if routes is not None:
        if not isinstance(routes,list):raise ValueError('routes must be a JSON array')
        lookup={}
        fields=('request','step','round','layer')
        for row in routes:
            if not isinstance(row,dict) or set(row)!=set(fields)|{'ids'}:
                raise ValueError('route requires request, step, round, layer and ids')
            key=tuple(row[f] for f in fields)
            if any(type(x)!=int or x<0 for x in key) or key in lookup:
                raise ValueError(f'invalid or duplicate route {key}')
            lookup[key]=row['ids']
        pre=m['huginn_prelude_layers'];stop=pre+m['huginn_recurrent_layers']
        for q,length in enumerate(prompts):
            for step in range(decode+1):
                for r in range(depth):
                    for layer in range(pre if r else 0,stop if r+1<depth else m['num_layers']):
                        key=(q,step,r,layer)
                        ids=lookup.pop(key,None)
                        if not isinstance(ids,list) or len(ids)!=(1 if step else length):
                            raise ValueError(f'missing or wrong token count at {key}')
                        for token,group in enumerate(ids):
                            if (not isinstance(group,list) or not group
                                or any(type(e)!=int or not 0<=e<m['num_experts'] for e in group)
                                or len(set(group))!=len(group)):
                                raise ValueError(f'invalid expert list at {key}, token {token}')
        if lookup:raise ValueError(f'unused route {next(iter(lookup))}')
        workload['routes']=routes
    if token_ids is not None:
        if len(token_ids)!=len(prompts):raise ValueError('token sequence count differs from request count')
        for q,(row,length) in enumerate(zip(token_ids,prompts)):
            if len(row)!=length+decode:raise ValueError(f'request {q}: expected {length+decode} IDs')
            for pos,token in enumerate(row):
                if type(token)!=int or not 0<=token<m['vocab_size']:
                    raise ValueError(f'request {q}, position {pos}: invalid token ID {token!r}')
        workload['token_ids']=token_ids
    return workload,dict(layers=calls*layers,rounds=calls*depth,kv_write=kv)
