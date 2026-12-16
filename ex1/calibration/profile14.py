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
DEFAULTS=dict(grid=8,cores=[0,7],placement={},partition="layer",sram_bytes=64<<20,kv_start=65536,
              weight_start=16<<20,tile_bytes=8<<20,retain=False,scheduler="fifo",expert_cycle=[])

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
            add(f'{l}.{key}',*shape)
        for j in range(e):
            for key in ('gate','up','down'):
                add(f'{l}.{key}.{j}',*((h,f) if key=='down' else (f,h)))
    add('adapter',h,h)
    for key in ('A_log','dt_bias','final_norm'):add(key,h)
    add('head',v,h)
    return d,end

def profile(path=None):
    overrides=load(path) if path else {}
    extra=set(overrides)-set(DEFAULTS)-{'model'}
    patch=overrides.get('model',{})
    extra.update(set(patch)-set(MODEL_FIELDS))
    if extra:raise ValueError(f'unknown profile keys {sorted(extra)}')
    base=load(ROOT.parent/'config.json')['model']
    m={key:patch.get(key,base[key]) for key in MODEL_FIELDS}
    p={**DEFAULTS,**overrides,'model':m}
    for k,v in m.items():
        if type(v)!=int or v<(0 if k in ('huginn_prelude_layers','huginn_coda_layers') else 1):
            raise ValueError(f'invalid model.{k}')
    for k,v in DEFAULTS.items():
        if type(p[k])!=type(v):raise ValueError(f'invalid {k}')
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
    if not (0<p['kv_start']<p['weight_start']<p['sram_bytes']<2**31 and
            0<p['tile_bytes']<=min(p['sram_bytes']-p['weight_start'],(2**31-1)//8)
            and all(p[k]%64==0 for k in ('kv_start','weight_start','sram_bytes','tile_bytes'))):
        raise ValueError('invalid or unaligned SRAM regions')
    if p['scheduler'] not in ('fifo','shortest','decode_first'):raise ValueError('invalid scheduler')
    for ids in p['expert_cycle']:
        if not isinstance(ids,list) or not all(type(e)==int and 0<=e<m['num_experts'] for e in ids) or len(set(ids))!=m['num_activated_experts'] or len(ids)!=len(set(ids)):
            raise ValueError('each expert_cycle entry must contain top-k distinct in-range IDs')
    mapping,p['weight_end']=layout(m)
    return p,mapping

def plan(p,depth,prompts,decode,experts,reverse):
    m=p['model'];h=m['model_dim'];k=m['num_kv_heads']*m['head_dim']
    if not 1<=depth<=256 or not 0<=decode<=255:raise ValueError('round and step IDs are 8-bit')
    if not prompts or len(prompts)>65535 or not all(0<t and t*h//8<=65535 for t in prompts):
        raise ValueError('request or packet sequence exceeds 16-bit ranges')
    if len(experts)!=m['num_activated_experts'] or len(set(experts))!=len(experts) or not all(0<=e<m['num_experts'] for e in experts):
        raise ValueError('need top-k distinct in-range expert IDs')
    tokens=sum(prompts)+len(prompts)*decode
    kv=m['num_layers']*4*k*tokens
    calls=len(prompts)*(decode+1)
    layers=m['num_layers']+(depth-1)*m['huginn_recurrent_layers']
    return (dict(depth=depth,prompts=prompts,decode=decode,experts=experts,reverse=reverse),
            dict(layers=calls*layers,rounds=calls*depth,kv_write=kv))
