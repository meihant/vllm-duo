"""Isolated single-GPU benchmark. Run from the Canary checkout via env.sh."""
from pathlib import Path
from collections import Counter, defaultdict
import os,sys,time,json,hashlib,subprocess,inspect,math,statistics,ast,re,gzip
label=sys.argv[1]
group=label.split('.')[0]
pure=group in ('P','P8','P+','P-replay','B-replay')
fp8=group in ('F','P8','F-cap')
short='.short' in label
mixed='.mix' in label
os.environ['PHASE2_LARGE_BF16']='1' if mixed else '0'
detail='.diag' in label or group=='stress'
replay='replay' in label
root=Path('phase2/runs')/label
root.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(Path('phase2/runtime').resolve()))
import torch, vllm, numpy as np
from vllm import LLM,SamplingParams
from transformers import AutoTokenizer
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.kv_cache_manager import KVCacheManager

def write(f,x):
    p=root/f
    p.with_suffix('.tmp').write_text(json.dumps(x,indent=2,ensure_ascii=False,default=str))
    p.with_suffix('.tmp').replace(p)
def digest(b):return hashlib.sha256(b).hexdigest()
def records(p):return [json.loads(l) for l in Path(p).read_text().splitlines()]
def quant(xs):
    if not xs:return {}
    return dict(zip(['min','p10','median','p90','p95','max'],np.percentile(xs,[0,10,50,90,95,100]).tolist()),mean=statistics.mean(xs))
def grader():
    env={'re':re}
    for file,names in [('cross_task_grading',['final_section','last_box']),('stratos_grading',['short_answer'])]:
        path=Path('hf_eval/code/all_states/scripts')/(file+'.py')
        for node in ast.parse(path.read_text()).body:
            if isinstance(node,ast.FunctionDef) and node.name in names:
                exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),env)
    return lambda text:env['short_answer'](env['final_section'](text),True)

small='../models/Qwen3-0.6B'
large='../models/Qwen3-8B'
checkpoint='checkpoints/native_three_margin.pt'
sample='speed256/sample.jsonl'
assert digest(Path(sample).read_bytes())=='51dfa519522d96a9bf2e7ee2116397ced45e7637334832ff95d0d6e23826e481'
assert digest(Path(checkpoint).read_bytes())=='919ec67e7b69f34d6b358b1b2cd0ce8e887892dffa73ea4631f0141ead5844cb'
rows=records(sample)
tok=AutoTokenizer.from_pretrained(small,local_files_only=True)
prompts=[dict(prompt_token_ids=tok.apply_chat_template([dict(role='user',content=r['problem'])],tokenize=True,add_generation_prompt=True,enable_thinking=True)) for r in rows]
lens=[len(p['prompt_token_ids']) for p in prompts]
assert sum(lens)==56889 and len(rows)==256
mib=1<<20
gib=1<<30
memory=(64 if group in ('G','P+') else 56)*gib
smem=memory*3//7
lmem=memory-smem
if group=='B-replay':memory=14043*36*4096*16
cap={'C':128,'C160':160,'C192':192}.get(group,512)
guard={'D0':0,'D':128,'E':256,'H512':512,'H64':64,'R128':128,'R256':256}.get(group)
if group=='stress':
    smem,lmem=530*28*4096*16,560*36*4096*16
    memory=smem+lmem
    rows=rows[:32];prompts=prompts[:32];lens=lens[:32]
engine=dict(model=large if pure else small,dtype='bfloat16',seed=42,max_model_len=8192,max_num_seqs=512,
    max_num_batched_tokens=32768,kv_cache_memory_bytes=memory,enable_chunked_prefill=False,async_scheduling=False,
    enable_prefix_caching=False,generation_config='vllm',distributed_executor_backend='uni',enforce_eager='.eager' in label)
if fp8:engine.update(kv_cache_dtype='fp8',calculate_kv_scales=False)
if not pure:
    engine.update(worker_cls='vllm_dual.worker.DualWorker',scheduler_cls='vllm_dual.scheduler.DualScheduler',
        additional_config={'dual_model':dict(enabled=True,large_model=large,router_seed=17,mode='lazy',
        sync_forward_enabled=True,queue_large=True,merge_route_readback=True,margin_v4=True,router_kind='margin_v4',
        router_checkpoint=checkpoint,router_large_threshold=0.2,small_kv_cache_bytes=smem,large_kv_cache_bytes=lmem,trace_path=None)})
cfg=dict(label=label,group=group,engine=engine,guard_tokens=guard,restore_only=group.startswith('R'),submitted=len(rows),
    resident_cap=cap,effective_cap=min(cap,len(rows)),flush_positions=1024 if not pure else None,detail=detail,replay=replay,
    sample_sha=digest(Path(sample).read_bytes()),ckpt_sha=digest(Path(checkpoint).read_bytes()),input_tokens=sum(lens),
    sampling=dict(thinking=True,temperature=0,top_p=1,top_k=-1,repetition_penalty=1.15,seed=42,budget='8192 - prompt',ignore_eos=False),
    warmup='same prompts, ignore_eos, 64 tokens',versions=dict(vllm=vllm.__version__,torch=torch.__version__,cuda=torch.version.cuda,python=sys.version),
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.free','--format=csv'],text=True),
    files={k.__name__:inspect.getfile(k) for k in [GPUModelRunner,Scheduler,KVCacheManager]})
write('config.json',cfg)
llm=LLM(**engine)
core=llm.llm_engine.engine_core.engine_core
s=core.scheduler
w=core.model_executor.driver_worker.worker
runners={'large':w.model_runner} if pure else {'small':w.model_runner,'large':w.large_model_runner}
pools={'large':s.kv_cache_manager} if pure else {'small':s.kv_cache_manager,'large':s.large_kv_cache_manager}
def free():return {k:v.block_pool.get_num_free_blocks() for k,v in pools.items()}
held_back={}
if group=='F-cap' or (mixed and not short):
    for k,m in pools.items():
        b=m.block_pool
        held_back[k]=b.get_new_blocks(free()[k]-dict(small=14042,large=14562)[k])
    assert free()==dict(small=14042,large=14562)
initial=free()
cfg.update(large_bf16=mixed,implementation=inspect.getfile(type(s)),worker=inspect.getfile(type(w)),pools={},policy=str(s.policy),block_size=s.block_size,
           scheduled_budget=s.max_num_scheduled_tokens,graph=str(w.vllm_config.compilation_config.cudagraph_mode))
assert not s.scheduler_config.enable_chunked_prefill and not any(m.enable_caching for m in pools.values())
for k,m in pools.items():
    runner=runners[k]
    caches=runner.kv_caches
    t=caches[0]
    assert torch.is_tensor(t)
    total=m.block_pool.num_gpu_blocks
    physical=sum(c.numel()*c.element_size() for c in caches)
    block=(28 if k=='small' else 36)*2048*t.element_size()*s.block_size
    assert physical==block*total,(physical,block,total)
    meta=dict(total=total,usable=initial[k],held_back=len(held_back.get(k,[])),reserved=total-initial[k],positions=initial[k]*s.block_size,
        bytes_per_block=block,tokens_per_block=s.block_size,physical_gib=physical/gib,storage=str(t.dtype),
        logical=str(runner.kv_cache_dtype),shape=list(t.shape),backend=os.environ.get('VLLM_ATTENTION_BACKEND'))
    if fp8 and not (mixed and k=='large'):
        assert t.element_size()==1 and runner.cache_config.cache_dtype.startswith('fp8')
        scales=[]
        for mod in runner.model.modules():
            if hasattr(mod,'_k_scale') and hasattr(mod,'_v_scale'):
                scales.append([float(mod._k_scale),float(mod._v_scale)])
        meta.update(scales=scales,scale_source='default, calculate_kv_scales=False, no quantized weights')
    if mixed and k=='large': assert t.dtype==torch.bfloat16
    cfg['pools'][k]=meta
    print('POOL',k,meta)
if not pure:assert pools['small'].block_pool is not pools['large'].block_pool
if group=='B-replay':assert initial['large']==14042
write('config.json',cfg)

def params(n,ignore=False):
    return SamplingParams(temperature=0,top_p=1,top_k=-1,repetition_penalty=1.15,max_tokens=n,seed=42,skip_special_tokens=False,ignore_eos=ignore)
def drain():
    assert not s.get_num_unfinished_requests()
    for _ in range(3):
        if not s.has_finished_requests():break
        core.step()
    torch.cuda.synchronize()
    refs={k:len(v.requests) for k,v in runners.items()}
    pending=[len(getattr(obj,'pending_large',{})) for obj in [s,w]]
    state=dict(free=free(),runner_refs=refs,pending=pending,scheduler=len(s.requests),worker=len(getattr(w,'dual_request_states',{})))
    print('DRAIN',state)
    assert state['free']==initial and not any(refs.values()) and not any(pending) and not state['scheduler'] and not state['worker'],state
    return state

from hooks import Meter
meter=Meter(s,w,pools,runners,cfg,root,free)
meter.install()
if short:
    from diagnostic import Probe
    probe=Probe(meter,root,rows)

# Identical state and smoke for each independent engine.
if group=='stress':
    from stress import cancel
    cancel(llm,core,s,w,prompts,params,drain,root)
else:
    test=llm.generate(prompts,params(64,True),use_tqdm=False)
    assert len(test)==256 and all(len(r.outputs[0].token_ids)==64 for r in test)
    drain()
    del test
if not pure:
    from vllm_dual.trace import SUMMARIES
    SUMMARIES.clear()
sampling=[params(8192-n) for n in lens]
if group=='stress':sampling=[params(700,True) for n in lens]
if short:
    probe.run(llm,prompts,params,drain,label)
    sys.exit(0)
if replay:
    gold=records('kv_lab/runs/A.1/tokens.jsonl')
    sampling=[params(len(x['tokens']),True) for x in gold]
    meter.replay(gold)
if '.oracle' in label:
    import oracle
    finish_oracle=oracle.install(meter,root)
prof=None
if '.profile' in label:
    from profile_long import Trace
    prof=Trace(meter,root)
meter.begin()
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
print('BEGIN',label)
if replay:
    import window
    finish_windows=window.install(s,root,meter,prof)
start=time.monotonic()
outputs=llm.generate(prompts,sampling,use_tqdm=False)
torch.cuda.synchronize()
stop=time.monotonic()
meter.active=False
if replay:finish_windows()
if '.oracle' in label:finish_oracle()
print('END',label,stop-start)
write('window.json',[start,stop])
state=drain()
assert len(outputs)==len(rows)
grade=grader()
items=[]
with (root/'tokens.jsonl').open('w') as stream:
    for i,(row,out) in enumerate(zip(rows,outputs,strict=True)):
        q=out.outputs[0]
        ids=list(q.token_ids)
        rid=out.request_id
        assert list(out.prompt_token_ids)==prompts[i]['prompt_token_ids'] and ids and meter.order[rid]==i
        actions=bytes([1])*len(ids) if pure else bytes(meter.actions[rid])
        assert len(ids)==len(actions) and len(ids)+lens[i]<=8192
        if replay:
            assert ids==gold[i]['tokens'],(i,'token replay failed')
            if not pure:assert actions.hex()==gold[i]['actions']
        pred=grade(q.text)
        items.append(dict(index=i,id=row['id'],rid=rid,prompt_len=lens[i],output_len=len(ids),large=actions.count(1),
            last_large=actions.rfind(b'\x01')+1,token_sha=digest(np.asarray(ids,dtype='<i4').tobytes()),route_sha=digest(actions),
            finish=q.finish_reason,pred=pred,answer=row['verifier']['answer'],correct=int(pred==row['verifier']['answer'])))
        stream.write(json.dumps(dict(tokens=ids,actions=actions.hex()),separators=(',',':'))+'\n')
with (root/'questions.jsonl').open('w') as stream:
    for row in items: stream.write(json.dumps(row)+'\n')
stats=meter.finish(items,state)
n=sum(x['output_len'] for x in items)
time.sleep(.35)
power=np.genfromtxt(root/'power.csv',delimiter=',',skip_header=1)
idx=(power[:,0]>start)&(power[:,0]<stop)
times=np.r_[start,power[idx,0],stop]
watts=np.interp(times,power[:,0],power[:,3])
joules=float(np.sum((watts[:-1]+watts[1:])*np.diff(times)/2))
assert power[0,0]<start and power[-1,0]>stop
result=dict(label=label,group=group,seconds=stop-start,output=n,tps=n/(stop-start),questions=len(items),accuracy=sum(x['correct'] for x in items)/len(items),
    gpu=float(np.mean(power[idx,1])),joules=joules,J1k=joules*1000/n,power_dt_max=float(np.diff(times).max()),peak_mib=float(power[idx,4].max()),
    torch_peak=torch.cuda.max_memory_reserved()/gib,finish=Counter(x['finish'] for x in items),lengths=quant([x['output_len'] for x in items]),
    ratio=sum(x['large'] for x in items)/n,last_large=quant([x['last_large'] for x in items]),never=sum(not x['large'] for x in items),
    initial=initial,final=state,**stats)
write('result.json',result)
print('SUCCESS',label,result['tps'],result['accuracy'],result['J1k'])
