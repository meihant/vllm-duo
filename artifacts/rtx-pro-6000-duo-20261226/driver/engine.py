from pathlib import Path
import os,sys,json,time,inspect
from types import SimpleNamespace
root=Path(__file__).resolve().parent
small,large=[str(root.parent/'models'/('Qwen3-'+n)) for n in ('0.6B','8B')]
def setup(c):
    import torch,vllm,vllm._C,vllm_dual
    from tools.canary import decoding as dec
    for mod in (vllm,vllm_dual):
        assert Path(mod.__file__).resolve().is_relative_to(root/os.environ.get("CODE","base"))
    assert os.environ['GPU'].endswith(str(torch.cuda.get_device_properties(0).uuid))
    dual=not c.get('pure')
    a=SimpleNamespace(large_model=large,max_num_seqs=c['B'],max_num_batched_tokens=32768,
        context_window=8192,kv_cache_memory_bytes=c['kv']<<30,eager=False,
        max_cudagraph_capture_size=c['G'],queued_flush_positions=c['F'],queued_wait_rounds=c['W'],
        router_source=root/'canary',checkpoint=root.parent/'canary-src/checkpoints/native_three_margin.pt',
        threshold=0.2,incremental_penalty=True,reuse_penalty_buffer=False)
    overrides={k:v for k,v in c.items() if k.startswith('exp_')}
    opt=dec.engine_options(a,small if dual else large,router_type='canary_native_three_margin' if dual else None,overrides=overrides)
    opt['tokenizer']=small
    print('ENGINE',opt,flush=True)
    llm=vllm.LLM(**opt)
    w=dec.worker_for(llm,dual)
    s=llm.llm_engine.engine_core.engine_core.scheduler
    dec.install_penalties(w,a,dec.generated_penalty,dual=dual,use_native=True)
    runners=[w.model_runner]+([w.large_model_runner] if dual else [])
    paths=[vllm,vllm_dual,vllm._C,type(w),type(s),type(w.model_runner.input_batch)]
    if dual:paths.append(type(w.grpo_router))
    eff=dict(engine=opt,files=[inspect.getfile(p) for p in paths],runners=[],torch=str(torch.__version__),cuda=torch.version.cuda)
    if dual:
        assert w.grpo_router.threshold==.2 and w.dual_trace.path is None and w.dual_model_config==s.dual_model_config
        eff["dual"]=vars(w.dual_model_config)
    for i,r in enumerate(runners):
        hook=r.sampler.apply_penalties
        pen=inspect.getclosurevars(hook).nonlocals['self']
        assert not pen.include_prompt and pen.public is w.model_runner
        if i:assert pen is prev
        prev=pen
        cc=r.vllm_config.compilation_config
        b=r.input_batch
        assert b.reuse_token_ids==bool(i or c.get('exp_small_packed_history'))
        assert str(r.model_config.dtype)=='torch.bfloat16'
        assert str(r.kv_cache_dtype)=='torch.bfloat16'
        if dual:
            assert w.dual_model_config.queued_flush_positions==c['F'] and w.dual_model_config.queued_wait_rounds==c['W']
            assert all(getattr(w.dual_model_config,k) for k in ("incremental_penalty","incremental_blocks","reuse_packed_history","compact_steps","overlap_sampling","merge_route_readback","auto_split_kv_cache"))
        eff['runners'].append(dict(packed=b.reuse_token_ids,skip=getattr(b,'exp_skip',False),sampler=inspect.getfile(type(r.sampler)),penalty=inspect.getfile(hook),include_prompt=pen.include_prompt,
            graph=str(cc.cudagraph_mode),captures=cc.cudagraph_capture_sizes,backend=str(getattr(r,'attn_groups',None))[:250],dtype=str(r.model_config.dtype),kv_dtype=str(r.kv_cache_dtype),pages=r.kv_cache_config.num_blocks))
    print('EFFECTIVE',json.dumps(eff,default=str),flush=True)
    return llm,w,s,eff
def batch(rows,cap):
    from vllm import SamplingParams
    return [dict(prompt_token_ids=r['prompt_token_ids']) for r in rows],[SamplingParams(temperature=0,top_p=1,top_k=-1,seed=42,repetition_penalty=1.15,max_tokens=cap or (8192-len(r['prompt_token_ids'])),ignore_eos=bool(cap),skip_special_tokens=False) for r in rows]
def generate(llm,rows,cap):
    import torch
    x,p=batch(rows,cap)
    torch.cuda.synchronize()
    t=time.perf_counter()
    y=llm.generate(x,p,use_tqdm=False)
    torch.cuda.synchronize()
    sec=time.perf_counter()-t
    assert len(y)==len(rows) and all(o.finished and o.outputs[0].token_ids and (not cap or len(o.outputs[0].token_ids)==cap) for o in y)
    return y,sec
if __name__=='__main__':
    t=time.perf_counter()
    c=json.loads(sys.argv[1])
    llm,w,s,eff=setup(c)
    init=time.perf_counter()-t
    rows=json.load(open('splits/dev.json'))
    from collections import Counter
    counts=Counter()
    if not c.get('pure'):
        commit=w.grpo_router.commit
        def watch(rid,index,route):
            counts[route]+=1
            return commit(rid,index,route)
        w.grpo_router.commit=watch
    for n,cap in [(8,32),(c['B'],64),(c['B'],64)]:
        counts.clear()
        y,sec=generate(llm,rows[:n],cap)
        print('SMOKE',init,n,cap,sec,counts,y[0].metrics,vars(y[0].metrics),len(s.requests),len(w.model_runner.requests),getattr(s,'pending_large',None),flush=True)
        if not c.get('pure'): assert len(counts)==2
