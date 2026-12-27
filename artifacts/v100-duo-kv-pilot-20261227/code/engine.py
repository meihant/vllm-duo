import os, time, json, hashlib, sys
from pathlib import Path
from types import SimpleNamespace
import torch, vllm, transformers, vllm._C, vllm_dual.worker
from vllm import LLM, SamplingParams
from vllm_dual.config import DualModelConfig
from tools.canary.decoding import install_penalties,prepare,worker_for
from tools.grading.tasks import grade,final_section
R=Path(os.environ['RUN_ROOT'])
S,L=[str(R.parent/'models'/('Qwen3-'+s)) for s in ['0.6B','8B']]
ck=R/'native_three_margin.pt'
def save(p,data):
    p=Path(p)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,default=str))
    tmp.replace(p)
def load(p):return json.loads(Path(p).read_text())
def memory():
    import pynvml as nv
    nv.nvmlInit()
    m=nv.nvmlDeviceGetMemoryInfo(nv.nvmlDeviceGetHandleByIndex(0))
    return dict(nvml=m.used,free=m.free,allocated=torch.cuda.memory_allocated(),peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.memory_reserved(),peak_reserved=torch.cuda.max_memory_reserved())
def init(b,t,dual=True,eager=True):
    opts={}
    if dual:
        assert hashlib.sha1(b'blob 7482739\0'+ck.read_bytes()).hexdigest()=='af3d593bf4dbdfbd9c1c8390bb997f5e364d00ba'
        cfg=DualModelConfig(enabled=True,mode='lazy',sync_forward_enabled=True,queue_large=True,large_model=L,router_type='canary_native_three_margin',router_source=str(R/'canary'),router_checkpoint=str(ck),router_large_threshold=.2,auto_split_kv_cache=True,trace_path=None,queued_flush_positions=2*b,queued_wait_rounds=1)
        opts.update(worker_cls='vllm_dual.worker.DualWorker',scheduler_cls='vllm_dual.scheduler.DualScheduler',additional_config=dict(dual_model=cfg.to_dict()))
    opts.update(model=S if dual else L,dtype='half',seed=42,block_size=16,max_num_seqs=b,max_model_len=t,max_num_batched_tokens=t,enable_chunked_prefill=False,enable_prefix_caching=False,async_scheduling=False,generation_config='vllm',kv_cache_memory_bytes=5<<30,enforce_eager=eager)
    llm=LLM(**opts)
    w=worker_for(llm,dual)
    install_penalties(w,SimpleNamespace(reuse_penalty_buffer=True,max_num_seqs=b),None,dual=dual,use_native=True)
    checks=[]
    for r in [w.model_runner]+([w.large_model_runner] if dual else []):
        p=next(c.cell_contents for c in r.sampler.apply_penalties.__closure__ if hasattr(c.cell_contents,'include_prompt'))
        assert not p.include_prompt and p.public is w.model_runner
        a=r.model.model.layers[0].self_attn.attn
        checks.append(dict(cache_shape=list(r.kv_caches[0].shape),cache_dtype=str(r.kv_caches[0].dtype),bytes=sum({k.untyped_storage().data_ptr():k.untyped_storage().nbytes() for k in r.kv_caches}.values()),backend=str(type(a.impl)),sampler=str(type(r.sampler)),penalty=str(type(p)),include_prompt=p.include_prompt))
    print('CONFIG',json.dumps(dict(opts=opts,checks=checks,memory=memory()),default=str),flush=True)
    return llm,w
def smoke():
    print(torch.__version__,torch.cuda.get_arch_list(),torch.version.cuda,transformers.__version__,vllm.__version__,vllm.__file__,vllm._C.__file__,vllm_dual.worker.__file__,flush=True)
    llm,w=init(2,4096)
    counts=[0,0]
    for i,r in enumerate([w.model_runner,w.large_model_runner]):
        def validate(*a,fn=r.execute_model,i=i,r=r,**kw):
            ans=fn(*a,**kw)
            state=r.execute_model_state
            if state is not None:
                assert torch.isfinite(state.logits).all() and torch.isfinite(state.sample_hidden_states).all()
                counts[i]+=1
            return ans
        r.execute_model=validate
    gr=w.grpo_router
    old=gr.decide_device
    def forced(ids,h):
        d=old(ids,h)
        for j,rid in enumerate(ids):
            d[j]=int(len(w.model_runner.requests[rid].output_token_ids) in (0,4,5,31))
        return d
    gr.decide_device=forced
    acts={}
    def commit(rid,i,a):
        assert len(acts.setdefault(rid,[]))==i
        acts[rid].append(int(a))
    gr.commit=commit
    out=llm.generate(['Write prime numbers from 1 to 100','Count up to 50'],SamplingParams(max_tokens=32,ignore_eos=True,temperature=0,repetition_penalty=1.15,seed=42),use_tqdm=False)
    assert len(acts)==2 and all(len(v)==32 and sum(v)==4 for v in acts.values()) and min(counts)>0 and not w.pending_large
    save('smoke.json',dict(actions=acts,finite_forwards=counts,memory=memory(),tokens=[list(x.outputs[0].token_ids) for x in out]))
    print('SMOKE PASS',counts,memory())
if __name__=='__main__':smoke()
