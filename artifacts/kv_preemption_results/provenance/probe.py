import ctypes
from pathlib import Path
from collections import Counter
import time,json,sys,os
import pynvml as nv
import torch
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
nv.nvmlInit()
handle=nv.nvmlDeviceGetHandleByIndex(0)
def energy():
    return nv.nvmlDeviceGetTotalEnergyConsumption(handle)/1000
def measure(llm,prompts,capped,params,dual,out):
    root=Path(out).resolve()
    root.mkdir(parents=True,exist_ok=True)
    if dual:
        from vllm_dual.trace import SUMMARIES
        from vllm_dual.native import NativeMargin
    metrics=[]
    tags=[]
    prof=False
    def marker(name):
        tags.append(name)
        torch.cuda._sleep(1)
    orig=GPUModelRunner.execute_model
    def forward(self,scheduler_output,*a,**kw):
        sched=scheduler_output
        n=sched.total_num_scheduled_tokens
        which="small" if self.model_config.hf_config.hidden_size==1024 else "large"
        if n:
            metrics.append((time.monotonic(),which,n,len(sched.num_scheduled_tokens),len(sched.preempted_req_ids or ()),len(sched.scheduled_new_reqs)))
        if prof and n: marker(which)
        result=orig(self,sched,*a,**kw)
        if prof and n: marker("other")
        return result
    GPUModelRunner.execute_model=forward
    def wrap(cls,method,name):
        original=getattr(cls,method)
        def decorated(self,*a,**kw):
            marker(name)
            result=original(self,*a,**kw)
            marker("other")
            return result
        setattr(cls,method,decorated)
    print('WARMUP',flush=True)
    llm.generate(prompts,capped(64),use_tqdm=False)
    torch.cuda.synchronize()
    if os.getenv("PROFILE_ONLY"):
        lib=ctypes.CDLL(str(Path("gpu256/activity.so").resolve()))
        lib.now_ns.restype=ctypes.c_uint64
        lib.finish_trace.restype=ctypes.c_size_t
        torch.cuda._sleep(1)
        torch.cuda.synchronize()
        wrap(GPUModelRunner,'sample_tokens','sampling')
        if dual: wrap(NativeMargin,'decide','router')
        os.chdir(root)
        lib.start_trace()
        prof=True
    phases=[('profile',capped(256))] if prof else [('fixed',capped(512)),('natural',params)]
    for phase,sp in phases:
        if dual: SUMMARIES.clear()
        metrics.clear()
        torch.cuda.synchronize()
        print('BEGIN',phase,flush=True)
        ej=energy()
        start=time.monotonic()
        if prof: begin=lib.now_ns()
        results=llm.generate(prompts,sp,use_tqdm=phase=='natural')
        torch.cuda.synchronize()
        if prof: end=lib.now_ns()
        stop=time.monotonic()
        joules=energy()-ej
        if prof:
            lost=lib.finish_trace()
            (root/'marks.json').write_text(json.dumps(dict(begin=begin,end=end,dropped=lost,tags=tags)))
        assert len(results)==len(prompts)
        lengths=[len(r.outputs[0].token_ids) for r in results]
        nt=sum(lengths)
        if phase!='natural': assert len(set(lengths))==1 and lengths[0]==sp.max_tokens
        if dual: assert all(SUMMARIES[r.request_id]['tokens']==n for r,n in zip(results,lengths))
        count=sum(SUMMARIES[r.request_id]['large_tokens'] for r in results) if dual else nt
        h=sum(SUMMARIES[r.request_id]['large_history_tokens'] for r in results) if dual else sum(len(r.prompt_token_ids) for r in results)+nt-len(results)
        d=dict(phase=phase,start=start,stop=stop,seconds=stop-start,joules=joules,output=nt,tps=nt/(stop-start),input=sum(len(p['prompt_token_ids']) for p in prompts),large_output=count,large_history=h,finish=Counter(r.outputs[0].finish_reason for r in results))
        for model in ['small','large']:
            values=[row for row in metrics if row[1]==model]
            d[model]=dict(positions=sum(row[2] for row in values),rows=sum(row[3] for row in values),steps=len(values),preempt=sum(row[4] for row in values),new=sum(row[5] for row in values))
        (root/(phase+'.steps.json')).write_text(json.dumps(metrics))
        (root/(phase+'.json')).write_text(json.dumps(d,indent=2))
        print('END',d,flush=True)
        if phase=='natural':
            baseline=[json.loads(line) for line in Path('speed256/graph/'+('native_margin' if dual else 'large')+'.jsonl').read_text().splitlines()]
            same=sum(list(r.outputs[0].token_ids)==p['output_token_ids'] for r,p in zip(results,baseline,strict=True))
            print('MATCHED_PREVIOUS',same,flush=True)

