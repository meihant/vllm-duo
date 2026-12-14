"""Independent CUPTI window in a natural long generation. No profiling in formal runs."""
import torch,time,ctypes,json,os,subprocess,sys
from pathlib import Path
def start_profile(w,runners,root):
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    s=next(iter(runners.values()))
    lib=ctypes.CDLL(str(Path('gpu256/activity.so').resolve()))
    lib.now_ns.restype=ctypes.c_uint64
    lib.finish_trace.restype=ctypes.c_size_t
    tags=[]
    syncs=[]
    state={'committed':0}
    torch.cuda._sleep(1)
    def mark(name):
        tags.append(name)
        torch.cuda._sleep(1)
    def decorate(obj,name,category):
        orig=getattr(obj,name)
        def wrapper(*args,**kwargs):
            if not state.get('on'):return orig(*args,**kwargs)
            mark(category)
            result=orig(*args,**kwargs)
            mark('other')
            return result
        setattr(obj,name,wrapper)
    for name,r in runners.items():
        decorate(r,'execute_model',name)
        decorate(r,'sample_tokens','sampling')
    if len(runners)==2:decorate(w.grpo_router,'decide','router')
    # vLLM uses torch.Event for transfer_event. Its class is distinct
    # from torch.cuda.Event. Wrap only the existing token D2H events.
    transfers=[]
    class TimedTransfer:
        def __init__(self,event,kind):
            self.event=event
            self.kind=kind
        def __getattr__(self,key):
            return getattr(self.event,key)
        def synchronize(self):
            if not state.get('on'):return self.event.synchronize()
            start=time.perf_counter()
            ret=self.event.synchronize()
            syncs.append((self.kind,time.perf_counter()-start))
            return ret
    for kind,runner in runners.items():
        transfers.append((runner,runner.transfer_event))
        runner.transfer_event=TimedTransfer(runner.transfer_event,kind)
    def checkpoint(n):
        state['committed']+=n
        if state['committed']>=200000 and 'begin' not in state:
            torch.cuda.synchronize()
            cwd=os.getcwd()
            try:
                os.chdir(root)
                lib.start_trace()
            finally:os.chdir(cwd)
            state.update(first=state['committed'],on=True,begin=lib.now_ns())
        if state.get('on') and state['committed']>=250000:
            torch.cuda.synchronize()
            state.update(end=lib.now_ns(),on=False,last=state['committed'],dropped=lib.finish_trace())
    def finish():
        for runner,ev in transfers:runner.transfer_event=ev
        assert syncs, 'missing sampled-token readback timing'
        state['wait_by_model']={kind:dict(calls=sum(k==kind for k,_ in syncs),
            seconds=sum(dt for k,dt in syncs if k==kind)) for kind in runners}
        assert state.get('last')
        (root/'marks.json').write_text(json.dumps(dict(**state,tags=tags)))
        secs=(state['end']-state['begin'])/1e9
        (root/'profile.json').write_text(json.dumps(dict(output=state['last']-state['first'],tps=(state['last']-state['first'])/secs,small=None,large=None)))
        (root/'host.json').write_text(json.dumps(dict(**state,gpu_event_wait_seconds=sum(dt for _,dt in syncs),event_wait_calls=len(syncs),window_seconds=secs),indent=2))
        subprocess.run([sys.executable,'kv_lab/code/analyze_cupti.py',str(root)],check=True)
    # Wrap only one worker entry per public round. Native vLLM may sample separately.
    for method in ['execute_model','sample_tokens']:
        def wrap(original):
            def invoke(*a,**kw):
                ret=original(*a,**kw)
                seq=getattr(ret,'sampled_token_ids',None)
                if seq:checkpoint(sum(map(len,seq)))
                return ret
            return invoke
        setattr(w,method,wrap(getattr(w,method)))
    return finish
