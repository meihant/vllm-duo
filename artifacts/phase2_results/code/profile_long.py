"""Standalone CUPTI replay. Activity enabled only for three predeclared windows."""
import torch,os,json,ctypes,gzip
from pathlib import Path

class Trace:
    def __init__(self,m,root):
        self.root=root
        self.m=m
        self.on=False
        self.tags=[]
        self.host=[]
        self.shapes=[]
        self.metadata={}
        self.phase=None
        self.lib=ctypes.CDLL(str(Path('phase2/activity.so').resolve()))
        self.lib.now_ns.restype=ctypes.c_uint64
        self.lib.finish_trace.restype=ctypes.c_size_t
        self.now=self.lib.now_ns
        torch.cuda._sleep(1)
        self.cpu(m.s,'schedule','scheduler',True)
        self.cpu(m.s,'update_from_output','update')
        if m.dual:self.stage(m.w.grpo_router,'decide','router')
        for k,r in m.runners.items():self.install(k,r)
        cwd=os.getcwd()
        try:
            os.chdir(root)
            self.lib.start_trace()
        finally:os.chdir(cwd)
    def mark(self,tag):
        self.tags.append([self.m.step,tag])
        torch.cuda._sleep(1)
    def cpu(self,obj,name,category,sched=False):
        orig=getattr(obj,name)
        def capture(*a,**kw):
            if not self.on:return orig(*a,**kw)
            start=self.now()
            result=orig(*a,**kw)
            self.host.append([start,self.now(),self.m.step,category])
            return result
        setattr(obj,name,capture)
    def stage(self,obj,name,tag,runner=False):
        orig=getattr(obj,name)
        def wrap(*a,**kw):
            if not self.on or (runner and not a[0].total_num_scheduled_tokens):return orig(*a,**kw)
            before=self.phase
            self.phase=tag
            self.mark(tag)
            t=self.now()
            out=orig(*a,**kw)
            self.host.append([t,self.now(),self.m.step,tag])
            self.mark(before or 'other')
            self.phase=before
            return out
        setattr(obj,name,wrap)
    def install(self,k,r):
        # Save host-side rows to allow a subsequent offline metadata experiment.
        # Only the profiler records them. No device reads or waits.
        orig_prepare=r._prepare_inputs
        def prepare(o,scheduled,*a,**kw):
            out=orig_prepare(o,scheduled,*a,**kw)
            if self.m.dual:
                n=o.total_num_scheduled_tokens
                nr=len(scheduled)
                tab=r.input_batch.block_table[0]
                self.metadata[self.m.step]=(k,list(r.input_batch.req_ids),
                    scheduled.copy(),r.positions.np[:n].copy(),tab.slot_mapping.np[:n].copy(),
                    r.query_start_loc.np[:nr+1].copy(),r.seq_lens.np[:nr].copy(),
                    r.discard_request_mask.np[:nr].copy())
            return out
        r._prepare_inputs=prepare
        self.stage(r,'execute_model',k,True)
        self.stage(r,'sample_tokens','sample_'+k)
        self.stage(r.model,'compute_logits','head_'+k)
        for name in ('_update_states','_prepare_inputs','_build_attention_metadata','_preprocess','_model_forward'):
            self.cpu(r,name,name)
        for name in ('commit_block_table','commit_slot_mapping','compute_slot_mapping'):
            self.cpu(r.input_batch.block_table[0],name,name)
        obj=r.transfer_event
        outer=self
        class Wait:
            def __getattr__(self,key):return getattr(obj,key)
            def synchronize(self):
                if not outer.on:return obj.synchronize()
                t=outer.now()
                result=obj.synchronize()
                outer.host.append([t,outer.now(),outer.m.step,'wait_'+k])
                return result
        r.transfer_event=Wait()
        det=r._determine_batch_execution_and_padding
        def describe(*a,**kw):
            ret=det(*a,**kw)
            if self.on:self.shapes.append([self.m.step,k,kw['num_reqs'],kw['num_tokens'],ret[1].num_tokens,str(ret[0])])
            return ret
        r._determine_batch_execution_and_padding=describe
    def begin(self,row):
        torch.cuda.synchronize()
        self.lib.resume_trace()
        self.on=True
        row.update(begin=self.now(),tag_start=len(self.tags))
    def end(self,row):
        torch.cuda.synchronize()
        row.update(stop=self.now(),tag_end=len(self.tags))
        self.on=False
        self.lib.pause_trace()
    def close(self):
        dropped=self.lib.finish_trace()
        with gzip.open(self.root/'annotations.json.gz','wt') as f:
            json.dump(dict(dropped=dropped,host=self.host,tags=self.tags,shapes=self.shapes),f)
        if self.metadata:
            import pickle
            with open(self.root/'metadata.bin','wb') as f:pickle.dump(self.metadata,f,protocol=5)
        assert not dropped,dropped
