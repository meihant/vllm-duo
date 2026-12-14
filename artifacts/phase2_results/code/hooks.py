"""CPU-only measurement hooks for the single-GPU synchronous full-attention test."""
import time
import gzip,json,statistics,math
from collections import Counter,defaultdict
import numpy as np

def dist(items):
    return {} if not items else dict(mean=statistics.mean(items),p50=float(np.median(items)),p90=float(np.percentile(items,90)),peak=max(items),min=min(items))

def need(pool,req):
    # No APC, sliding window, speculative or external blocks in this workload.
    return pool.coordinator.get_num_blocks_to_allocate(request_id=req.request_id,num_tokens=req.num_tokens,
        new_computed_blocks=pool.empty_kv_cache_blocks.blocks,num_encoder_tokens=0)

class Meter:
    def __init__(self,s,w,pools,runners,cfg,root,free):
        self.s,self.w,self.pools,self.runners=s,w,pools,runners
        self.cfg,self.root,self.free=cfg,root,free
        self.active=False
        self.initial=free()
        self.dual='small' in pools
        self.guard=cfg['guard_tokens']
        self.order={}
        self.actions=defaultdict(bytearray)
        self.trace=None
        self.step=0
        self.blocked=Counter()
        self.fail=Counter()
        self.epochs=Counter()
        self.pre=[]
        self.steps=[]
        self.batches=[]
        self.zeros=0
        self.owed=None
        self.fallback=0
        self.delays=[]
        self.open_delay={}

    def begin(self):
        self.order.clear()
        self.actions.clear()
        self.blocked.clear()
        self.fail.clear()
        self.fallback=self.step=self.zeros=0
        self.active=True
        if self.cfg['detail']:
            from audit import Audit
            self.trace=Audit(self)
            self.trace.install()

    def admit(self,req):
        s=self.s
        if self.owed is None:
            self.owed={k:sum(max(0,need(m,r)) for r in s.running) for k,m in self.pools.items()}
        guard=self.guard
        if self.cfg['restore_only'] and req.status.name!='PREEMPTED':guard=0
        extra=(len(s.running)+1)*math.ceil(guard/s.block_size)
        free=self.free()
        demand={k:self.owed[k]+max(0,need(m,req)) for k,m in self.pools.items()}
        for k in demand:
            if free[k]<demand[k]+extra:
                if not s.running and all(free[p]>=demand[p] for p in demand):
                    self.fallback+=1
                    break
                self.blocked[k+'.'+req.status.name]+=1
                if self.active:
                    rid=req.request_id
                    if rid not in self.open_delay:
                        self.open_delay[rid]=dict(rid=rid,first=self.step,blocks=0,reason=k,
                            physical=free[k]<demand[k],status=req.status.name)
                    self.open_delay[rid]['blocks']+=1
                return False
        # Small allocates immediately. Large allocations lag until super.schedule returns.
        self.owed['large']=demand['large']
        if req.request_id in self.open_delay:
            item=self.open_delay.pop(req.request_id)
            self.delays.append(dict(item,admitted=self.step,wait_steps=self.step-item['first']))
        return True

    def install(self):
        s,w=self.s,self.w
        s.max_num_running_reqs=self.cfg['resident_cap']
        add=s.add_request
        def add_request(request,*args,**kw):
            if self.active:self.order[request.request_id]=len(self.order)
            return add(request,*args,**kw)
        s.add_request=add_request
        base=s.schedule
        def schedule():
            self.owed=None
            if self.active:self.step+=1
            out=base()
            if self.active:
                self.zeros=0 if out.total_num_scheduled_tokens else self.zeros+1
                if self.zeros>=8:
                    raise RuntimeError(('stalled',self.step,self.free(),len(s.running),len(s.waiting),len(getattr(s,'pending_large',{}))))
                self.steps.append((self.step,len(s.running),len(s.waiting),len(getattr(s,'pending_large',{})),self.free(),out.total_num_scheduled_tokens))
                if self.trace:self.trace.step(out)
            return out
        s.schedule=schedule
        preempt=s._preempt_request
        def victim(request,timestamp):
            if self.active:
                rid=request.request_id
                self.epochs[rid]+=1
                self.pre.append((self.step,rid,request.num_output_tokens))
                if self.trace:self.trace.before(request)
            preempt(request,timestamp)
            if self.active and self.trace:self.trace.after(request)
        s._preempt_request=victim
        for name,pool in self.pools.items():
            self.wrap_alloc(name,pool)
            self.wrap_runner(name,self.runners[name])
        if self.dual:
            commit=w.grpo_router.commit
            def record(rid,index,action):
                if self.active:
                    a=self.actions[rid]
                    assert len(a)==index,(rid,index,len(a))
                    a.append(action)
                return commit(rid,index,action)
            w.grpo_router.commit=record

    def wrap_alloc(self,name,pool):
        alloc=pool.allocate_slots
        def allocate(request,*args,**kw):
            if self.guard is not None and name=='small' and request.status.name in ('WAITING','PREEMPTED'):
                if not self.admit(request):return None
            blocks=alloc(request,*args,**kw)
            if blocks is None and self.active:
                phase=request.status.name
                self.fail[name+'.'+phase]+=1
                if self.trace:self.trace.failure(request,name,phase)
            return blocks
        pool.allocate_slots=allocate

    def wrap_runner(self,name,runner):
        execute=runner.execute_model
        def measured(scheduler_output,*args,**kw):
            o=scheduler_output
            n=o.total_num_scheduled_tokens
            if n and self.active:
                c=o.scheduled_cached_reqs
                spans=list(zip(c.req_ids,c.num_computed_tokens))
                spans.extend((r.req_id,r.num_computed_tokens) for r in o.scheduled_new_reqs)
                self.batches.append((self.step,name,n,spans,o.num_scheduled_tokens.copy()))
            return execute(o,*args,**kw)
        runner.execute_model=measured

    def replay(self,gold):
        # At the CPU readback boundary, before vLLM writes any sampled token.
        self.cover=Counter()
        routes=[bytes.fromhex(row['actions']) for row in gold]
        def patch(runner):
            native=runner._to_list
            def forced(ids):
                out=native(ids)
                begin=time.perf_counter_ns()
                for rid,tokens in zip(runner.input_batch.req_ids,out,strict=True):
                    if tokens:
                        pos=self.s.requests[rid].num_output_tokens
                        tokens[0]=gold[self.order[rid]]['tokens'][pos]
                self.cover["token_ns"]+=time.perf_counter_ns()-begin
                return out
            runner._to_list=forced
        for runner in self.runners.values():patch(runner)
        if self.dual:
            old=self.w._native_token_readback
            def tags(tensor):
                out=old(tensor)
                begin=time.perf_counter_ns()
                for rid,t in zip(self.w.model_runner.input_batch.req_ids,out,strict=True):
                    t[0]=-2 if routes[self.order[rid]][self.s.requests[rid].num_output_tokens] else 0
                self.cover["route_ns"]+=time.perf_counter_ns()-begin
                return out
            self.w._native_token_readback=tags

    def finish(self,items,state):
        from analyze import summarize
        assert not self.open_delay
        if self.guard is not None:
            (self.root/'delays.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in self.delays))
        return summarize(self,items,state)
