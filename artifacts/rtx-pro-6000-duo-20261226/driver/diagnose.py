import json,time,hashlib,gzip,statistics,struct
from collections import Counter,defaultdict
from pathlib import Path
from time import perf_counter_ns as ns

def bucket(side,rows,positions,context):
    return f"{side}/{max(1,int(rows)).bit_length()}/{int(positions).bit_length() if side=='L' else 0}/{min(4,int(context)//1024)}"

def loadrows(path):
    with gzip.open(path,'rt') as f:return [json.loads(line) for line in f]

class Diagnostic:
    def __init__(self,w,s,c,folder,start):
        import torch
        self.w,self.s,self.c,self.folder=w,s,c,folder
        self.actions=defaultdict(bytearray)
        self.cursors=defaultdict(hashlib.sha256)
        self.summary=Counter()
        self.reasons=Counter()
        self.events=[];self.wait=[];self.waitms=[];self.fl=[];self.queued={}
        self.first=None
        self.undo=[]
        self.sidecounts=Counter()
        self.reference={}
        self.begin=time.perf_counter()
        self.tail=None
        self.large=hasattr(w,'grpo_router') and w.grpo_router is not None
        if not self.large:return
        if c.get('replay'):
            self.reference={str(i+start):r for i,r in enumerate(loadrows(c['replay']))}
            self.replay(w,"_native_token_readback",w.model_runner,False)
            self.replay(w.large_model_runner,"_to_list",w.large_model_runner,True)
        def commit(rid,index,route):
            state=w.dual_request_states[rid]
            req=w.model_runner.requests[rid]
            n=len(req.prompt_token_ids)+index
            assert state.output_index==index==len(self.actions[rid])
            assert len(req.output_token_ids)==index+1 and state.small_num_computed_tokens==n
            assert 0<=state.large_num_computed_tokens<=n
            if route:assert state.large_num_computed_tokens==n
            private=w.large_model_runner.requests.get(rid)
            if private is not None:
                assert private.output_token_ids[-1]==req.output_token_ids[-1]
                assert len(private.prompt_token_ids)+len(private.output_token_ids)==n+1
                if index%128==0 or self.reference and index%32==0:
                    assert private.prompt_token_ids+private.output_token_ids==req.prompt_token_ids+req.output_token_ids
            self.actions[rid].append(route)
            self.cursors[rid].update(struct.pack('iii',n,state.large_num_computed_tokens,req.output_token_ids[-1]))
        self.patch(w.grpo_router,'commit',commit)
        for side,runner in [('S',w.model_runner),('L',w.large_model_runner)]:
            self.hooks(side,runner)
        schedule=s.schedule
        def step():
            out=schedule()
            now=time.perf_counter()
            if len(s.running)<=c['B']/4 and not s.waiting and self.tail is None:self.tail=now
            keys=getattr(out,'dual_flush',None)
            if keys:
                pos=0
                for key in keys:
                    p,old=s.pending_large[key]
                    pos+=p
                    self.wait.append(s.small_round-old)
                    self.waitms.append((now-self.queued.pop(key,now))*1e3)
                self.fl.append((len(keys),pos))
            self.summary['peak_running']=max(self.summary['peak_running'],len(s.running))
            self.summary['resumes']+=len(out.scheduled_cached_reqs.resumed_req_ids)
            return out
        self.patch(s,'schedule',step)
        update=s.update_from_output
        def completed(a,b):
            res=update(a,b)
            now=time.perf_counter()
            for key,_ in getattr(b,'dual_deferred',()) or ():self.queued[key]=now
            return res
        self.patch(s,'update_from_output',completed)
        if c.get('forced'):
            router=w.grpo_router
            real=router.decide_device
            def forced(ids,h):
                acts=real(ids,h)
                return torch.tensor([[0,0,1,1,1,0,1,0][(len(self.actions[r])+int(r))%8] for r in ids],device=acts.device)
            self.patch(router,'decide_device',forced)

    def patch(self,obj,key,fn):
        self.undo.append((obj,key,getattr(obj,key)))
        setattr(obj,key,fn)

    def replay(self,obj,name,runner,large):
        real=getattr(obj,name)
        def read(x):
            result=real(x)
            for i,rid in enumerate(runner.input_batch.req_ids):
                if runner.discard_request_mask.np[i]:continue
                j=len(self.actions[rid]);r=self.reference[rid]
                action=int(r['actions'][j])
                if large:assert action
                expected=r['tokens'][j] if large or not action else -2
                if result[i][0]!=expected and self.first is None:
                    self.first=dict(id=r['id'],index=j,large=large,before=result[i][0],expected=expected)
                result[i][0]=expected
            return result
        self.patch(obj,name,read)

    def hooks(self,side,r):
        import torch
        b=r.input_batch
        seen=set()
        summary=self.summary
        def timed(obj,key):
            real=getattr(obj,key)
            def wrapped(*args,**kw):
                label=side+'_'+key
                if key=='add_request':
                    q=args[0] if args else kw['request']
                    n=q.num_tokens
                    repeat=q.req_id in seen
                    label+=('_again' if repeat else '_first')
                    seen.add(q.req_id)
                    cache=getattr(q,'_packed_prefix',None)
                    shared=getattr(b,'shared',None)
                    if shared is not None:
                        elements=0 if q.req_id in shared.slots else n
                    else:
                        elements=n-cache[1] if b.reuse_token_ids and cache and cache[1]<=n else n
                    summary[label+'_elements']+=elements
                    summary[label+'_copy_bytes']+=4*n if b.reuse_token_ids or shared is not None else 0
                    summary[label+'_rebuild']+=int(repeat and elements==n and b.reuse_token_ids)
                if key=='_make_sampling_metadata':
                    reason=b.prompt_reason() if hasattr(b,'prompt_reason') else 'original'
                    self.reasons[side+'_'+reason]+=1
                t=ns()
                y=real(*args,**kw)
                summary[label+'_ns']+=ns()-t
                summary[label+'_calls']+=1
                if key=='_make_prompt_token_ids_tensor':
                    summary[side+'_prompt_bytes']+=y.numel()*y.element_size()
                    summary[side+'_prompt_elements']+=y.numel()
                if key=='add_request':
                    if getattr(b,'shared',None) is not None or b.reuse_token_ids:
                        assert b.token_ids_cpu[y,:n].tolist()==q.prompt_token_ids+q.output_token_ids
                return y
            self.patch(obj,key,wrapped)
        for key in ['add_request','_make_prompt_token_ids_tensor','_make_sampling_metadata']:timed(b,key)
        timed(r,'_update_states')
        real=r.execute_model
        def forward(out,*args,**kw):
            n=len(out.num_scheduled_tokens)
            if not n:return real(out,*args,**kw)
            summary[side+'_forwards']+=1
            summary[side+'_positions']+=sum(out.num_scheduled_tokens.values())
            if self.c.get('profile') and len(self.events)<4096:
                ctx=sum(x.num_tokens for x in self.s.running)/max(1,len(self.s.running))
                key=bucket(side,n,sum(out.num_scheduled_tokens.values()),ctx)
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record()
                t=ns()
                ans=real(out,*args,**kw)
                cpu=ns()-t
                b.record()
                self.events.append((key,a,b,cpu))
                return ans
            return real(out,*args,**kw)
        self.patch(r,'execute_model',forward)

    def finish(self):
        import torch
        torch.cuda.synchronize()
        for o,k,f in reversed(self.undo):setattr(o,k,f)
        elapsed=time.perf_counter()
        samples=defaultdict(list)
        for k,a,b,cpu in self.events:samples[k].append((a.elapsed_time(b),cpu/1e6))
        def p95(x):return sorted(x)[int(.95*(len(x)-1))] if x else None
        data=dict(counters=self.summary,metadata=self.reasons,first_divergence=self.first,
            waits=Counter(self.wait),wait_ms_p95=p95(self.waitms),flushes=self.fl,
            tail_s=elapsed-self.tail if self.tail else None,events_ms_gpu_cpu=samples,
            reasons=getattr(getattr(self.s,'dynamic',None),'counts',{}),
            overlap=getattr(self.w,'overlap_stats',None))
        self.folder.write_text(json.dumps(data))
        return data
