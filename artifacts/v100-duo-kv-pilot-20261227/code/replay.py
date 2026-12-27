from run import *
from vllm_dual.worker import DEFER_LARGE
import numpy as np
class Replay:
    def __init__(self,w):
        self.w=w
        self.plan={}
        sm=w.model_runner; lg=w.large_model_runner
        old=w._native_token_readback
        big=lg._to_list
        def overwrite(r,fn,t,small):
            rows=fn(t)
            if not self.plan:return rows
            for rid,row in zip(r.input_batch.req_ids,rows,strict=True):
                x=self.plan[rid]
                i=len(sm.requests[rid].output_token_ids)
                act=x['acts'][i];token=x['ids'][i]
                if small:
                    self.flips+=int((row[0]==DEFER_LARGE)!=bool(act))
                    if act:row[0]=DEFER_LARGE;continue
                else:assert act
                if row[0]!=DEFER_LARGE:self.diffs+=int(row[0]!=token)
                row[0]=token
            return rows
        w._native_token_readback=lambda t:overwrite(sm,old,t,True)
        lg._to_list=lambda t:overwrite(lg,big,t,False)
    def prepare(self,rows,offset):
        self.plan={str(offset+i):r for i,r in enumerate(rows)}
        self.diffs=self.flips=0
class Oracle:
    def __init__(self,w):
        self.data=[]
        r=w.large_model_runner
        orig=r.execute_model
        def replay(s):
            result=orig(s)
            state=r.execute_model_state
            batch=r.input_batch
            # Original fully populated the private paged KV. Reissue the same
            # batch twice with identical row order, page tables and endpoints.
            full=s.num_scheduled_tokens
            short={};gaps=[];starts=[];ends=[]
            for i,rid in enumerate(batch.req_ids):
                c=int(batch.num_computed_tokens_cpu[i]);n=c+full[rid]
                P=len(w.model_runner.requests[rid].prompt_token_ids)
                g=max(0,n-max(c,P)-1)
                assert n==P+len(w.model_runner.requests[rid].output_token_ids)
                short[rid]=full[rid]-(g if c>=P else 0)
                gaps.append(g);starts.append(c);ends.append(n)
            skipped=sum(full.values())-sum(short.values())
            row=dict(g=gaps,c=starts,n=ends,skipped=skipped,total=sum(full.values()))
            if not skipped:
                self.data.append((row,None,None,None));return result
            # Exercise the same paged scatter used by the physical mapper.
            from mapping import scatter
            slots=[]
            for i,rid in enumerate(batch.req_ids):
                for pos in range(starts[i],ends[i]-short[rid]):
                    slots.append(r.requests[rid].block_ids[0][pos//16]*16+pos%16)
            ix=torch.tensor(slots,device='cuda');blocks,off=ix//16,ix%16
            real=[k[blocks,:,off] for k in r.kv_caches]
            scatter(r.kv_caches,blocks,off,real)
            old=r._update_states
            r._update_states=lambda *a,**kw:None
            try:
                def f(count):
                    r.execute_model_state=None
                    b=replace(s,num_scheduled_tokens=count,total_num_scheduled_tokens=sum(count.values()))
                    for i,rid in enumerate(batch.req_ids):
                        batch.num_computed_tokens_cpu[i]=ends[i]-count[rid]
                    a=evt();orig(b);e=evt()
                    return a,e,r.execute_model_state.logits
                # Exact last to restore all writes, including the final slot.
                a,e,y=f(short);u,v,z=f(full)
                diff=torch.stack([(y-z).abs().max(),(y.argmax(-1)!=z.argmax(-1)).sum().float()])
                self.data.append((row,(a,e),(u,v),diff))
            finally:
                r._update_states=old
                r.execute_model_state=state
                for i,c in enumerate(starts):batch.num_computed_tokens_cpu[i]=c
            return result
        r.execute_model=replay
    def finish(self):
        out=[]
        for row,a,b,d in self.data:
            if a:
                row.update(ideal_ms=a[0].elapsed_time(a[1]),base_ms=b[0].elapsed_time(b[1]),diff=d.tolist())
            out.append(row)
        self.data=[]
        return out
def params(n):
    return SamplingParams(max_tokens=n,temperature=0,ignore_eos=True,repetition_penalty=1.15,seed=42)
def bench(b,t,mode):
    llm,w=init(b,t,mode!='L')
    tok=llm.get_tokenizer()
    if mode=='oracle':
        llm.generate(['Write a proof','Give an example'],params(16),use_tqdm=False)
        replay=Replay(w);oracle=Oracle(w);offset=2
        dest=Path('oracle');dest.mkdir(exist_ok=True)
        for p in sorted(Path('out/D/cal').glob('*.json')):
            path=dest/p.name
            if path.exists():continue
            rows=load(p)['rows']
            replay.prepare(rows,offset);offset+=len(rows)
            ans=llm.generate([{'prompt_token_ids':r['prompt']} for r in rows],[params(len(r['ids'])) for r in rows],use_tqdm=False)
            torch.cuda.synchronize()
            assert all(list(o.outputs[0].token_ids)==r['ids'] for o,r in zip(ans,rows))
            data=oracle.finish()
            assert sum(len(x['g']) for x in data)==sum(sum(r['acts']) for r in rows)
            save(path,dict(flushes=data,diffs=replay.diffs,flips=replay.flips))
            print(path,len(data),replay.diffs,replay.flips,flush=True)
        return
    rows=load('data/dev.json')
    dual=mode!='L'
    obs=Trace(llm,w,dual)
    rp=Replay(w) if dual else None
    off=0
    if mode.startswith('A'):
        from mapping import Mapper
        mapper=Mapper(w,mode)
    if mode.startswith('B'):
        from online import install
        install(w,mode)
    for P in ([512,3072] if t==4096 else [7168]):
        folder=Path('timing')/f'{t}_{b}_{P}'
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/(mode+'.json')
        if path.exists():continue
        inputs=[]
        for j in range(b):
            stream=tok.encode('\n'.join(x['problem'] for x in rows[j::b]+rows))
            inputs.append(dict(prompt_token_ids=stream[:P]))
        ref=folder/'ref.json'
        if dual and not ref.exists():
            assert mode=='D'
            obs.reset();rp.plan={}
            out=llm.generate(inputs,params(512),use_tqdm=False)
            off+=b
            save(ref,[dict(ids=list(x.outputs[0].token_ids),acts=obs.acts[x.request_id]) for x in out])
        plan=load(ref) if dual else None
        raw=[]
        for i in range(7):
            obs.reset()
            if dual:rp.prepare(plan,off)
            if mode.startswith('A'):mapper.stats.clear()
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            outputs=llm.generate(inputs,params(512),use_tqdm=False)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start;off+=b
            assert not obs.pre and all(len(o.outputs[0].token_ids)==512 for o in outputs)
            if dual:assert all(list(o.outputs[0].token_ids)==x['ids'] and obs.acts[o.request_id]==x['acts'] for o,x in zip(outputs,plan))
            raw.append(dict(warm=i<2,mapping=dict(mapper.stats) if mode.startswith('A') else {},sec=elapsed,tps=512*b/elapsed,mem=memory(),flips=rp.flips if dual else None,diffs=rp.diffs if dual else None,large=sum(obs.work.values()) if dual else (P+511)*b))
            print(path,i,elapsed,flush=True)
        save(path,dict(raw=raw,q=np.percentile([x['sec'] for x in raw[2:]],[25,50,75]).tolist()))
if __name__=='__main__':bench(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
