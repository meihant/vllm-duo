from engine import *
from collections import defaultdict
from dataclasses import replace
def evt():
    e=torch.cuda.Event(enable_timing=True);e.record();return e
class Trace:
    def __init__(self,llm,w,dual,detail=False):
        self.detail=detail
        self.w=w
        self.reset()
        sc=llm.llm_engine.engine_core.engine_core.scheduler
        pre=sc._preempt_request
        def preempt(*a,**kw):
            self.pre+=1
            return pre(*a,**kw)
        sc._preempt_request=preempt
        if not dual:return
        gr=w.grpo_router
        def commit(rid,i,a):
            v=self.acts[rid]
            assert i==len(v),(rid,i,len(v))
            v.append(int(a))
        gr.commit=commit
        if detail:
            def score(m,x,y):
                self.probs.append((list(w.model_runner.input_batch.req_ids),y.detach().sigmoid()))
            gr.head.register_forward_hook(score)
        flush=w._flush_large
        def logged(s,keys):
            calls=[]
            for rid,i in keys:
                plan,meta=w.pending_large[(rid,i)]
                P=len(w.model_runner.requests[rid].prompt_token_ids)
                c,n=plan.large_before,plan.history_len_before
                assert n==P+i and n-c==plan.large_delta
                self.work[rid]+=n-c
                if self.detail:
                    calls.append(dict(rid=rid,i=i,c=c,n=n,P=P,g=max(0,n-1-max(P,c)),wait=sc.small_round-sc.pending_large[(rid,i)][1]))
            if self.detail:start=evt()
            result=flush(s,keys)
            if self.detail:self.flushes.append((calls,start,evt()))
            return result
        w._flush_large=logged
    def reset(self):
        self.acts=defaultdict(list);self.work=defaultdict(int);self.pre=0;self.probs=[];self.flushes=[]
    def finish(self):
        scores=defaultdict(list)
        if self.probs:
            values=torch.cat([v for _,v in self.probs]).tolist()
            for rid,v in zip((r for ids,_ in self.probs for r in ids),values,strict=True):scores[rid].append(v)
        return scores,[dict(calls=c,ms=a.elapsed_time(b)) for c,a,b in self.flushes]
def digest(files):
    h=hashlib.sha256()
    for p in files:h.update(Path(p).read_bytes())
    return h.hexdigest()
def run(group,b,t,parts):
    dual=group!='L'
    llm,w=init(b,t,dual)
    tok=llm.get_tokenizer()
    diag=all(part.startswith('cal') for part in parts)
    trace=Trace(llm,w,dual,diag)
    if group.startswith('B'):
        from online import install
        install(w,group)
    llm.generate(['Fill in numbers: 1 2 3','Prove that 17 is prime.'],SamplingParams(max_tokens=8,temperature=0,ignore_eos=True,repetition_penalty=1.15),use_tqdm=False)
    for part in parts:
        src='data/'+part+'.json'
        rows=load(src)
        out=Path('out')/group/part
        out.mkdir(parents=True,exist_ok=True)
        conf=[group,b,t,part,digest([src,'engine.py','run.py','model_files.sha256',ck]+(['online.py','heads.json','frozen.json'] if group.startswith('B') else []))]
        for start in range(0,len(rows),b):
            path=out/f'{start:03}.json'
            if path.exists():
                assert load(path)['conf']==conf
                continue
            sub=rows[start:start+b]
            prompts,params=prepare(sub,tok,1024 if part=='cal' else None,context_window=t)
            trace.reset()
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            a=time.perf_counter()
            answers=llm.generate(prompts,params,use_tqdm=False)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-a
            mem=memory()
            scores,flushes=trace.finish()
            rec=[]
            for row,o in zip(sub,answers,strict=True):
                r=o.outputs[0];rid=o.request_id
                ids=list(r.token_ids);text=tok.decode(ids,skip_special_tokens=True)
                acts=trace.acts[rid]
                if dual:
                    assert len(acts)==len(ids),(rid,len(ids),list(trace.acts.keys()),len(acts))
                    if diag:assert [int(p>=.2) for p in scores[rid]]==acts
                if row['task']=='lookup':
                    pred=final_section(text)
                    ok=pred==row['verifier']['answer']
                else:
                    graded=grade(row,text,r.finish_reason,None,None)
                    pred=graded['prediction'];ok=graded['status']=='correct'
                rec.append(dict(id=row['id'],rid=rid,P=len(o.prompt_token_ids),prompt=list(o.prompt_token_ids),ids=ids,acts=acts,scores=scores[rid],large=trace.work[rid] if dual else len(o.prompt_token_ids)+len(ids)-1,finish=r.finish_reason,pred=pred,ok=bool(ok and r.finish_reason=='stop') if not diag else None))
            save(path,dict(conf=conf,rows=rec,elapsed=elapsed,mem=mem,preempt=trace.pre,flushes=flushes))
            print(time.strftime('%T'),path,round(elapsed,2),sum(len(x['ids']) for x in rec),sum(sum(x['acts']) for x in rec),[x['finish'] for x in rec],flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:])
