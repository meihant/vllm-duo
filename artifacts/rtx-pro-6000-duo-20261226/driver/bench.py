from engine import *
from diagnose import Diagnostic,loadrows
import hashlib,resource,math,gzip,re,statistics
from collections import Counter
from tools.grading import mmlu
from tools.grading.tasks import final_section
def digest(x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,default=str,indent=2))
def pct(v,f):return sorted(v)[math.ceil(f*len(v))-1] if v else None
def clean(llm,w,s):
    assert not s.requests and not s.running and not s.waiting
    if s.has_finished_requests():llm.llm_engine.engine_core.engine_core.step()
    assert not w.model_runner.requests and not getattr(w,'pending_large',{}) and not getattr(s,'pending_large',{})
    if hasattr(w,'large_model_runner'):
        assert not w.large_model_runner.requests and not w.dual_request_states
        assert not getattr(getattr(w,'shared',None),'slots',{})
    for key in ['kv_cache_manager','large_kv_cache_manager']:
        if hasattr(s,key):
            p=getattr(s,key).block_pool
            assert p.get_num_free_blocks()==p.num_gpu_blocks-1,(key,p.get_num_free_blocks(),p.num_gpu_blocks)
def run(folder,c):
    import torch
    init=time.perf_counter()
    llm,w,s,eff=setup(c)
    init=time.perf_counter()-init
    save(folder/'effective.json',eff)
    assert all(x['skip']==bool(c.get('exp_skip_prompt')) and x['kv_dtype']=='torch.bfloat16' and 'TritonAttention' in x['backend'] for x in eff['runners'])
    rows=json.load(open(root/'splits'/(c['split']+'.json')))[:c['n']]
    warm=json.load(open(root/'splits/warm.json'))[:c['B']]
    if not c.get("pure"):
        warm_routes=Counter()
        commit=w.grpo_router.commit
        def count(rid,index,route):
            warm_routes[route]+=1
            return commit(rid,index,route)
        w.grpo_router.commit=count
    y,wt=generate(llm,warm,64)
    if not c.get("pure"):
        w.grpo_router.commit=commit
        assert w.merged_readbacks and set(warm_routes)=={0,1}
        print('WARM_ROUTES',warm_routes,flush=True)
    clean(llm,w,s)
    start=len(y)
    print('WARM',init,wt,flush=True)
    results={}
    preempt=s._preempt_request
    pre=Counter()
    def evict(r,timestamp):
        pre['events']+=1;pre['recompute']+=r.num_computed_tokens
        return preempt(r,timestamp)
    s._preempt_request=evict
    for cap in c['modes']:
        name=str(cap or 'natural')
        pre.clear()
        torch.cuda.reset_peak_memory_stats()
        diag=Diagnostic(w,s,c,folder/(name+'.diag.json'),start) if c.get('diag') else None
        if hasattr(s,'dynamic') and s.dynamic is not None:
            s.dynamic.counts.clear();s.dynamic.rows=s.dynamic.positions=0.
        if hasattr(w,'overlap_stats'):w.overlap_stats=[0,0,0]
        y,seconds=generate(llm,rows,cap)
        data=diag.finish() if diag else {}
        clean(llm,w,s)
        print('GENERATED',name,len(y),seconds,flush=True)
        items=[]
        for o,row in zip(y,rows,strict=True):
            assert o.prompt_token_ids==row['prompt_token_ids']
            v=o.outputs[0];mt=o.metrics;n=len(v.token_ids)
            assert not mt.is_corrupted and n<=8192-len(row['prompt_token_ids'])
            pred=mmlu.parse(final_section(v.text)) if not cap and not c.get('replay') else None
            options=set(re.findall(r'^([A-J])[.)]\s',row['problem'],re.M))
            if pred not in options:pred=None
            actions=''.join(map(str,diag.actions[o.request_id])) if diag and diag.large else None
            if actions is not None:assert len(actions)==n
            items.append(dict(id=row['id'],rid=o.request_id,tokens=list(v.token_ids),length=n,finish=v.finish_reason,
                actions=actions,cursor=diag.cursors[o.request_id].hexdigest() if actions else None,
                prediction=pred,correct=bool(pred==row['verifier']['answer']),text=v.text,
                ttft=mt.first_token_latency,completion=mt.last_token_ts-mt.queued_ts,
                tpot=(mt.last_token_ts-mt.first_token_ts)/max(1,n-1),queued=mt.queued_ts,scheduled=mt.scheduled_ts,last=mt.last_token_ts))
        if c.get('replay'):
            assert all(i['tokens']==ref['tokens'] and i['actions']==ref['actions'] for i,ref in zip(items,loadrows(c['replay']),strict=True))
        with gzip.open(folder/(name+'.jsonl.gz'),'wt',compresslevel=2) as f:
            for item in items:f.write(json.dumps(item,ensure_ascii=False)+'\n')
        total=sum(x['length'] for x in items);num=len(items)
        ok=sum(x['correct'] for x in items)
        scored=not cap and not c.get('replay')
        ends=sorted(x['last'] for x in items)
        active=peak=0
        for _,step in sorted([(x['scheduled'],1) for x in items]+[(x['last'],-1) for x in items]):
            active+=step
            peak=max(peak,active)
        obs=data.get('counters',{})
        big=sum((x['actions'] or '').count('1') for x in items) if diag and diag.large else None
        if big is not None:assert 0<big<total
        if c.get("exp_skip_prompt") and diag:
            assert all(data['metadata'].get(k+'_skip',0)>0 for k in ('S','L')),data['metadata']
        result=dict(seconds=seconds,requests=num,qps=num/seconds,tokens=total,tps=total/seconds,mean_len=total/num,
            accuracy=ok/num if scored else None,correct_per_s=ok/seconds if scored else None,
            invalid=sum(i['prediction'] is None for i in items) if scored else None,
            truncated=sum(i['finish']=='length' for i in items)/num,
            init=init,warm=wt,rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
            gpu_reserved_gib=torch.cuda.max_memory_reserved()/2**30,preemptions=pre['events'],recompute=pre['recompute'],
            tokens_hash=digest([i['tokens'] for i in items]),actions_hash=digest([i['actions'] for i in items]) if big is not None else None,
            cursor_hash=digest([i['cursor'] for i in items]) if big is not None else None,
            big_ratio=big/total if big is not None else None,
            tail_s=ends[-1]-ends[-max(1,c['B']//4)] if num>c['B']//4 else None,
            wait_p95_ms=data.get('wait_ms_p95'),peak_running=obs.get('peak_running'),peak_in_flight=peak,
            small_per_k=obs.get('S_forwards',0)*1000/total if diag else None,
            large_per_k=obs.get('L_forwards',0)*1000/total if diag else None,
            large_positions=obs.get('L_positions'),flushes=obs.get('L_forwards'))
        for k in ('ttft','completion','tpot'):
            for p in (50,95):result[k+str(p)]=pct([i[k] for i in items],p/100)
        results[name]=result
        start+=len(y)
        print(json.dumps(result),flush=True)
    save(folder/'result.json',results)
if __name__=='__main__':
    folder=Path(sys.argv[1]).resolve()
    run(folder,json.load(open(folder/'config.json')))
