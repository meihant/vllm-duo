"""Conservative no-eviction occupancy test, equal final 5 GiB KV budget.
One null page per paged pool. The B engine briefly allocates dense pages before rebinding.
"""
from replay import *
from online import install
import vllm_dual.worker as worker_module
from vllm_dual.kv_cache import get_kv_cache_configs
def cap(group,t):
    k,W=(8,0) if group=='D' else tuple(int(x) for x in group.split('_')[1:])
    def pages(b):
        return ((5<<30)-14*1024*(8-k)*W*b)//((144+14*k)*1024*16)
    b=max(i for i in range(1,15) if (pages(i)-1)*16>=i*t)
    count=pages(b)
    if group!='D':
        def reallocate(w,outer):
            def side(r,u):
                conf=get_kv_cache_configs(r.vllm_config,[r.get_kv_cache_spec()],[count*u*1024*16])[0]
                assert conf.num_blocks==count
                return conf
            return side(w.model_runner,112),side(w.large_model_runner,144)
        worker_module.build_kv_configs=reallocate
    llm,w=init(b,t,True)
    if group!='D':st=install(w,group)
    else:st=None
    sc=llm.llm_engine.engine_core.engine_core.scheduler
    pools=[sc.kv_cache_manager,sc.large_kv_cache_manager]
    def available():return [p.block_pool.get_num_free_blocks() for p in pools]
    assert available()==[count-1]*2
    stored=sum(x.nbytes for x in w.model_runner.kv_caches+w.large_model_runner.kv_caches+([] if st is None else st.rings))
    assert stored<=5<<30
    obs=Trace(llm,w,True)
    tok=llm.get_tokenizer();src=load('data/dev.json')
    P=t-128
    prompts=[dict(prompt_token_ids=tok.encode('\n'.join(r['problem'] for r in src[i:]+src))[:P]) for i in range(b)]
    assert all(len(r['prompt_token_ids'])==P for r in prompts)
    state=[]
    orig=sc.update_from_output
    def update(*a,**kw):
        state.append(available())
        return orig(*a,**kw)
    sc.update_from_output=update
    old=w.grpo_router.decide_device
    def force(ids,hidden):
        y=old(ids,hidden);y.fill_(1);return y
    w.grpo_router.decide_device=force
    ans=llm.generate(prompts,params(128),use_tqdm=False)
    assert len(ans)==b and all(len(x.outputs[0].token_ids)==128 for x in ans)
    assert available()==[count-1]*2 and not obs.pre
    peak=np.max(count-1-np.array(state),axis=0)
    # Do not call an admission limit a measured capacity if the pool did not fill.
    save(f'capacity_{group}_{t}.json',dict(t=t,b=b,count=count,stored=stored,preempt=obs.pre,min_free=np.min(state,axis=0).tolist(),peak=peak.tolist(),resident=bool(min(peak)>=b*(t//16)),tokens=(count-1)*16,next_required=(b+1)*(t//16)+1,next_budget=pages(b+1),mem=memory()))
if __name__=='__main__':cap(sys.argv[1],int(sys.argv[2]))
