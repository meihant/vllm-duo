"""Exercise a real cancellation at a deferred token without modifying engine code."""
import json

def cancel(llm,core,s,w,prompts,params,drain,root):
    engine=llm.llm_engine
    for i,p in enumerate(prompts[:6]):
        engine.add_request('cancel-'+str(i),p,params(96,True))
    stopped=None
    done={}
    for step in range(400):
        if not engine.has_unfinished_requests():break
        for result in engine.step():
            if result.finished:done[result.request_id]=len(result.outputs[0].token_ids)
        if not stopped and s.pending_large:
            rid,idx=next(iter(s.pending_large))
            assert (rid,idx) in w.pending_large
            before=[v.block_pool.get_num_free_blocks() for v in (s.kv_cache_manager,s.large_kv_cache_manager)]
            engine.abort_request([rid])
            stopped=dict(rid=rid,step=step,index=idx,before=before,after=[v.block_pool.get_num_free_blocks() for v in (s.kv_cache_manager,s.large_kv_cache_manager)],
                         pending_after_abort=[(rid,idx) in v.pending_large for v in (s,w)])
    state=drain()
    (root/'cancel.json').write_text(json.dumps(dict(cancelled=stopped,normal=done,final=state),indent=2))
    assert stopped and stopped['rid'] not in done and len(done)==5 and all(n==96 for n in done.values())
