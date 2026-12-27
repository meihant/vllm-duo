"""Instrument separately from throughput. Host submission timestamps after sampled output."""
from replay import *
class Intervals:
    def __init__(self,llm,w,dual):
        self.times=defaultdict(list);self.pages=[];self.point=[]
        self.sc=llm.llm_engine.engine_core.engine_core.scheduler
        self.dual=dual
        self.track=False
        self.pref=None
        self.start=0
        if dual:
            orig=w.grpo_router.commit
            def commit(rid,i,a):
                orig(rid,i,a)
                if self.track:self.times[rid].append(time.perf_counter()-self.start)
            w.grpo_router.commit=commit
        else:
            r=w.model_runner
            old=r._to_list
            def track(ids):
                x=old(ids)
                if self.track:
                    t=time.perf_counter()-self.start
                    for key in r.input_batch.req_ids:self.times[key].append(t)
                return x
            r._to_list=track
        step=self.sc.update_from_output
        def measured(*a,**kw):
            ans=step(*a,**kw)
            if self.track:
                sc=self.sc
                free=[sc.kv_cache_manager.block_pool.get_num_free_blocks()]
                if dual:free.append(sc.large_kv_cache_manager.block_pool.get_num_free_blocks())
                self.pages.append(free)
                if self.pref is None and self.times:
                    self.pref=memory()
                    torch.cuda.reset_peak_memory_stats()
                if len(self.pages)%32==0:self.point.append(memory())
            return ans
        self.sc.update_from_output=measured
    def finish(self):
        samples=[]
        for rid,t in self.times.items():
            assert len(t)==512
            samples.append(dict(rid=rid,ttft=t[0],decode=t[-1]-t[0],tpot=(t[-1]-t[0])/511,p95=float(np.percentile(np.diff(t),95)),timestamps=t))
        return dict(samples=samples,free_pages=self.pages,prefill=self.pref,stable=self.point,final=memory())
def run_profile(mode,b,t):
    dual=mode!='L';llm,w=init(b,t,dual)
    if mode.startswith('B'):
        from online import install
        install(w,mode)
    if mode.startswith('A'):
        from mapping import Mapper
        Mapper(w,mode)
    llm.generate(['Warm up.'],params(8),use_tqdm=False)
    rp=Replay(w) if dual else None
    off=1
    inst=Intervals(llm,w,dual)
    rows=load('data/dev.json')
    for P in ([7168] if t==8192 else [512,3072]):
        folder=Path('timing')/f'{t}_{b}_{P}'
        stream=[llm.get_tokenizer().encode('\n'.join(x['problem'] for x in rows[j::b]+rows))[:P] for j in range(b)]
        if dual:rp.prepare(load(folder/'ref.json'),off)
        inst.track=True;inst.times.clear();inst.pages.clear();inst.point.clear();inst.pref=None
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        inst.start=time.perf_counter()
        llm.generate([dict(prompt_token_ids=s) for s in stream],params(512),use_tqdm=False)
        torch.cuda.synchronize();off+=b;inst.track=False
        save(folder/(mode+'.profile'),inst.finish())
if __name__=='__main__':run_profile(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
