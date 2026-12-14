"""Diagnostic-only hooks. Never read back device tensors."""
from collections import deque
import json,gzip
from analyze import dump

class Audit:
    def __init__(self,meter):
        self.m=meter
        self.s,self.w=meter.s,meter.w
        self.maps={k:m.coordinator.single_type_managers[0].req_to_blocks for k,m in meter.pools.items()}
        self.failures=[]
        self.events=[]
        self.finished=[]
        self.last32=deque(maxlen=32)
        self.around=[]
        self.first=None
        self.away=set()
        self.recoveries={}
        self.late=[]
        self.detached=[]
    def held(self,rid):
        return {k:len(mapping.get(rid,())) for k,mapping in self.maps.items()}
    def valid(self,rid):
        state=self.w.dual_request_states.get(rid)
        return [state.small_num_computed_tokens,state.large_num_computed_tokens] if state else [0,0]
    def pending(self,rid,idx):
        return [int((rid,idx) in owner.pending_large) for owner in [self.s,self.w]]
    def failure(self,req,pool,phase):
        s=self.s
        b=s.block_size
        def pages(r):return (r.num_tokens+b-1)//b
        promises={k:sum(max(0,pages(r)-len(table.get(r.request_id,()))) for r in s.running)
                  for k,table in self.maps.items()}
        rid=req.request_id
        kind='decode' if phase=='RUNNING' else ('resume' if phase=='PREEMPTED' else 'admit')
        data=dict(step=self.m.step,failure=len(self.failures),pool=pool,trigger=rid,
            call='DualScheduler.schedule' if pool=='large' else 'Scheduler.schedule.'+phase,
            phase=kind,need=max(0,pages(req)-self.held(rid)[pool]),free=self.m.free(),
            committed_unallocated=promises,running=len(s.running),waiting=len(s.waiting),pending=len(s.pending_large))
        self.failures.append(data)
        if pool=='large':
            dump(self.m.root,'large_failure.jsonl',[data]+[dict(rid=r.request_id,held=self.held(r.request_id),target=pages(r)) for r in s.running])
    def before(self,r):
        fail=self.failures[-1]
        assert fail['step']==self.m.step and fail['phase']=='decode'
        if self.first is None:
            self.first=self.m.step
            self.around.extend(self.last32)
        rid=r.request_id
        self.events.append(dict(failure=fail['failure'],held=self.held(rid),valid=self.valid(rid),
            pending=self.pending(rid,r.num_output_tokens),before=self.m.free(),apc_hit=0))
        self.away.add(rid)
    def after(self,r):
        ev=self.events[-1]
        free=self.m.free()
        ev['freed']={k:v-ev['before'][k] for k,v in free.items()}
        ev['shared_inflight']={k:v-ev['freed'][k] for k,v in ev['held'].items()}
        ev['after']=free
        assert not any(ev['shared_inflight'].values())
    def install(self):
        release=self.s._free_request
        def final(r):
            rid=r.request_id
            pre=self.m.free()
            held=self.held(rid)
            rc=release(r)
            self.finished.append(dict(step=self.m.step,rid=rid,status=r.status.name,held=held,before=pre,
                after=self.m.free(),pending=self.pending(rid,r.num_output_tokens),residual=self.held(rid)))
            return rc
        self.s._free_request=final
    def step(self,out):
        step=self.m.step
        resumed=out.scheduled_cached_reqs.resumed_req_ids
        for rid in resumed:
            assert rid in self.away
            self.away.remove(rid)
            self.recoveries.setdefault(rid,[]).append(step)
        for rid,idx in getattr(out,'dual_flush',[]):
            if rid in self.away or (rid,idx) not in self.w.pending_large:
                self.late.append([step,rid,idx])
        if self.away:
            for rid in self.away:
                if rid not in (out.preempted_req_ids or ()) and self.valid(rid)!=[0,0]:
                    self.detached.append([step,rid,self.valid(rid)])
        if self.first is None or step<=self.first+32:
            snap=dict(step=step,free=self.m.free(),running=len(self.s.running),waiting=len(self.s.waiting),
                      pending=list(self.s.pending_large),held={r.request_id:self.held(r.request_id) for r in self.s.running},
                      scheduled=out.total_num_scheduled_tokens,preempted=list(out.preempted_req_ids or ()))
            if self.first is None:self.last32.append(snap)
            else:self.around.append(snap)
    def save(self,items,state):
        root=self.m.root
        dump(root,'failures.jsonl',self.failures)
        dump(root,'finished.jsonl',self.finished)
        dump(root,'first_window.jsonl',self.around)
        chosen=sorted(items,key=lambda x:x['small_repeat']+x['large_repeat'],reverse=True)[:5]
        lookup={x['rid']:x for x in chosen}
        with gzip.open(root/'top5.jsonl.gz','wt') as f:
            for step,name,n,spans,scheduled in self.m.batches:
                for rid,start in spans:
                    if rid not in lookup:continue
                    f.write(json.dumps(dict(rid=rid,id=lookup[rid]['id'],step=step,model=name,start=start,end=start+scheduled[rid]))+'\n')
        summary=dict(first=self.first,finished=len(self.finished),resumes=self.recoveries,late=self.late,
             detached=self.detached,still_preempted=list(self.away),final=state,
             top5=chosen,remaining_block_refs={k:sum(map(len,v.values())) for k,v in self.maps.items()})
        (root/'audit.json').write_text(json.dumps(summary,indent=2))
        assert not any(summary['remaining_block_refs'].values()) and not self.away and not self.late and not self.detached
