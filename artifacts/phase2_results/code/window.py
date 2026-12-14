"""Same boundaries for unprofiled and profiled full-length replays."""
import json, time
from pathlib import Path

def install(s,root,meter,prof=None):
    bounds=[('early',0,50000),('middle',200000,250000),('tail',721875,771875)]
    records=[]
    orig=s.update_from_output
    total=0
    active=None
    def start():
        nonlocal active
        if len(records)==3:return
        name,first,last=bounds[len(records)]
        if total>=first:
            active=dict(name=name,target=[first,last],start=total,step_start=meter.step+1)
            if prof:prof.begin(active)
            active['start_ns']=time.perf_counter_ns()
    def update(o,out,*args,**kwargs):
        nonlocal active,total
        ret=orig(o,out,*args,**kwargs)
        total+=sum(map(len,out.sampled_token_ids))
        if active and total>=active['target'][1]:
            active.update(end_ns=time.perf_counter_ns(),end=total,step_end=meter.step)
            if prof:prof.end(active)
            active['ms_per_k']=(active['end_ns']-active['start_ns'])/(1000*(total-active['start']))
            records.append(active)
            active=None
        if not active:start()
        return ret
    def finish():
        assert total==771875 and len(records)==3,(total,records)
        if prof:prof.close()
        (root/'windows.json').write_text(json.dumps(records,indent=2))
    s.update_from_output=update
    start()
    return finish
