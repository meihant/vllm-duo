"""Offline logical interval union. A continuous prefix is checked, never assumed."""
from collections import Counter,defaultdict
import csv,json,gzip
from hooks import dist

def dump(root,name,rows):
    with (root/name).open('w') as f:
        for row in rows:f.write(json.dumps(row,separators=(',',':'))+'\n')

def summarize(m,items,state):
    pool='small' if m.dual else 'large'
    epoch=Counter()
    bystep=defaultdict(list)
    last={}
    events=[]
    qid={x['rid']:x['id'] for x in items}
    for j,(step,rid,n) in enumerate(m.pre):
        before=last.get(rid)
        epoch[rid]+=1
        event=dict(step=step,rid=rid,id=qid[rid],output=n,ordinal=epoch[rid],since_resume=n-(before or 0),
                 short=before is not None and n-before<m.s.block_size,small=0,large=0,pool=pool,phase='decode')
        if m.trace:event.update(m.trace.events[j])
        events.append(event)
        bystep[step].append(event)
        last[rid]=n
    high=defaultdict(int)
    actual=Counter()
    extra=Counter()
    unknown=Counter()
    current={}
    totals=Counter()
    sizes=defaultdict(list)
    loads=defaultdict(list)
    slots=Counter()
    unique=Counter()
    def intervals():
        for step,name,n,spans,scheduled in m.batches:
            for ev in bystep.pop(step,()):current[ev['rid']]=ev
            assert n==sum(scheduled.values()) and len(spans)==len(scheduled)
            actual[name]+=n
            sizes[name].append(len(spans))
            loads[name].append(n)
            for rid,start in spans:
                size=scheduled[rid]
                end=start+size
                key=(name,rid)
                if start>high[key]:raise AssertionError(('gap',key,start,high[key]))
                overlap=min(high[key],end)-start
                high[key]=max(high[key],end)
                ev=current.get(rid)
                if ev and name==pool and 'restored' not in ev:
                    ev.update(restored=step,apc_hit=0)
                if overlap:
                    if ev:
                        ev[name]+=overlap
                        ev.setdefault(name+'_ranges',[]).append([start,start+overlap])
                    else:unknown[name]+=overlap
                    extra[key]+=overlap
                    totals[name]+=overlap
                if name=='large':
                    slots['first' if not start else 'single' if size==1 else 'multi']+=1
                if m.trace:
                    yield (step,name,rid,start,end,overlap)
    if m.trace:
        with gzip.open(m.root/'intervals.csv.gz','wt',compresslevel=1) as f:
            out=csv.writer(f)
            out.writerow(['step','model','rid','start','end','recomputed'])
            out.writerows(intervals())
    else:
        for _ in intervals():pass
    for (name,rid),end in high.items():unique[name]+=end
    for name in m.pools:assert actual[name]==unique[name]+totals[name]
    old=sum(r['prompt_len']+r['last_large']-1 for r in items if r['last_large'])
    assert old==unique['large'],(old,unique)
    if m.dual:assert unique['small']==sum(x['prompt_len']+x['output_len']-1 for x in items)
    assert sum(slots.values())==sum(x['large'] for x in items)
    for x in items:
        rid=x['rid']
        x.update(preemptions=epoch[rid],large_repeat=extra['large',rid],small_repeat=extra['small',rid])
    dump(m.root,'questions.jsonl',items)
    dump(m.root,'evictions.jsonl',events)
    if m.trace:m.trace.save(items,state)
    with gzip.open(m.root/'steps.csv.gz','wt',compresslevel=1) as f:
        out=csv.writer(f)
        out.writerow(['step','resident','waiting','pending','small_free','large_free','public_budget_used','runner','rows','logical_positions'])
        batch={step:(name,len(spans),n) for step,name,n,spans,_ in m.batches}
        for i,r,w,p,free,n in m.steps:
            out.writerow([i,r,w,p,free.get('small',0),free['large'],n,*batch.get(i,('',0,0))])
    import hashlib
    plan=hashlib.sha256()
    lengths=Counter()
    with gzip.open(m.root/'plan.jsonl.gz','wt',compresslevel=2) as f:
        for step,name,n,spans,scheduled in m.batches:
            ordered=[(m.order[rid],int(start),scheduled[rid]) for rid,start in spans]
            line=json.dumps([step,name,n,ordered],separators=(',',':'))+'\n'
            f.write(line)
            plan.update(line.encode())
            lengths[name]+=sum(int(start) for rid,start in spans)
    return dict(logical=lengths,replay_overhead=getattr(m,'cover',{}),plan_hash=plan.hexdigest(),N=len(events),V=len(last),again=len(events)-len(last),maximum=max(epoch.values(),default=0),
       short=sum(x['short'] for x in events),resumed=sum('restored' in e for e in events),
       T=actual,U=unique,R=totals,old_large=old,unattributed=unknown,rollback=0,APC=0,
       blocked=m.blocked,fallback=m.fallback,failed=m.fail,preempt_by_pool={pool:len(events)},
       classes=slots,forwards={k:len(v) for k,v in sizes.items()},rows={k:dist(v) for k,v in sizes.items()},
       positions={k:dist(v) for k,v in loads.items()},active=dist([x[1] for x in m.steps]),
       pending_peak=max(x[3] for x in m.steps),pool_peak={k:m.initial[k]-min(x[4][k] for x in m.steps) for k in m.pools},
       recompute={k:{name:sum(e[name] for e in events if pred(e)) for name in ['small','large']}
         for k,pred in [('first',lambda x:x['ordinal']==1),('again',lambda x:x['ordinal']>1),('short',lambda x:x['short'])]})
