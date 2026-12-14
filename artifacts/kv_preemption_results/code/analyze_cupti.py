from collections import Counter,defaultdict
import json,numpy as np,sys
from pathlib import Path

dt = np.dtype([(n,'<u8') for n in ('start','end','node')] +
              [(n,'<u4') for n in ('name','stream','graph','x','y','z','device','ctx')])
for mode in sys.argv[1:]:
    folder=Path(mode)
    d=json.loads((folder/'marks.json').read_text())
    p=json.loads((folder/'profile.json').read_text())
    assert d['dropped']==0
    start,end=d['begin'],d['end']
    k=np.fromfile(folder/'kernels.bin',dt)
    k=k[(k['start']>=start)&(k['end']<=end)]
    k=k[np.argsort(k['start'])]
    names={int(i):s for i,s in (line.split('\t',1) for line in (folder/'names.tsv').read_text().splitlines())}
    counts=Counter(k['name'])
    candidates=[i for i,n in names.items() if 'sleep' in n.lower()]
    print(mode,len(k),'markers expected',len(d['tags']),'candidates',[(names[i],counts[i]) for i in candidates])
    assert sum(counts[i] for i in candidates)==len(d['tags'])
    tags=iter(d['tags'])
    phase="other"
    busy=Counter()
    by_name=defaultdict(Counter)
    gaps=[]
    t=start
    for z in k:
        left,right=int(z['start']),int(z['end'])
        if left>t: gaps.append(left-t)
        delta=max(0,right-max(left,t))
        t=max(t,right)
        i=int(z['name'])
        if i in candidates:
            busy['marker']+=delta
            phase=next(tags)
        else:
            busy[phase]+=delta
            by_name[phase][i]+=delta
    gaps.append(end-t)
    total=end-start
    assert total==sum(busy.values())+sum(gaps)
    report=dict(total_ms=total/1e6,kernels=len(k),dropped=d['dropped'],kernel_pct=100*sum(busy.values())/total,
         gap_pct=100*sum(gaps)/total,gap_gt100us_pct=100*sum(v for v in gaps if v>100000)/total,
         gap_gt1ms_pct=100*sum(v for v in gaps if v>1000000)/total,
         n_gap_gt1ms=sum(v>1000000 for v in gaps),max_gap_ms=max(gaps)/1e6,
         stage_pct={key:100*v/total for key,v in busy.items()},stage_ms={key:v/1e6 for key,v in busy.items()},
         tps=p['tps'],tokens=p['output'],small=p['small'],large=p['large'])
    print(report)
    report['top_kernels']={key:[(names[i][:160],v/1e6) for i,v in count.most_common(5)] for key,count in by_name.items()}
    (folder/'kernels.json').write_text(json.dumps(report,indent=2))

