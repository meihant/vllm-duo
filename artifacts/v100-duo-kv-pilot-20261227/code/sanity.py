from pathlib import Path
import json,statistics
d=json.load(open('probe/oracle.json'))
x=[a for a in d if a['skipped']]
base=sum(i['base_ms'] for i in x)
ideal=sum(i['ideal_ms'] for i in x)
r=dict(flushes=len(d),paired=len(x),skipped=sum(i['skipped'] for i in x),max_logit_delta=max(i['diff'][0] for i in x),top1_flips=sum(i['diff'][1] for i in x),base_ms=base,ideal_ms=ideal,median_saved_ms=statistics.median(i['base_ms']-i['ideal_ms'] for i in x))
Path('probe/summary.json').write_text(json.dumps(r,indent=2))
print(r)
