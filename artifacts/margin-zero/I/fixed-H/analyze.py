import gzip
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
def data(group, label):
    return json.loads((root/'raw'/group/'results'/(label+group+'.json')).read_text())

with gzip.open(root/'raw/H/results/trace.json.gz','rt') as stream:
    trace = json.load(stream)
ref = data('H','record')
assert len(trace) == 512 and all(r['end']==len(r['tokens'])==len(r['actions']) for r in trace)
assert max(r['end'] for r in trace) == 1490
print('stop reasons',set(r['finish'] for r in trace))
times = {}
for group in 'HI':
    runs=[data(group,str(i)) for i in range(1,4)]
    for run in runs:
        for k in ('input_sha256','request_token_sha256','request_route_sha256','tokens',
                  'lengths','large_commits','large_positions','peak_active','preemptions'):
            assert run[k] == ref[k], k
        for k in ('small_forwards','large_forwards','grace_turns','grace_with_arrivals'):
            assert run[k] == runs[0][k], k
    times[group]=[r['seconds'] for r in runs]
    print(group,'seconds',times[group], 'median',median(times[group]),'rates',[r['tok_s'] for r in runs],
          {k:runs[0][k] for k in ('tokens','large_commits','large_positions','small_forwards','large_forwards','grace_turns','grace_with_arrivals')})
a,b=map(median,(times['H'],times['I']))
print('seconds saved',a-b,'throughput change %',100*(a/b-1),'paired savings',[x-y for x,y in zip(times['H'],times['I'])])
