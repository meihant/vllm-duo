import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
groups = {}
diagnostics = {}
original = json.loads((root.parent / 'H/raw/H/results/1H.json').read_text())
for group in 'HI':
    def read(label):
        return json.loads((root / 'raw' / group / 'results' / (label + group + '.json')).read_text())
    group_runs = [read(str(i)) for i in range(1,4)]
    groups[group] = group_runs
    diag = diagnostics[group] = read('diag')
    fields = ('input_sha256','tokens','token_digest','large_commits','large_positions','large_forwards',
              'small_forwards','preemptions','peak_active','grace_turns','grace_with_arrivals','grace_added_requests')
    for run in group_runs + [diag]:
        assert all(run[k] == diag[k] for k in fields)
        assert run['input_sha256'] == original['input_sha256'] and run['peak_active'] == 512
        assert run['request_token_sha256'] == diag['request_token_sha256']
        assert 0 <= run['grace_with_arrivals'] <= run['grace_turns']
    if group == 'H':
        assert all(original[k] == diag[k] for k in ('request_token_sha256','large_commits','large_positions','large_forwards'))
    for k in ('seconds','tok_s'):
        vals = [r[k] for r in group_runs]
        print(group,k,vals,'median',median(vals))
    print(group, {k:diag[k] for k in fields[1:]}, '8B forward ms',diag['large_forward_ms'])
for key in ('request_token_sha256','request_route_sha256'):
    a,b = [diagnostics[g][key] for g in 'HI']
    assert len(a) == len(b) == 512
    print(key,'changed requests',sum(x!=y for x,y in zip(a,b)))
h,i = [median(r['seconds'] for r in groups[g]) for g in 'HI']
print('paired time saved', [a['seconds']-b['seconds'] for a,b in zip(groups['H'],groups['I'])])
rates = {g:median(r['tok_s'] for r in groups[g]) for g in 'HI'}
print('H-I seconds', h-i,'rate gain %',100*(rates['I']/rates['H']-1))
g_rates = [json.loads((root.parent/'H/raw/G/results'/f'{r}G.json').read_text())['tok_s'] for r in range(1,4)]
print('previous G median',median(g_rates),'rate gain vs G %',100*(rates['I']/median(g_rates)-1))
