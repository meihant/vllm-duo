import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent / "raw"


def read(name):
    return json.loads((root / name).read_text())


g = [read(f'G/results/{i}G.json') for i in range(1, 4)]
h = [read(f'H/results/{i}H.json') for i in range(1, 4)]
diag = read('diag/results/diag.json')
ref = g[0]
for run in g + h + [diag]:
    for key in ('input_sha256', 'request_token_sha256', 'token_digest', 'lengths', 'tokens',
                'large_commits', 'large_forwards', 'large_positions', 'small_bytes',
                'large_bytes', 'peak_active', 'preemptions', 'recompute_positions', 'details'):
        assert run[key] == ref[key], key
    assert len(run['request_token_sha256']) == run['peak_active'] == 512
    assert run['diagnostic'] is None
for name, samples in [('G', g), ('H', h)]:
    seconds = [r['seconds'] for r in samples]
    rates = [r['tok_s'] for r in samples]
    print(name, 'seconds', seconds, 'median', median(seconds), 'tok/s', rates, 'median', median(rates))
print('matched counts', {k: ref[k] for k in ['tokens','large_commits','large_forwards','large_positions','preemptions','small_bytes','large_bytes','token_digest']})
print('paired seconds saved', [a['seconds']-b['seconds'] for a,b in zip(g,h)])
tg, th = (median(r['seconds'] for r in group) for group in (g,h))
print('seconds saved', tg-th, 'throughput change %', 100*(tg/th-1))
rows = read('diag/results/flushes.json')
assert len(rows) == ref['large_forwards']
groups = {k: [] for k in ('first','one','catchup','mixed')}
for row in rows:
    active = [k for k,(n,_) in row['counts'].items() if n]
    assert active and 0 < row['prep_ms'] <= row['wall_ms'] and row['forward_ms'] > 0
    groups[active[0] if len(active) == 1 else 'mixed'].append(row)
groups['all'] = rows
print('diagnostic seconds', diag['seconds'])
print('group batches request_rows first_pos one_pos catchup_pos prep_ms forward_ms wall_ms')
for name, entries in groups.items():
    positions = [sum(r['counts'][k][1] for r in entries) for k in ('first','one','catchup')]
    requests = sum(n for r in entries for n,_ in r['counts'].values())
    totals = [sum(r[k] for r in entries) for k in ('prep_ms', 'forward_ms', 'wall_ms')]
    print(name, len(entries), requests, *positions, *(round(t,3) for t in totals))
    if name == 'all':
        assert requests == ref['large_commits'] and sum(positions) == ref['large_positions']
