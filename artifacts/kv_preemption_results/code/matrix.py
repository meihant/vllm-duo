"""Resumable, serial execution. Run from the Canary checkout."""
from pathlib import Path
import json,subprocess,sys,time,os,statistics,shutil
ROOT=Path('kv_lab')
RUNS=ROOT/'runs'
def path(label):return RUNS/label/'result.json'
def val(label):return json.loads(path(label).read_text())
def decide(event,**values):
    data=dict(event=event,**values)
    print(data,flush=True)
    with (ROOT/'decisions.jsonl').open('a') as f:f.write(json.dumps(data)+'\n')
def run(label,optional=False):
    if path(label).exists():return val(label)
    if optional and (RUNS/label/'failed.txt').exists():return None
    print('START',label,time.ctime(),flush=True)
    code=subprocess.run(['bash','kv_lab/code/env.sh',label]).returncode
    if code or not path(label).exists():
        if not optional:raise RuntimeError(label)
        error=(RUNS/label/'engine.log').read_text()[-3000:]
        (RUNS/label/'failed.txt').write_text(error)
        decide('isolated',group=label,code=code)
        return None
    out=val(label)
    print('RESULT',label,{k:out[k] for k in ('N','V','short','R','tps','accuracy','J1k')},flush=True)
    return out
def tps(name):return val(name+'.1')['tps']
def qr(name):return [json.loads(t) for t in (RUNS/name/'questions.jsonl').read_text().splitlines()]

def main():
    run('P.1')
    a=run('A.1')
    assert a['N']>0, 'check original parameters'
    diag=run('A.diag')
    assert diag['N']==a['N'] and diag['T']==a['T']
    assert [q['route_sha'] for q in qr('A.1')]==[q['route_sha'] for q in qr('A.diag')]
    with (ROOT/'lengths.jsonl').open('w') as f:
        for q in qr('A.1'):
            f.write(json.dumps({k:q[k] for k in ('prompt_len','output_len','last_large')})+'\n')
    with (ROOT/'cpu.txt').open('w') as f:
        subprocess.run([sys.executable,'kv_lab/code/kv_pressure.py',str(ROOT/'lengths.jsonl'),'--dual-blocks',str(min(a['initial'].values())),
            '--pure-blocks',str(val('P.1')['initial']['large']),'--block-size','16','--budget','32768','--caps','256,192,144,128,96','--guards','0,64,128,256,512'],stdout=f,check=True)
    run('stress.diag')
    run('P-replay.1')
    run('B-replay.1')
    sched=['C','D0','D','E']
    for label in sched:run(label+'.1')
    guard='R128' if tps('D')>=tps('E') else 'R256'
    run(guard+'.1')
    sched.append(guard)
    # Explicitly preserve >6 GiB for graph/workspace variance after expansion.
    free=97887-max(val('P.1')['peak_mib'],a['peak_mib'])
    decide('G-capacity',free_mib=free,extra_mib=8192,reserve_mib=free-8192)
    assert free>14*1024
    g=run('G.1',True)
    f=run('F.1',True)
    p8=run('P8.1',True)
    extra=[]
    if all(val(k+'.1')['again']>=max(10,.1*a['again']) for k in ['D','E']):extra.append('H512')
    if all(tps(k)<tps('A') and val(k+'.1')['active']['mean']<.9*a['active']['mean'] for k in ['D','E']):extra.append('H64')
    if tps('C')>1.05*tps('A'):extra.extend(['C160','C192'])
    decide('expand',extra=extra,restore=guard)
    for k in extra:run(k+'.1')
    sched+=extra
    best=max(sched,key=tps)
    compare=['P','A',best]
    if g and tps('G')>max(tps(best),tps('A')):
        run('P+.1')
        compare+=['G','P+']
    if f and p8 and tps('F')>max(tps(best),tps('A')):compare+=['F','P8']
    decide('selection',best=best,repeat=compare,screen={k:tps(k) for k in sched})
    (ROOT/'selection.json').write_text(json.dumps(dict(scheduling=sched,best=best,repeat=compare),indent=2))
    run(best+'.diag')
    if 'G' in compare:run('G.diag')
    if 'F' in compare:run('F.diag')
    for k in ['A',best]:run(k+'.replay')
    for i in (2,3):
        for k in (compare[1:]+compare[:1] if i==2 else compare[2:]+compare[:2]):
            run(k+'.'+str(i))
    reduced=[k for k in sched if val(k+'.1')['R'].get('large',0)<.5*a['R']['large'] and tps(k)<tps('P')]
    if reduced:
        chosen=max(reduced,key=tps)
        decide('long_profile',candidate=chosen)
        for k in ['P',chosen]:run(k+'.profile_sync')
    for k in ['G','F']:
        if k in compare:run(k+'.replay')
    print('MATRIX_DONE',flush=True)

if __name__=='__main__':main()
