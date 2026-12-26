"""Offline checks using actual preflight records, outside the measured runs."""
from common import *
import run,report,tempfile
from diagnose import loadrows
def main():
    a,d,p,g,r=[Path('probe'+k) for k in ['A','D','P','G','Replay']]
    for path in (a,d,p,g,r):run.validate(path,load(path/'config.json'))
    assert run.same(*[dict(result=load(path/'result.json')) for path in (a,d)])
    assert load(g/'result.json')['384']['preemptions']>0
    assert loadrows(r/'64.jsonl.gz')[0]['tokens']==loadrows(d/'64.jsonl.gz')[0]['tokens']
    assert load(r/'64.diag.json')['first_divergence'] is None
    with tempfile.TemporaryDirectory(dir=R) as td:
        dst=Path(td)/'runs/check/Original/1/attempt-001'
        shutil.copytree(a,dst)
        write(dst/'exitcode','0')
        dump(dst/'DONE',dict(key='check',files={p.name:hashfile(p) for p in dst.iterdir()}))
        assert done_ok(dst,'check') and not done_ok(dst,'other')
        row=record(dst)
        assert row['stage']=='check' and row['rep']=='1' and row['group']=='Original'
        write(dst/'exitcode','1')
        assert not done_ok(dst,'check')
        os.chdir(td)
        try:
            rows=[]
            for k in ['A','B','C','D','P']:
                rows.append(dict(stage='main',group=k,rep='1',result=load(R/p/'result.json'),path=str(R/p),config=dict(load(R/p/'config.json'),code='base',split='formal')))
            report.build(rows,[],'自检')
            assert 'interaction' in Path('paired.csv').read_text()
            assert 'P → A' in Path('report.md').read_text()
            rows[1]['result']['natural']['seconds']*=.5
            rows[1]['result']['natural']['accuracy']=0
            assert run.select({'A':rows[:1],'B':rows[1:2]},'A')[0]=='A'
        finally:os.chdir(R)
    print('PASS preflight, replay, pressure, completion, hash mismatch, pairing, quality filter')
if __name__=='__main__':main()
