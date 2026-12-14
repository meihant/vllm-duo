"""Offline paired comparisons. Run from kv_lab in the Canary checkout."""
import json,hashlib,collections,gzip,csv,struct,sys,math
from pathlib import Path

def read(path):return json.loads(path.read_text())
def rows(path):return [json.loads(x) for x in path.read_text().splitlines()]

def first(a,b):
    if a==b:return None
    return next((i for i,(x,y) in enumerate(zip(a,b),1) if x!=y),min(len(a),len(b))+1)

def compare(out,ref):
    q=rows(out/'questions.jsonl')
    a=rows(ref/'questions.jsonl')
    tokens=rows(out/'tokens.jsonl')
    gold=rows(ref/'tokens.jsonl')
    assert len(q)==len(a)==len(tokens)==len(gold)==256
    mismatches=[]
    for i,(x,y,t,g) in enumerate(zip(q,a,tokens,gold)):
        assert x['id']==y['id']
        out_ids=t['tokens']
        action=bytes.fromhex(t['actions'])
        assert len(action)==len(out_ids)==x['output_len']
        assert hashlib.sha256(struct.pack('<%di'%len(out_ids),*out_ids)).hexdigest()==x['token_sha']
        assert hashlib.sha256(action).hexdigest()==x['route_sha']
        token=first(out_ids,g['tokens'])
        route=first(action,bytes.fromhex(g['actions']))
        if token or route or x['correct']!=y['correct']:
            mismatches.append(dict(id=x['id'],index=i,token=token,route=route,delta=len(out_ids)-len(g['tokens']),
                was=y['correct'],now=x['correct']))
    return dict(reference=ref.name,token_diff=sum(bool(x['token']) for x in mismatches),
                route_diff=sum(bool(x['route']) for x in mismatches),
                earliest_token=min((x['token'] for x in mismatches if x['token']),default=None),
                earliest_route=min((x['route'] for x in mismatches if x['route']),default=None),
                changed=len(mismatches),wrong_to_right=sum(x['was']<x['now'] for x in mismatches),
                right_to_wrong=sum(x['was']>x['now'] for x in mismatches),
                token_delta=sum(x['delta'] for x in mismatches),details=mismatches)

def main():
    base=Path('runs')
    for d in sorted(base.iterdir()):
        if not (d/'result.json').exists():continue
        r=read(d/'result.json')
        q=rows(d/'questions.jsonl')
        assert r['initial']==r['final']['free']
        assert sum(x['output_len'] for x in q)==r['output']
        for k,t in r['T'].items():assert t==r['U'][k]+r['R'].get(k,0)
        assert sum(x['large'] for x in q)==sum(r['classes'].values())
        ev=rows(d/'evictions.jsonl')
        assert r['N']==len(ev)==r['resumed']
        assert not r['unattributed']
        for kind in r['initial']:
            assert sum(x[kind] for x in ev)==r['R'].get(kind,0)
        if (d/'audit.json').exists():
            audit=read(d/'audit.json')
            assert not audit['late'] and not audit['detached']
            assert not any(audit['remaining_block_refs'].values())
            fs=rows(d/'failures.jsonl')
            for e in ev:
                f=fs[e['failure']]
                assert f['step']==e['step'] and f['phase']=='decode' and f['need']>f['free'][f['pool']]
                assert e['freed']==e['held']
            assert len(rows(d/'finished.jsonl'))==r['questions']
        if r['group']=='stress':continue
        ref='P.1' if r['group'] in ('P','P+','P8') else 'A.1'
        v=compare(d,base/ref)
        if d.name in ('P.1','A.1'):
            f=Path('../speed256/graph')/('large.jsonl' if d.name=='P.1' else 'native_margin.jsonl')
            old=rows(f) if f.exists() else []
            assert not old or [x['id'] for x in old]==[x['id'] for x in q]
            v['identical_history']=None if not old else sum(x['output_token_ids']==t['tokens'] for x,t in zip(old,rows(d/'tokens.jsonl')))
        if 'replay' in d.name:assert not v['token_diff']
        if d.name.endswith(('.2','.3','.profile','.profile_sync')):
            v['within_group']=compare(d,base/(r['group']+'.1'))
        if d.name.endswith('.diag'):
            v['diagnostic_control']=compare(d,base/(r['group']+'.1'))
        (d/'comparison.json').write_text(json.dumps(v,indent=2))
        print(d.name,r['N'],r['V'],round(r['tps'],1),sum(x['correct'] for x in q),v['token_diff'],v['route_diff'],v.get('identical_history',''))
if __name__=='__main__':main()
