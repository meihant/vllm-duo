from diff import *
from itertools import chain

dest=Path('cases')
dest.mkdir(exist_ok=True)
def summary(run):
    data=read(run)
    assert len(data)==96
    for x in data:
        assert len(x['rows'])==x['real'][1]
    return data

def check(label,left,right):
    a=summary(left)
    b=summary(right)
    def index(xs,k):
        return {(r['i'],r['idx']):(x['step'],r) for x in xs for r in x['rows'] if r[k] is not None}
    def find(k):
        xs=index(a,k)
        ys=index(b,k)
        firsts={}
        for key,(i,u) in xs.items():
            if key not in ys:continue
            j,v=ys[key]
            if u[k]!=v[k] and key[0] not in firsts:
                firsts[key[0]]=dict(i=key[0],id=u['id'],idx=u['idx'],steps=[i,j],values=[u[k],v[k]],same_prefix=u['prefix']==v['prefix'])
        vals=[x['idx'] for x in firsts.values()]
        return dict(changed=len(vals),pct=np.percentile(vals,[0,50,90]).tolist() if vals else None,first=list(firsts.values())[:1],all=list(firsts.values()))
    for series in [a,b]:
        for t in series:
            for r in t['rows']:
                if t['model']=='large':r.update(action=None,intended=None)
    rel={}
    for k in ['commit','action','intended']:
        rel[k]=find(k)
    same_shape=0
    first_diff=None
    for x,y in zip(a,b):
        attrs=['model','shape','real','input_sha']
        if all(x[n]==y[n] for n in attrs) and [(r['i'],r['idx'],r['prefix'],r['kv'],r['pos']) for r in x['rows']]==[(r['i'],r['idx'],r['prefix'],r['kv'],r['pos']) for r in y['rows']]:same_shape+=1
        elif not first_diff:first_diff=x['step']
    v=dict(label=label,left=left,right=right,equal_batches=same_shape,first_plan_or_prefix=first_diff,**rel)
    pair=[x[5] for x in (a,b)]
    for z in pair:
        assert z['model']=='large' and z['real']==[5016,22]
        assert all(r['pos'][0]==0 and r['kv'][1]==0 for r in z['rows'])
    v.update(mismatch_rows=sum(x['raw']!=y['raw'] for x,y in zip(*[z['rows'] for z in pair])))
    if 'written_KV_hashes' in pair[0]:
        v['kv_diff_layers_1based']=[i for i,(x,y) in enumerate(zip(*[z['written_KV_hashes'] for z in pair]),1) if x!=y]
    print(label,'plan',same_shape,first_diff,'different',v['mismatch_rows'],'commit',rel['commit']['pct'],'action',rel['action']['first'],'intended',rel['intended']['changed'])
    compare(left,right)
    (dest/(label+'.json')).write_text(json.dumps(v,indent=1))
    chosen=set(range(1,7))|{61,62} if label=='cold' else {6}
    for h in rel.values():
        if h['first']:chosen.update(h['first'][0]['steps'])
    for seq,run in zip((a,b),(left,right)):
        f=dest/(run.replace(':','-')+'.jsonl.gz')
        entries={}
        if f.exists():
            with gzip.open(f,'rt') as g:
                for row in g:
                    z=json.loads(row)
                    entries[z['step']]=z
        entries.update({t['step']:t for t in seq if t['step'] in chosen})
        with gzip.GzipFile(f,'wb',mtime=0) as g:
            for _,entry in sorted(entries.items()):g.write((json.dumps(entry,separators=(',',':'))+'\n').encode())

if __name__=='__main__':
    offline()
    check('cold','F.short.same1:0','F.short.2:0')
    check('warm','F.short.same1:0','F.short.same1:1')
    check('fp8_fixed','F.short.fixed.same3:0','F.short.fixed.4:0')
    check('fp8_fixed_warm','F.short.fixed.same3:0','F.short.fixed.same3:1')
    check('mixed_fixed','F.short.fixed.mix1:0','F.short.fixed.mix2:0')

