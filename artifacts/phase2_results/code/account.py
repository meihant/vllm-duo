"""Offline timeline accounting. Run from phase2 on the GPU machine, after replay."""
import sys, os, json, gzip, csv, math, re
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from statistics import median

def read(p):
    return json.loads(p.read_text())
def records(path):
    with gzip.open(path,'rt') as f:
        for l in f:yield json.loads(l)
def stats(x):
    if not len(x):return {}
    return dict(mean=float(np.mean(x)),p50=float(np.median(x)),p95=float(np.percentile(x,95)),peak=float(max(x)),min=float(min(x)))
def savecsv(p,rows):
    if not rows:return
    with gzip.open(p,'wt') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
def union(parts):
    ret=[]
    for a,b in sorted(parts,key=lambda p:p[0]):
        if b<=a:continue
        if ret and a<=ret[-1][1]:
            if b>ret[-1][1]:ret[-1][1]=b
        else:ret.append([a,b])
    return ret
def length(parts):return sum(b-a for a,b in parts)
def cover(parts,starts,ends):
    # Query a sorted, nonoverlapping gap list at every segment boundary.
    if not parts or not len(starts):return 0
    prefix=np.r_[0,np.cumsum(ends-starts)]
    x=np.array(parts,dtype=np.int64)
    def tot(t):
        i=np.searchsorted(ends,t,side='right')
        return prefix[i]+np.maximum(t-starts[np.minimum(i,len(ends)-1)],0)*(i<len(ends))
    return int((tot(x[:,1])-tot(x[:,0])).sum())
def host_segments(host,begin,end):
    # Sweep nested API spans; shortest enclosing region takes priority.
    import heapq
    heap=[]
    t=begin
    spans=[]
    for a,b,name in sorted(host)+[(end,end,'end')]:
        if b<begin or a>end:continue
        a=min(end,max(begin,a))
        while t<a:
            while heap and heap[0][0]<=t:heapq.heappop(heap)
            stop=min(a,heap[0][0]) if heap else a
            spans.append((t,stop,heap[0][1] if heap else 'unmarked'))
            t=stop
        if a<b:heapq.heappush(heap,(b,name))
    return spans
def accounting(d):
    windows=read(d/'windows.json')
    with gzip.open(d/'annotations.json.gz','rt') as f:marks=json.load(f)
    assert marks['dropped']==0
    shapes={x[0]:x[1:] for x in marks['shapes']}
    host=marks['host']
    with gzip.open(d/'steps.csv.gz','rt') as f:resident={int(x['step']):int(x['resident']) for x in csv.DictReader(f)}
    meta={}
    ag=defaultdict(list)
    for step,k,n,rows in records(d/'plan.jsonl.gz'):
        if step not in shapes:continue
        name,nr,num,padded,graph=shapes[step]
        assert k==name and nr==len(rows) and num==n
        prev=[r[1] for r in rows]
        sizes=[r[2] for r in rows]
        typ=Counter('first' if r[1]==0 else 'single' if r[2]==1 else 'multi' for r in rows)
        cat=next(iter(typ)) if len(typ)==1 else 'mixed'
        meta[step]=dict(model=k,step=step,resident=resident[step],rows=nr,positions=n,padded=padded,graph=graph,kind=cat,
            first=typ['first'],single=typ['single'],multi=typ['multi'],old_sum=sum(prev),old_max=max(prev),
            old_median=median(prev),query_max=max(sizes),query_median=median(sizes),old=prev,queries=sizes)
    names={int(i):s for i,s in (l.split('\t',1) for l in (d/'names.tsv').read_text().splitlines())}
    marker={i for i,s in names.items() if 'sleep' in s.lower()}
    # Classify the MLP gate/up and down matmuls using the activation as the
    # anchor. All kernels in a forward are assigned exactly once.
    acts={i for i,s in names.items() if 'silu' in s.lower()}
    att={i for i,s in names.items() if re.search('attention|reduce_segments',s.lower())}
    cache={i for i,s in names.items() if 'reshape_and_cache' in s}
    gemm={i for i,s in names.items() if re.search('cutlass|gemm|gemv|matmul|xmma|nvjet|sm[0-9]+_|cublasLt.*[Gg]emm',s)}
    split={i for i,s in names.items() if 'splitk' in s.lower() and 'reduce' in s.lower()}
    dt=np.dtype([(n,'<u8') for n in ('start','end','node')]+[(n,'<u4') for n in ('name','stream','graph','x','y','z','device','ctx')])
    kern=np.memmap(d/'kernels.bin',dtype=dt,mode='r')
    copies=np.fromfile(d/'transfers.bin',dtype='<u8').reshape(-1,5)
    launches=np.fromfile(d/'launch.bin',dtype='<u8').reshape(-1,4)
    all_edges=[]
    all_rows=[]
    cpu_export=[]
    result=[]
    for w in windows:
        begin,end=w['begin'],w['stop']
        n=w['end']-w['start']
        total=end-begin
        norm=1/(n*1000)
        def ms(c):return {k:round(float(v)*norm,8) for k,v in c.items()}
        arr=kern[(kern['start']>=begin)&(kern['end']<=end)]
        arr=arr[np.argsort(arr['start'],kind='stable')]
        a=arr['start'].astype('int64')
        b=arr['end'].astype('int64')
        labels=arr['name'].tolist()
        streams=arr['stream'].tolist()
        assert len(labels)>0
        prior=np.r_[begin,np.maximum.accumulate(b)[:-1]]
        busy=np.maximum(0,b-np.maximum(prior,a))
        Gs=np.r_[prior,a[-1]*0+max(b)]
        Ge=np.r_[a,end]
        gap=Ge-Gs
        gi=np.flatnonzero(gap>0)
        gs,ge=Gs[gi],Ge[gi]
        K=int(busy.sum())
        G=int((ge-gs).sum())
        assert K+G==total
        streambusy=0
        for st in np.unique(arr['stream']):
            idx=arr['stream']==st
            aa,bb=a[idx],b[idx]
            streambusy+=int(np.maximum(0,bb-np.maximum(aa,np.r_[begin,np.maximum.accumulate(bb)[:-1]])).sum())
        tags=marks['tags'][w['tag_start']:w['tag_end']]
        mi=[i for i,v in enumerate(labels) if v in marker]
        assert len(tags)==len(mi),(w['name'],len(tags),len(mi))
        spans=defaultdict(Counter)
        stages=Counter()
        examples={}
        missing=Counter()
        per_step=np.zeros(len(labels),np.int32)
        def label_range(start,stop,step,tag):
            if stop<=start:return
            per_step[start:stop]=step
            vals=busy[start:stop]
            if tag not in ('large','small'):
                dur=int(vals.sum())
                stages[tag]+=dur
                spans[step][tag]+=dur
                return
            count=36 if tag=='large' else 28
            c=labels[start:stop]
            idx=[j for j,key in enumerate(c) if key in acts]
            if len(idx)!=count:missing['activation_count']+=1
            mlp=set(idx)
            for j in idx:
                left=j-1
                while left>=0 and c[left] in split:mlp.add(left);left-=1
                if left>=0 and c[left] in gemm:mlp.add(left)
                else:missing['up_'+names[c[left]][:65]]+=1
                right=j+1
                if right<len(c) and c[right] in gemm:
                    mlp.add(right)
                    while right+1<len(c) and c[right+1] in split:right+=1;mlp.add(right)
                else:missing['down_'+names[c[right]][:65] if right<len(c) else 'end']+=1
            if sum(key in cache for key in c)!=count:missing['cache_count']+=1
            if tag+str(len(idx)) not in examples:examples[tag+str(len(idx))]=[names[k][:130] for k in c[:23]]
            v=Counter()
            for j,(key,ns) in enumerate(zip(c,vals.tolist())):
                part='attention' if key in att else 'cache_write' if key in cache else 'mlp' if j in mlp else 'projection_norm_other'
                v[tag+'_'+part]+=ns
            stages.update(v)
            spans[step].update(v)
        last=0
        curstep=tags[0][0]
        cur='other'
        for i,(step,tag) in zip(mi,tags):
            label_range(last,i,curstep,cur)
            per_step[i]=step
            stages['marker']+=int(busy[i])
            spans[step]['marker']+=int(busy[i])
            curstep,cur=step,tag
            last=i+1
        label_range(last,len(labels),curstep,cur)
        assert sum(stages.values())==K
        close_idx=np.maximum.accumulate(np.where(b==np.maximum.accumulate(b),np.arange(len(b)),-1))
        gap_groups=defaultdict(list)
        gap_cross=defaultdict(list)
        # Ignore synthetic marker kernels as switch endpoints. The marker
        # duration stays in K; grouped gaps exclude it.
        real=np.ones(len(a),np.bool_)
        real[mi]=False
        prevreal=np.maximum.accumulate(np.where(real,np.arange(len(a)),-1))
        nextreal=np.minimum.accumulate(np.where(real,np.arange(len(a)),len(a))[::-1])[::-1]
        links=Counter()
        link_meta={}
        largest=defaultdict(list)
        import heapq
        model_by_step={s:m['model'] for s,m in meta.items()}
        for i in gi.tolist():
            ns=int(gap[i])
            if i==0 or i==len(a):
                gap_groups['window_edge'].append(ns)
                continue
            j=int(close_idx[i-1])
            x,y=int(per_step[j]),int(per_step[i])
            left,right=int(prevreal[j]),int(nextreal[i])
            if left>=0 and right<len(a):
                u,v=int(per_step[left]),int(per_step[right])
                if u!=v:
                    links[u,v]+=ns
                    link_meta[u,v]=(left,right)
            kind=model_by_step[x]+'>'+model_by_step[y]
            gap_groups[kind].append(ns)

            heap=largest[kind]
            entry=(ns,j,i)
            if len(heap)<10:heapq.heappush(heap,entry)
            else:heapq.heappushpop(heap,entry)
        for (u,v),ns in links.items():
            kind=model_by_step[u]+'>'+model_by_step[v]
            gap_cross[kind].append(ns)
            left,right=link_meta[u,v]
            all_edges.append(dict(window=w['name'],transition=kind,from_step=u,to_step=v,us=ns/1e3,
                after=names[labels[left]][:80],before=names[labels[right]][:80],resident=resident[v],rows=meta[v]['rows'],positions=meta[v]['positions']))
        def gstats(groups):
            return {k:dict(count=len(v),ms1k=sum(v)*norm,p50_us=float(np.median(v)/1000),p95_us=float(np.percentile(v,95)/1000),max_us=max(v)/1000) for k,v in groups.items()}
        assert sum(sum(x) for x in gap_groups.values())==G
        top={}
        for kind,heap in largest.items():
            top[kind]=[dict(us=ns/1000,from_step=int(per_step[j]),to_step=int(per_step[i]),prev=names[labels[j]][:110],next=names[labels[i]][:110],offset_us=int(b[j]-begin)/1000) for ns,j,i in sorted(heap,reverse=True)]
        mem=defaultdict(list)
        nbytes=Counter()
        transfer_step=Counter()
        for x,y,kind,size,st in copies[(copies[:,0]>=begin)&(copies[:,1]<=end)].tolist():
            key={1:'h2d',2:'d2h',8:'d2d',100:'set'}.get(kind,str(kind))
            before=int(np.searchsorted(a,x,side='right'))-1
            nextstep=int(per_step[min(max(0,before),len(a)-1)])
            cpu_export.append(dict(window=w['name'],step=nextstep,name='device_'+key,start_ns=x-begin,end_ns=y-begin,stream=st,bytes=size))
            transfer_step[(nextstep,key)]+=y-x
            mem[key].append((x,y))
            nbytes[key]+=size
        copy=union([x for k,v in mem.items() if k!='set' for x in v])
        device=union(copy+mem['set'])
        copy_only=cover(copy,gs,ge)
        device_only=cover(device,gs,ge)
        inner=[(x,y,kind) for x,y,step,kind in host if x>=begin and y<=end]
        driver=[(x,y,'launch') for x,y,kind,tid in launches[(launches[:,0]>=begin)&(launches[:,1]<=end)].tolist()]
        for x,y,_ in driver:
            cpu_export.append(dict(window=w['name'],name='driver_launch',start_ns=x-begin,end_ns=y-begin))
        for start,stop in zip(np.r_[0,np.flatnonzero(np.diff(per_step))+1],np.r_[np.flatnonzero(np.diff(per_step))+1,len(per_step)]):
            cpu_export.append(dict(window=w['name'],step=int(per_step[start]),name='kernel_envelope',start_ns=int(a[start]-begin),end_ns=int(b[start:stop].max()-begin),busy_ns=int(busy[start:stop].sum()),kernels=int(stop-start)))
        for x,y,step,kind in host:
            if begin<=x<=y<=end:cpu_export.append(dict(window=w['name'],step=step,name=kind,start_ns=x-begin,end_ns=y-begin))
        cpus=defaultdict(list)
        for x,y,kind in host_segments(inner+driver,begin,end):cpus[kind].append([x,y])
        uncovered={k:cover(v,gs,ge) for k,v in cpus.items()}
        assert sum(uncovered.values())==G
        waits=Counter()
        calls=Counter()
        for x,y,kind in inner:
            calls[kind]+=1
            if kind.startswith('wait_'):waits[kind]+=y-x
        vals=defaultdict(list)
        types=defaultdict(Counter)
        for step in sorted(spans):
            item=meta[step]
            k=item['model']
            vals['residency'].append(item['resident'])
            vals[k+'_old'].extend(item['old'])
            vals[k+'_query'].extend(item['queries'])
            vals[k+'_rows'].append(item['rows'])
            vals[k+'_positions'].append(item['positions'])
            m={key:val for key,val in item.items() if key not in ('old','queries')}
            m.update(window=w['name'],**{key+'_us':v/1000 for key,v in spans[step].items()})
            m['d2h_us']=transfer_step[step,'d2h']/1000
            m['h2d_us']=transfer_step[step,'h2d']/1000
            all_rows.append(m)
            types[k+'_'+item['kind']].update(spans[step])
        out=dict(window=w['name'],first=w['start'],last=w['end'],tokens=n,ms=total/1e6,T=total*norm,K=K*norm,G=G*norm,
          stages=ms(stages),kernel_count=len(labels),markers=len(mi),overlap_kernel_ms1k=(int((b-a).sum())-K)*norm,
          excess_stream_time_ms1k=(streambusy-K)*norm,streams=len(set(streams)),copy_only=copy_only*norm,
          set_only=(device_only-copy_only)*norm,idle=(G-device_only)*norm,copy_overlapping_compute=(length(copy)-copy_only)*norm,
          movement=ms({k:length(union(v)) for k,v in mem.items()}),bytes=nbytes,
          gap_types=gstats(gap_groups),cross_step=gstats(gap_cross),longest=top,
          waits=ms(waits),calls=calls,launches=len(driver),gap_host=ms(uncovered),batches={k:stats(v) for k,v in vals.items()},
          kinds={k:ms(v) for k,v in types.items()},classification_checks=missing,examples=examples)
        result.append(out)
        print(d.name,w['name'],n,round(out['T'],2),round(out['K'],2),round(out['G'],2),dict(missing),flush=True)
    (d/'account.json').write_text(json.dumps(result,indent=2))
    savecsv(d/'batches.csv.gz',all_rows)
    savecsv(d/'edges.csv.gz',all_edges)
    savecsv(d/'timeline.csv.gz',sorted(cpu_export,key=lambda x:(x['window'],x['start_ns'])))
if __name__=='__main__':
    for label in sys.argv[1:]:accounting(Path('runs')/label)
