import json,csv,collections,math,statistics,re
from pathlib import Path
import numpy as np
modes=['native_margin','large']
samples=np.genfromtxt('bench.csv',delimiter=',',skip_header=1)
report={}
series=[]
for name in modes:
    root=Path(name)
    for stage in ['fixed','natural']:
        file=root/(stage+'.json')
        if not file.exists(): continue
        d=json.loads(file.read_text())
        a,b=d['start'],d['stop']
        s=samples[(samples[:,0]>=a)&(samples[:,0]<b)]
        assert np.all(np.diff(s[:,0])>0) and len(s)>10
        active=s[:,1]
        t=d['seconds']
        d.update(n=len(s),dt_max=float(np.diff(s[:,0]).max()),coverage=len(s)*.2/t,
                 gpu=float(active.mean()),gpu_p10=float(np.percentile(active,10)),gpu_p90=float(np.percentile(active,90)),
                 gpu_min=float(active.min()),gpu_zero=int(sum(active==0)),gpu_lt50=float(100*np.mean(active<50)),
                 mem_busy=float(s[:,2].mean()),avg_W=d['joules']/t,avg_W_samples=float(s[:,3].mean()),peak_W=float(s[:,3].max()),
                 peak_GiB=float(s[:,4].max()/1024),clock_MHz=float(s[:,5].mean()),temp_max_C=float(s[:,6].max()),
                 J_per_1k=d['joules']*1000/d['output'],tok_per_J=d['output']/d['joules'])
        steps=json.loads((root/(stage+'.steps.json')).read_text())
        base=d['input']+d['output']-sum(d['finish'].values())
        d['unique_positions']=base
        d['extra_large_pos']=d['large']['positions']-d['large_history']
        d['extra_small_pos']=max(0,d['small']['positions']-base)
        d['last60_gpu']=float(s[s[:,0]>=b-60,1].mean())
        d['first60_gpu']=float(s[s[:,0]<a+60,1].mean())
        d['large_positions_per_output']=d['large']['positions']/d['large_output']
        for model in ['small','large']:
            part=[r for r in steps if r[1]==model]
            if part:
                d[model]['rows_per_step']=d[model]['rows']/len(part)
                d[model]['positions_per_step']=d[model]['positions']/len(part)
        assert d['large']['positions'] >= d['large_history']
        log=Path(name+'.bench.log').read_text()
        if stage=='natural':
            same=re.findall(r'MATCHED_PREVIOUS (\d+)',log)
            if same: d['identical_answers']=int(same[-1])
        key=name+'_'+stage
        report[key]=d
        print(key,'gpu,mem_busy,W,J/1k,tok/s',*(round(d[k],2) for k in ['gpu','mem_busy','avg_W','J_per_1k','tps']), 'preempt',d['small']['preempt'],d['large']['preempt'])
        for i in range(math.ceil(t)):
            group=s[(s[:,0]>=a+i)&(s[:,0]<a+i+1)]
            if not len(group): continue
            series.append([name,stage,i,len(group)]+[round(x,2) for x in group[:,1:7].mean(axis=0)])
with open('timeseries.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['engine','stage','second','samples','gpu_pct','memory_busy_pct','watts','vram_MiB','sm_MHz','temperature_C'])
    w.writerows(series)
Path('stats.json').write_text(json.dumps(report,indent=2))
print('latest samples',samples[-1,0],'mean gpu last 30s',round(samples[-150:,1].mean(),1))

