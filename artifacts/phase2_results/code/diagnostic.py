import os,torch,numpy as np,json,gzip,hashlib
from pathlib import Path

def sha(x):
    return hashlib.sha256(x).hexdigest()
def digest(a):
    return sha(np.asarray(a,dtype='<i4').tobytes())
def top(logits):
    a,b=logits.topk(2)
    return list(zip(b.tolist(),a.float().tolist()))

class Probe:
    def __init__(self,m,root,rows):
        self.m=m
        self.w=m.w
        self.root=root
        self.rows=rows
        self.scales={}
        self.on=False
        self.shape={}
        self.snaps('init')
        self.w.grpo_router.head.register_forward_hook(self.score)
        for k,r in m.runners.items():self.wrap(k,r)
    def score(self,mod,args,result):
        if self.on:self.scores=result.sigmoid().flatten().tolist()
    def snaps(self,phase):
        out={}
        for k,r in self.m.runners.items():
            scale=[]
            for n,a in r.model.named_modules():
                if not hasattr(a,'_k_scale'):continue
                sc=[float(getattr(a,'_'+t+'_scale')) for t in 'qkv']
                scale.append([n,sc,str(getattr(a,'backend',None)),getattr(a,'calculate_kv_scales',None),type(a.impl).__name__])
            out[k]=dict(layers=scale,hash=sha(json.dumps([x[:2] for x in scale]).encode()),calculate=r.cache_config.calculate_kv_scales,
                kv_dtype=str(r.kv_caches[0].dtype),buffer_ptrs=[r.input_ids.gpu.data_ptr(),r.positions.gpu.data_ptr(),r.input_batch.block_table[0].slot_mapping.gpu.data_ptr(),r.input_batch.block_table[0].block_table.gpu.data_ptr()]+[v.data_ptr() for v in r.kv_caches],
                scale_ptrs=[getattr(a,'_'+t+'_scale').data_ptr() for a in r.model.modules() if hasattr(a,'_k_scale') for t in 'qkv'])
        for key in ('buffer_ptrs','scale_ptrs'):
            assert not set(out['small'][key]).intersection(out['large'][key]),key
        self.scales[phase]=out
        (self.root/'scales.json').write_text(json.dumps(self.scales))
    def wrap(self,k,r):
        det=r._determine_batch_execution_and_padding
        def describe(*args,**kw):
            ret=det(*args,**kw)
            self.shape[k]=[str(ret[0]),ret[1].num_tokens,ret[1].num_reqs]
            return ret
        r._determine_batch_execution_and_padding=describe
        exe=r.execute_model
        def forward(o,*a,**kw):
            x=exe(o,*a,**kw)
            n=o.total_num_scheduled_tokens
            if not n:return x
            if 'first_'+k not in self.scales:self.snaps('first_'+k)
            if not self.on:return x
            b=r.input_batch
            tab=b.block_table[0]
            ids=b.req_ids
            slots=tab.slot_mapping.gpu[:n].cpu().numpy()
            pos=r.positions.gpu[:n].cpu().numpy()
            inp=r.input_ids.gpu[:n].cpu().numpy()
            bt=tab.block_table.gpu[:len(ids)].cpu().numpy()
            t2=top(r.execute_model_state.logits)
            self.batch=dict(step=self.m.step,model=k,shape=self.shape[k],real=[n,len(ids)],rows=[],input_sha=digest(inp),slots_sha=digest(slots))
            if k=='large' and self.m.step==6:
                assert len(set(slots.tolist()))==n
                idx=torch.tensor(slots,device='cuda',dtype=torch.long)
                hashes=[]
                for layer in r.kv_caches:
                    value=layer[idx//16,:,idx%16,:,:].contiguous()
                    hashes.append(sha(value.view(torch.uint8).cpu().numpy().tobytes()))
                self.batch.update(written_KV_hashes=hashes)
            off=0
            for i,rid in enumerate(ids):
                req=self.m.s.requests[rid]
                plen=req.num_tokens
                cnt=o.num_scheduled_tokens[rid]
                end=off+cnt
                p=pos[off:end]
                actual=slots[off:end]
                prefix=list(req.all_token_ids)
                exp=np.array(prefix[plen-cnt:])
                assert np.array_equal(p,np.arange(plen-cnt,plen)),(rid,p,plen,cnt)
                assert np.array_equal(inp[off:end],exp)
                assert np.array_equal(actual,bt[i,p//16]*16+p%16)
                blocks=bt[i,:(plen+15)//16]
                state=self.w.dual_request_states.get(rid)
                q=self.m.order[rid]
                self.batch['rows'].append(dict(i=q,id=self.rows[q]['id'],idx=req.num_output_tokens+1,
                    prefix=digest(prefix),kv=[state.small_num_computed_tokens,state.large_num_computed_tokens] if state else [0,0],
                    pos=[plen-cnt,plen],slots=digest(actual),pages=digest(blocks),lastslot=int(actual[-1]),raw=t2[i]))
                off=end
            return x
        r.execute_model=forward
        samp=r._sample
        def before(logits,*a,**kw):
            out=samp(logits,*a,**kw)
            if self.on:
                for v,t in zip(self.batch['rows'],out.sampled_token_ids.flatten().tolist()):v['sample']=int(t)
            return out
        r._sample=before
        post=r.sample_tokens
        def after(*a,**kw):
            ret=post(*a,**kw)
            if self.on and ret is not None and ret.sampled_token_ids:
                for i,(v,tok) in enumerate(zip(self.batch['rows'],ret.sampled_token_ids,strict=True)):
                    if k=='small':
                        v.update(score=self.scores[i],margin=self.scores[i]-.2,intended=int(self.scores[i]>=.2),action=int(not tok))
                    v['commit']=tok[0] if tok else None
                self.log.write(json.dumps(self.batch,default=int,separators=(',',':'))+'\n')
            return ret
        r.sample_tokens=after
    def run(self,llm,prompts,params,drain,label):
        m=self.m
        self.snaps('post_warmup')
        eng=llm.llm_engine
        repeat=2 if 'same' in label else 1
        steps=int(os.getenv('STEPS','96'))
        if 'fixed' in label:
            m.replay([json.loads(l) for l in Path('kv_lab/runs/F.1/tokens.jsonl').read_text().splitlines()])
        for rep in range(repeat):
            m.actions.clear()
            self.snaps('before'+str(rep))
            m.begin()
            names=[str(256+i+rep*256) for i in range(len(prompts))]
            for rid,p in zip(names,prompts):
                eng.add_request(rid,p,params(8192-len(p['prompt_token_ids'])))
            self.on=True
            with gzip.open(self.root/('trace%d.jsonl.gz'%rep),'wt',compresslevel=1) as self.log:
                for t in range(steps):
                    eng.step()
                    if (t+1)%32==0:print('SHORT',rep,t+1)
            self.on=False
            m.active=False
            eng.abort_request(names)
            drain()
            assert not m.pre
        (self.root/'result.json').write_text(json.dumps(dict(label=label,steps=steps,repeat=repeat,N=len(m.pre))))
        print('SUCCESS',label)

