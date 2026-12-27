import sys
if sys.argv[1]=='hf':
    import quality as q
    import torch
    from pathlib import Path
    root=Path('probe');root.mkdir(exist_ok=True)
    s=q.model('0.6B');b=q.model('8B')
    r=q.records('cal')[3]
    r={**r,**{k:r[k][:640] for k in ['ids','acts','scores']}}
    q.train(s,b,[r],root)
    w=torch.load(root/'ridge.pt',map_location='cuda',weights_only=True)
    a=q.testA(s,b,r,w)
    assert a['tests']['oracle_100_1']['mapped']
    q.dump(root/'a.json',a)
    print('HF GPU probe OK',flush=True)
else:
    import replay as rp
    from engine import *
    from online import install,keep,ringindex
    llm,w=init(4,4096)
    tok=llm.get_tokenizer()
    rows=load('out/D/cal/000.json')['rows']
    llm.generate(['Say hello.'],rp.params(5),use_tqdm=False)
    off=1
    replay=rp.Replay(w)
    def go(rows):
        global off
        replay.prepare(rows,off);off+=len(rows)
        ans=llm.generate([{'prompt_token_ids':x['prompt']} for x in rows],[rp.params(len(x['ids'])) for x in rows],use_tqdm=False)
        assert [list(x.outputs[0].token_ids) for x in ans]==[x['ids'] for x in rows]
        print('replay',replay.flips,replay.diffs,flush=True)
    if sys.argv[1]=='oracle':
        oracle=rp.Oracle(w)
        go([{**x,'ids':x['ids'][:64]} for x in rows])
        data=oracle.finish()
        print('oracle',len(data),sum(x['skipped'] for x in data))
        assert sum(x['skipped'] for x in data)>0
        save('probe/oracle.json',data)
    else:
        group=sys.argv[2]
        st=install(w,group)
        W=int(group.split('_')[2])
        # Check every visible ring slot on layer 0 using independent token-indexed history.
        a=w.model_runner.model.model.layers[0].self_attn.attn
        base=a.impl.forward
        hist={};checks=[];errors=[]
        ix=torch.tensor(load('heads.json')['order'][0][int(group.split('_')[1]):],device='cuda')
        def check(layer,query,key,value,kv_cache,m,**kw):
            z=base(layer,query,key,value,kv_cache,m,**kw)
            ids=w.model_runner.input_batch.req_ids
            offsets=m.query_start_loc.tolist()
            for i,rid in enumerate(ids):
                H=hist.setdefault(rid,[])
                l,u=offsets[i:i+2]
                for j in range(l,u):H.append(torch.stack([key[j],value[j]]))
                n=len(H);slot=st.byid[rid];loc=keep(n,W)
                dst=torch.tensor([slot*W+ringindex(p,W) for p in loc],device='cuda')
                actual=st.rings[0][dst//16,:,dst%16]
                want=torch.stack([H[p] for p in loc]).index_select(2,ix)
                assert torch.equal(actual,want)
                if u-l==1:
                    ref=torch.stack(H).transpose(0,1)
                    q=query[l].float().view(8,2,128)
                    attn=torch.einsum('hqd,thd->hqt',q,ref[0].float())/128**.5
                    if len(loc)<n:attn[ix,:,16:n-W+16]=-torch.inf
                    y=torch.einsum('hqt,thd->hqd',attn.softmax(-1),ref[1].float())
                    err=float((y-z[l].float().reshape_as(y)).abs().max())
                    errors.append(err)
                    assert torch.allclose(y,z[l].float().reshape_as(y),atol=.06,rtol=.04),err
                checks.append(n)
            return z
        a.impl.forward=check
        for lengths in [[W-3,W+1,2*W+17,3*W+27],[W+23]]:
            jobs=[dict(prompt=(x['prompt']*100)[:n],acts=[0,1,1,0,0,1,0,0],ids=x['ids'][:8]) for n,x in zip(lengths,rows)]
            go(jobs)
        assert not w.pending_large
        save('probe/'+group+'.json',dict(positions=checks,maxerr=max(errors),steps=st.steps))
        print('ring GPU probe OK',max(errors),flush=True)
