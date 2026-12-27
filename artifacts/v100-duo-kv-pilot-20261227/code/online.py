"""Eager V1 small-runner physical split. W includes 16 sink tokens.
Decode with two Triton paged attention calls. Prompt uses one layer of scratch.
"""
from dataclasses import replace
import torch,json,copy,gc
from pathlib import Path
from engine import memory,load,save
def ringindex(pos,W):
    return pos if pos<16 else 16+(pos-16)%(W-16)
def keep(n,W):
    return list(range(min(n,16)))+list(range(max(16,n-W+16),n))
def install(w,group):
    _,k,W=group.split('_')
    k,W=int(k),int(W)
    assert k in (2,4,6) and W in (256,512,1024)
    r=w.model_runner
    b=w.vllm_config.scheduler_config.max_num_seqs
    pages=len(r.kv_caches[0])
    before=memory()
    order=load('heads.json')['order']
    layers=[l.self_attn.attn for l in r.model.model.layers]
    assert len(layers)==len(r.kv_caches)==28
    def gpu(x,dtype=torch.long):return torch.tensor(x,device='cuda',dtype=dtype)
    class State:
        def __init__(self):
            self.byid={};self.rings=[];self.steps=0
            self.blocks=torch.arange(b*(W//16),device='cuda',dtype=torch.int32).reshape(b,-1)
        def prepare(self,m):
            batch=r.input_batch;ids=list(batch.req_ids)
            for rid in list(self.byid):
                if rid not in r.requests:del self.byid[rid]
            for rid in ids:
                if rid not in self.byid:
                    self.byid[rid]=min(set(range(b))-set(self.byid.values()))
            slots=[self.byid[rid] for rid in ids]
            self.steps+=1
            if m.max_query_len==1:
                s=gpu(slots)
                p=m.seq_lens.long()-1
                dest=s*W+torch.where(p<16,p,16+(p-16)%(W-16))
                self.meta=replace(m,block_table=self.blocks.index_select(0,s),slot_mapping=dest,
                     max_seq_len=min(W,m.max_seq_len),seq_lens=m.seq_lens.clamp_max(W))
                self.parts=None
            else:
                self.parts=[];start=0
                lens=m.query_start_loc.tolist()
                for row,(i,j) in enumerate(zip(lens,lens[1:])):
                    c=int(batch.num_computed_tokens_cpu[row]);n=c+j-i
                    pos=keep(n,W) if not c else list(range(c,n))
                    src=gpu([i+p-c for p in pos])
                    dst=gpu([slots[row]*W+ringindex(p,W) for p in pos])
                    if not c:
                        count=(n+15)//16
                        sm=replace(m,num_actual_tokens=n,max_query_len=n,max_seq_len=n,
                           block_table=torch.arange(count,dtype=torch.int32,device='cuda')[None],
                           slot_mapping=torch.arange(n,device='cuda'),seq_lens=gpu([n],torch.int32),
                           query_start_loc=gpu([0,n],torch.int32))
                        self.parts.append((i,j,c,src,dst,sm))
                    else:
                        # Catch-up must commit each query only after its predecessor read.
                        for u in range(j-i):
                            p=c+u
                            sm=replace(m,num_actual_tokens=1,max_query_len=1,max_seq_len=min(p+1,W),
                               block_table=self.blocks[slots[row]:slots[row]+1],slot_mapping=dst[u:u+1],
                               seq_lens=gpu([min(p+1,W)],torch.int32),query_start_loc=gpu([0,1],torch.int32))
                            self.parts.append((i+u,i+u+1,p,None,None,sm))
    st=State()
    def bind(j,layer):
        full=torch.empty((pages,2,16,k,128),device='cuda',dtype=torch.float16)
        ring=torch.empty((b*W//16,2,16,8-k,128),device='cuda',dtype=torch.float16)
        assert layer.kv_cache[0].data_ptr()==r.kv_caches[j].data_ptr()
        r.kv_caches[j]=full;layer.kv_cache=[full];st.rings.append(ring)
        orig=copy.copy(layer.impl)
        def sub(n):
            x=copy.copy(orig);x.num_heads=n*2;x.num_kv_heads=n
            return x.forward
        f,g=sub(k),sub(8-k)
        ix=gpu(order[j]);iq=gpu([h*2+d for h in order[j] for d in range(2)])
        def split(layer,query,key,value,kv_cache,attn_metadata,output=None,**kwargs):
            m=attn_metadata
            if m is None:return output.zero_()
            if j==0:st.prepare(m)
            n=m.num_actual_tokens
            q=query[:n].index_select(1,iq)
            K=key[:n].index_select(1,ix);V=value[:n].index_select(1,ix)
            z=torch.empty_like(q)
            f(layer,q[:,:k*2],K[:,:k].contiguous(),V[:,:k].contiguous(),full,m,output=z[:,:k*2])
            qw=q[:,k*2:];kw=K[:,k:].contiguous();vw=V[:,k:].contiguous();zw=z[:,k*2:]
            if st.parts is None:
                g(layer,qw,kw,vw,ring,st.meta,output=zw)
            else:
                for start,end,c,src,dst,sm in st.parts:
                    if c:
                        g(layer,qw[start:end],kw[start:end],vw[start:end],ring,sm,output=zw[start:end])
                    else:
                        scratch=torch.empty(((end-start+15)//16,2,16,8-k,128),device='cuda',dtype=kw.dtype)
                        g(layer,qw[start:end],kw[start:end],vw[start:end],scratch,sm,output=zw[start:end])
                        ring[dst//16,0,dst%16]=kw[src]
                        ring[dst//16,1,dst%16]=vw[src]
            output[:n].view(n,16,128).index_copy_(1,iq,z)
            return output
        layer.impl.forward=split
    for j,l in enumerate(layers):bind(j,l)
    gc.collect();torch.cuda.empty_cache()
    after=memory()
    total=sum(x.nbytes for x in r.kv_caches+st.rings)
    assert total==28*2*2*128*(pages*16*k+W*b*(8-k))
    released=before['allocated']-after['allocated']
    assert released>=pages*1835008-total-16*1024**2,(before,after,total)
    print('SPLIT',group,total,released,flush=True)
    save(f'storage_{group}_{b}.json',dict(before=before,after=after,old=pages*1835008,new=total,large=sum(x.nbytes for x in w.large_model_runner.kv_caches),pages=pages,b=b,W=W,k=k))
    return st
