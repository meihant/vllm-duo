"""Skip a contiguous generated prefix in the private runner after public commit."""
from dataclasses import replace
import torch,json
from engine import load
from collections import Counter
def scatter(caches,block,offset,values):
    for layer,pair in zip(caches,values,strict=True):
        layer[block,:,offset]=pair
def rotate(k,c,s):
    a,b=k.chunk(2,-1)
    return k*c+torch.cat((-b,a),-1)*s
class Mapper:
    def __init__(self,w,group):
        self.stats=Counter();self.mapped=Counter();self.w=w
        _,pct,thr=group.split('_')
        self.f=int(pct);self.thr=int(thr)
        self.weight=torch.load('ridge.pt',map_location='cuda',weights_only=True)
        self.index=torch.tensor(load('fit.json')['layers'],device='cuda')
        x=torch.arange(8192,device='cuda')[:,None]*(1000000.**(-torch.arange(0,128,2,device='cuda').float()/128))
        self.cos=x.cos().repeat(1,2).half()[:,None]
        self.sin=x.sin().repeat(1,2).half()[:,None]
        self.orig=w._make_lazy_large_output
        w._make_lazy_large_output=self.make
    def project(self,src,dst,pos):
        w=self.w
        S,D,P=torch.tensor([src,dst,pos],device='cuda')
        b=S//16;o=S%16
        kv=torch.stack([x[b,:,o] for x in w.model_runner.kv_caches]).index_select(0,self.index)
        c=self.cos[P];s=self.sin[P]
        kv[:,:,0]=rotate(kv[:,:,0],c,-s)
        x=kv.transpose(1,2).reshape(72,len(pos),1024)
        y=(torch.bmm(x,self.weight['W']).float()+self.weight['bias'][:,None]).half()
        z=y.view(36,2,len(pos),8,128).transpose(1,2)
        z[:,:,0]=rotate(z[:,:,0],c,s)
        scatter(w.large_model_runner.kv_caches,D//16,D%16,z)
    def make(self,base,ids,steps):
        w=self.w;plan=dict(steps);src=[];dst=[];pos=[]
        for rid in ids:
            a,m=steps[rid];s=w.model_runner.requests[rid]
            n=a.history_len_before;P=len(s.prompt_token_ids)
            g=max(0,n-1-max(P,a.large_before))
            self.stats['g']+=g
            if g<self.thr:continue
            take=g*self.f//100
            if not take:continue
            c=a.large_before
            if c<P:
                self.stats['first_fallback']+=take;continue
            l=w.large_model_runner.requests[rid]
            pp=range(c,c+take)
            if w.dual_request_states[rid].small_num_computed_tokens<n or any(s.get_token_id(i)!=l.get_token_id(i) for i in pp):
                self.stats['missing']+=take;continue
            assert c+take<=n-1
            for i in pp:
                src.append(s.block_ids[0][i//16]*16+i%16)
                dst.append(m.large_block_ids[0][i//16]*16+i%16)
                pos.append(i)
            plan[rid]=(replace(a,large_before=c+take,large_delta=a.large_delta-take),m)
            self.mapped[rid]+=take
        if src:self.project(src,dst,pos)
        self.stats['mapped']+=len(src)
        x=self.orig(base,ids,plan)
        assert x.total_num_scheduled_tokens+len(src)==sum(a.large_delta for a,m in steps.values())
        return x
