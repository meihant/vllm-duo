"""FP16 teacher-forcing diagnostics only. No throughput inferred from these masks."""
import torch,math,json,random,os,sys,hashlib
from pathlib import Path
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from tools.evaluation import load_checkpoint
from transformers.models.qwen3.modeling_qwen3 import rotate_half
torch.set_grad_enabled(False)
torch.manual_seed(42)
def dump(path,d):
    p=Path(path);q=p.with_suffix('.tmp')
    q.write_text(json.dumps(d,ensure_ascii=False));q.replace(p)
def read(p):return json.loads(Path(p).read_text())
def records(part):
    return [r for p in sorted(Path('out/D',part).glob('*.json')) for r in read(p)['rows']]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def model(name):
    return AutoModelForCausalLM.from_pretrained('../models/Qwen3-'+name,dtype=torch.float16,local_files_only=True).to('cuda').eval()
def cuda(x):return torch.tensor(x,dtype=torch.long,device='cuda')
def rope(k,c,s):return k*c+rotate_half(k)*s
def att(q,k,v,idx,window=None,P=0,full=None):
    # [time,head,d]. Bound temporary attention scores even on a math backend.
    end=k.size(0);g=q.size(1)//8
    k=k.transpose(0,1).repeat_interleave(g,0)
    v=v.transpose(0,1).repeat_interleave(g,0)
    cols=torch.arange(end,device=q.device)[None,:]
    chunks=[]
    for ii in idx.split(192):
        x=q[ii].transpose(0,1)
        rows=ii[:,None]
        mask=(cols<=rows).unsqueeze(0)
        if window:
            visible=(cols<16)|(cols>rows-(window-16))|(rows<P)
            if full is not None:
                visible=visible.unsqueeze(0)|full.repeat_interleave(g)[:,None,None]
            mask=mask&visible
        out=F.scaled_dot_product_attention(x[None],k[None],v[None],attn_mask=mask[None])
        chunks.append(out[0].transpose(0,1))
    return torch.cat(chunks)
def forward(net,r,*,capture=None,score=None,heads=None,W=512,replace=None,oracle=None):
    ids=cuda(r['prompt']+r['ids'][:-1])
    m=net.model;h=m.embed_tokens(ids)
    T=len(ids);idx=torch.arange(T,device=h.device)
    c,s=m.rotary_emb(h[None],idx[None]);c=c[0,:,None];s=s[0,:,None]
    saved=[]
    for j,layer in enumerate(m.layers):
        a=layer.self_attn
        x=layer.input_layernorm(h)
        q=a.q_norm(a.q_proj(x).view(T,-1,128))
        k=a.k_norm(a.k_proj(x).view(T,8,128))
        v=a.v_proj(x).view(T,8,128)
        if capture is not None:
            saved.extend((k[capture].flatten(1),v[capture].flatten(1)))
        q=rope(q,c,s);k=rope(k,c,s)
        if replace is not None:
            ii,src=replace
            k[ii]=rope(src[2*j].view(-1,8,128),c[ii],s[ii])
            v[ii]=src[2*j+1].view(-1,8,128)
        z=att(q,k,v,idx,W if heads is not None else None,r['P'],None if heads is None else heads[j])
        if score is not None:
            ii,acc=score
            f=att(q,k,v,ii)
            w=att(q,k,v,ii,512,r['P'])
            delta=(f-w).view(len(ii),8,256).transpose(0,1)
            O=a.o_proj.weight.T.reshape(8,256,-1)
            acc[j]+=torch.bmm(delta,O).float().square().sum((1,2))
        h=h+a.o_proj(z.flatten(1))
        h=h+layer.mlp(layer.post_attention_layernorm(h))
    return m.norm(h),torch.stack(saved) if saved else None
src_layers=[round(27*j/35) for j in range(36)]
def select(r,n,rng):
    pos=list(range(len(r['ids'])))
    first=[i for i in pos if i+r['P']>=1024]
    switches=[i for i in pos if r['acts'][i]]
    near=sorted(pos,key=lambda i:abs(r['scores'][i]-.2))
    choices=set(near[:n//4])
    for pool in [first,switches,pos]:
        choices.update(rng.sample(pool,min(n//4,len(pool))))
    choices.update(rng.sample([i for i in pos if i not in choices],min(n,len(pos))-len(choices)))
    return sorted(choices)
def train(small,big,cal,path):
    rng=random.Random(42);importance=torch.zeros(28,8,device='cuda')
    n=0;data=[];samples=[]
    sx=torch.zeros(72,1024,device='cuda');sy=torch.zeros_like(sx)
    xx=torch.zeros(72,1024,1024,device='cuda');xy=torch.zeros_like(xx)
    sel=cuda([j*2+k for j in src_layers for k in (0,1)])
    for m,r in enumerate(cal):
        P=r['P']
        q=select(r,24,rng)
        samples.extend([dict(id=r['id'],pos=P+i-1,score=r['scores'][i],action=r['acts'][i]) for i in q])
        loc=sorted(rng.sample(range(P,P+len(r['ids'])-1),min(1000,len(r['ids'])-1))) if r['id'].isdigit() else []
        idx=cuda(loc)
        _,a=forward(small,r,capture=idx if loc else None,score=(cuda(q)+P-1,importance))
        if loc:
            _,b=forward(big,r,capture=idx)
            X=a[sel].float();Y=b.float()
            assert X.shape==Y.shape
            sx+=X.sum(1);sy+=Y.sum(1);n+=len(loc)
            xx.baddbmm_(X.transpose(1,2),X)
            xy.baddbmm_(X.transpose(1,2),Y)
            del X,Y,a,b
        print('cal',m,r['id'],n,len(samples),flush=True)
        data.append(dict(id=r['id'],loc=loc))
    scores=(importance/len(samples)).cpu()
    assert scores.isfinite().all() and scores.sum()>0
    order=scores.argsort(dim=1,descending=True)
    dump(path/'heads.json',dict(method='O projection squared L2',samples=samples,score=scores.tolist(),order=order.tolist(),selected={str(k):order[:,:k].tolist() for k in (8,6,4,2,0)}))
    weights=[];bias=[];mx=sx/n;my=sy/n
    for j in range(72):
        A=xx[j].double()-torch.outer(sx[j].double(),sx[j].double())/n
        B=xy[j].double()-torch.outer(sx[j].double(),sy[j].double())/n
        A.diagonal().add_(.001*A.trace()/1024)
        W=torch.linalg.solve(A,B).half()
        assert W.isfinite().all()
        weights.append(W);bias.append(my[j]-mx[j]@W.float())
    torch.save(dict(W=torch.stack(weights).cpu(),bias=torch.stack(bias).cpu(),mx=mx.cpu(),my=my.cpu()),path/'ridge.tmp')
    (path/'ridge.tmp').replace(path/'ridge.pt')
    dump(path/'fit.json',dict(n=n,train=data,layers=src_layers,alpha=.001,sha256=sha(path/'ridge.pt'),query_count=len(samples)))
def logits(net,h,head):
    y=net.lm_head(h).float()
    if head is None:return y,None
    features=torch.cat([h,y.topk(100).values,net.model.embed_tokens(y.argmax(-1))],-1).half()
    return y,head(features).sigmoid()
def compare(net,h0,h1,idx,head):
    vals=[]
    for ii in idx.split(32):
        x,p=logits(net,h0[ii],head);y,q=logits(net,h1[ii],head)
        a=x.log_softmax(-1);b=y.log_softmax(-1)
        z=[(a.exp()*(a-b)).sum(-1),(x.argmax(-1)==y.argmax(-1)).float()]
        if p is not None:z+=[p,q]
        vals.append(torch.stack(z,1))
    z=torch.cat(vals);assert z.isfinite().all()
    return z.tolist()
def gaps(r):
    prev=0;lst=[]
    for i,act in enumerate(r['acts']):
        if act:
            t=r['P']+i-1
            start=max(prev,r['P'])
            lst.append((start,max(0,t-start),t));prev=t+1
    return lst
def testA(small,big,r,weights):
    cuts=gaps(r)
    if not cuts or max(x[1] for x in cuts)==0:return {}
    P=r['P'];idx=cuda(list(range(P,P+len(r['ids'])-1)))
    _,src=forward(small,r,capture=idx)
    base,truth=forward(big,r,capture=idx)
    chosen=cuda([j*2+k for j in src_layers for k in (0,1)])
    pred=torch.bmm(src[chosen],weights['W']).float().add_(weights['bias'][:,None,:]).half()
    assert pred.isfinite().all()
    ii=cuda([x[2] for x in cuts])
    z={'cuts':cuts,'relative_mse':((pred-truth).float().square().mean((1,2))/truth.float().square().mean((1,2)).clamp_min(1e-12)).tolist(),'tests':{}}
    longest=max(cuts,key=lambda x:x[1])
    for mode,f,thr in [('oracle',100,1),('single',100,1)]+[('cont',f,1) for f in [25,50,75,100]]+[('cont',f,t) for f in [50,100] for t in (8,32)]:
        pos=[u for x,g,t in ([longest] if mode=='single' else cuts) if g>=thr for u in range(x,x+g*f//100)]
        if pos:
            jj=cuda(pos)
            repl=truth if mode=='oracle' else pred
            h,_=forward(big,r,replace=(jj,repl[:,jj-P]))
            if mode=='oracle':assert torch.equal(base,h)
        else:h=base
        z['tests'][f'{mode}_{f}_{thr}']=dict(mapped=len(pos),metrics=compare(big,base,h,ii,None) if pos else [[0,1]]*len(cuts))
    return z
def rankmask(order,k):
    a=torch.zeros((28,8),device='cuda',dtype=torch.bool)
    return a.scatter_(1,cuda(order)[:,:k],True)
def testB(small,head,r,order):
    P=r['P'];n=len(r['ids'])
    picks=sorted(random.Random(42).sample(range(n),min(96,n)))
    idx=cuda(picks)+P-1
    base,_=forward(small,r)
    ans=dict(indices=picks,actions=[r['acts'][i] for i in picks],tests={})
    for k,W,seed in [(k,512,0) for k in [8,6,4,2,0]]+[(4,512,s) for s in [11,22,33]]+[(k,W,0) for k in [2,4] for W in [256,1024]]:
        rng=random.Random(seed)
        o=order if not seed else [rng.sample(range(8),8) for _ in range(28)]
        h,_=forward(small,r,heads=rankmask(o,k),W=W)
        # Full prompt and all short histories must be numerically equivalent.
        assert torch.allclose(h[:max(P,W)],base[:max(P,W)],atol=.02,rtol=.01)
        ans['tests'][f'B{k}_{W}_{seed}']=compare(small,base,h,idx,head)
    return ans
def main():
    task=sys.argv[1]
    small=model('0.6B')
    big=model('8B') if task in ('fit','A') else None
    path=Path('.')
    if task=='fit':
        cal=records('cal')+records('cal3500')+records('cal7500')
        assert len(cal)==72
        c,s=small.model.rotary_emb(torch.zeros(1,device='cuda',dtype=torch.half),cuda([[0,15,511,4096,8191]]))
        k=torch.randn(5,8,128,device='cuda',dtype=torch.float16)
        c=c[0,:,None];s=s[0,:,None]
        err=float((k-rope(rope(k,c,s),c,-s)).abs().max())
        assert err<.01
        print('RoPE round trip max',err)
        train(small,big,cal,path);return
    order=read(path/'heads.json')['order']
    head=load_checkpoint('native_three_margin.pt','cuda')[0]
    weights=torch.load('ridge.pt',map_location='cuda',weights_only=True) if task=='A' else None
    for part in sys.argv[2:]:
        folder=Path('fixed')/task/part;folder.mkdir(parents=True,exist_ok=True)
        for r in records(part):
            file=folder/(r['id']+'.json')
            if file.exists():continue
            d=testA(small,big,r,weights) if task=='A' else testB(small,head,r,order)
            dump(file,dict(id=r['id'],P=r['P'],**d));print(file,flush=True)
if __name__=='__main__':main()
