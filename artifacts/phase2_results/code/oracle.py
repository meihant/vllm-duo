"""Upper-bound test on the single large-to-small boundary. Never used in natural generation."""
import numpy as np
import torch,time,pickle,json
from pathlib import Path

def install(m,root):
    started=time.perf_counter()
    # Local, self-recorded trace from the immediately preceding F profile.
    with open(root.parent/'F.replay.profile'/'metadata.bin','rb') as f:
        records=pickle.load(f)
    r=m.runners['small']
    big=m.runners['large']
    pre={}
    width=r.input_batch.token_ids_cpu.shape[1]
    assert not r.enable_prompt_embeds and not r.uses_mrope and r.uses_xdrope_dim<=0
    for step,(model,ids,count,pos,slots,cu,seq,discard) in records.items():
        if model!='small' or step-1 not in records or records[step-1][0]!='large':continue
        rows=np.repeat(np.arange(len(count)),count)
        indices=torch.from_numpy(rows*width+pos)
        table=(rows,pos//16)
        pre[step]=(ids,count,pos,slots,cu,seq,discard,indices,table,torch.as_tensor(cu[1:]-1,device=r.device))
    torch.cuda.synchronize()
    large_forward=big._model_forward
    prepare=r._prepare_inputs
    state=dict(last=0,count=0,remapped_steps=0,remapped_slots=0,prepare_seconds=time.perf_counter()-started,prefetch_ns=0,consume_ns=0)
    tab=r.input_batch.block_table[0]
    def forward(*args,**kw):
        out=large_forward(*args,**kw)
        step=m.step+1
        if m.active and step in pre:
            start=time.perf_counter_ns()
            ids,count,pos,slots,cu,seq,discard,indices,table,logits=pre[step]
            n=len(pos)
            nr=len(ids)
            # Queue metadata on the same stream after 8B forward, before its
            # logits and sampling. Static graph destinations stay unchanged.
            r.positions.np[:n]=pos
            r.positions.copy_to_gpu(n)
            r.query_start_loc.np[:nr+1]=cu
            r.query_start_loc.np[nr+1:].fill(n)
            r.query_start_loc.copy_to_gpu()
            r.seq_lens.np[:nr]=seq
            r.seq_lens.np[nr:].fill(0)
            r.seq_lens.copy_to_gpu()
            r.discard_request_mask.np[:nr]=discard
            r.discard_request_mask.copy_to_gpu(nr)
            state['last']=step
            state['prefetch_ns']+=time.perf_counter_ns()-start
        return out
    def consume(o,scheduled):
        if m.step not in pre or not m.active:return prepare(o,scheduled)
        start=time.perf_counter_ns()
        assert state['last']==m.step
        ids,count,pos,slots,cu,seq,discard,indices,table,logits=pre[m.step]
        b=r.input_batch
        n=len(pos)
        nr=len(ids)
        # Verify current request order, CPU cursors and physical slot mapping.
        assert list(b.req_ids)==ids and np.array_equal(scheduled,count)
        assert np.array_equal(b.num_computed_tokens_cpu[:nr]+scheduled,seq)
        # Physical page IDs may differ across processes after frees. Resolve
        # recorded logical coordinates on the current allocator, never replay IDs.
        live=tab.block_table.np[table]*16+pos%16
        changed=int(np.count_nonzero(live!=slots))
        state['remapped_steps']+=int(changed!=0)
        state['remapped_slots']+=changed
        tab.slot_mapping.np[:n]=live
        tab.commit_slot_mapping(n)
        assert not o.scheduled_spec_decode_tokens and not b.req_prompt_embeds
        b.block_table.commit_block_table(nr)
        # Input token IDs are always gathered from the real live batch.
        torch.index_select(b.token_ids_cpu_tensor.flatten(),0,indices,out=r.input_ids.cpu[:n])
        r._prepare_input_ids(o,n,cu[1:])
        state['count']+=1
        state['consume_ns']+=time.perf_counter_ns()-start
        return logits,None
    big._model_forward=forward
    r._prepare_inputs=consume
    def finish():
        state.update(planned=len(pre),boundary='large>small')
        assert state['count']==len(pre)>0
        (root/'oracle.json').write_text(json.dumps(state,indent=2))
    return finish
