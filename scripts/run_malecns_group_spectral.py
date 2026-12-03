"""Actual pinned addition checkpoint, spectral recurrent comparison, one example."""
import argparse,json,time
import torch
from run_malecns_e8_teacher import load_teacher,save
from dashi.analysis.malecns_group_spectral import choose_chart,rollout
from dashi.analysis.malecns_rotational_codec import _words

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    for k in ("graph","dataset","checkpoint","checkpoint-sha","output"):p.add_argument("--"+k,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--group",default="c3xc3",choices=("c2","c3","c8","c9","c3xc3"))
    p.add_argument("--split",default="validation",choices=("train","validation","test"))
    p.add_argument("--index",type=int,default=0)
    p.add_argument("--budget",type=float,default=0.)
    p.add_argument("--e8-scale",type=float)
    p.add_argument("--chunk",type=int,default=16384)
    a=p.parse_args();start=time.monotonic()
    m,ident,dataset,_=load_teacher(a)
    rows,cols=m.rows.long(),m.cols.long();w=m.theta*m.edge_scale
    codec,label,metrics=choose_chart(rows,cols,w,m.n_nodes,a.group)
    r,c,v=codec.reopen()
    if not (torch.equal(rows,r) and torch.equal(cols,c) and torch.equal(_words(w),_words(v))):
        raise RuntimeError("source reopen")
    del r,c,v
    print(json.dumps(dict(stage="fit",chart=label,metrics=metrics,seconds=time.monotonic()-start)),flush=True)
    items=dataset.ArithmeticDataset.from_json(a.dataset,a.split).by_operation["+"]
    if not 0<=a.index<len(items):raise ValueError("example index")
    e,y=dataset.ArithmeticDataset.arrays([items[a.index]])
    e=torch.as_tensor(e,device=a.device,dtype=w.dtype)
    drive=m._drive(e)
    norm=float(torch.zeros(m.n_nodes,device=w.device,dtype=torch.float64).index_add_(0,rows,w.double().abs()).max())
    source,trace=m(e)
    def run(label,budget,full,scale=None):
        tick=time.monotonic()
        def progress(rec):
            elapsed=time.monotonic()-tick
            print(json.dumps(dict(stage=label,rate=rec["step"]/max(elapsed,1e-9),
                eta=elapsed*(m.steps-rec["step"])/rec["step"],**rec),allow_nan=False),flush=True)
        s,outs,recs=rollout(codec,drive,steps=m.steps,alpha=m.alpha,budget=budget,
            all_residual=full,e8_scale=scale,chunk=a.chunk,readout=m._readout,callback=progress,source_norm=norm)
        logits=torch.stack(outs[-m.readout_steps:]).mean(0)/m.temperature
        return dict(logits=logits.cpu(),state=s.cpu(),receipts=recs,seconds=time.monotonic()-tick,
            logits_max_error=float((logits-source).abs().max()),
            state_max_error=float((s-trace["final_state"]).abs().max()),
            agree=bool(logits.argmax()==source.argmax()))
    full=run("full",0.,True)
    coarse=run("selective",a.budget,False,a.e8_scale)
    save(a.output,dict(schema="malecns.group.spectral.v1",identity=ident,split=a.split,index=a.index,
        source_word_exact=True,source_logits=source.cpu(),target=int(y[0]),chart=label,metrics=metrics,
        full=full,selective=coarse,source_norm=norm,task_acceptance=False,biological_memory_claim=False,
        attribution="docs/malecns_group_spectral_p0_20261202.md"))
if __name__=="__main__":main()
