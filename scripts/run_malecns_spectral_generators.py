"""Source-bound generator memory fit/replay, one original addition example.

No training on validation/test. Cache is immutable; actual student learning
updates have separate revision semantics. Local native GPU default.
"""
import argparse,json,time
import torch
from run_malecns_e8_teacher import load_teacher,save
from dashi.analysis.malecns_group_spectral import graph_order
from dashi.analysis.malecns_spectral_generators import GeneratorMemory
from dashi.analysis.malecns_rotational_codec import _words


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("fit","replay"))
    for k in ("graph","dataset","checkpoint","checkpoint-sha","cache"):p.add_argument("--"+k,required=True)
    p.add_argument("--cache-sha");p.add_argument("--output")
    p.add_argument("--device",default="cuda")
    p.add_argument("--group",default="c3xc3",choices=("c2","c3","c8","c9","c3xc3"))
    p.add_argument("--chart",default="graph",choices=("graph","identity"))
    p.add_argument("--budget",type=float,default=0.)
    p.add_argument("--slack",type=float,default=0.)
    p.add_argument("--split",default="validation",choices=("train","validation","test"))
    p.add_argument("--index",type=int,default=0)
    p.add_argument("--chunk",type=int,default=16384)
    a=p.parse_args();tick=time.monotonic()
    if a.slack<0 or not torch.isfinite(torch.tensor(a.slack)):raise ValueError("envelope slack")
    m,ident,dataset,_=load_teacher(a)
    rows,cols=m.rows.long(),m.cols.long();w=m.theta*m.edge_scale
    nodes=m.output_nodes.long()
    ports=w.new_zeros((nodes.shape[0],m.n_nodes))
    ports.scatter_add_(1,nodes,torch.full(nodes.shape,1/nodes.shape[1],device=w.device,dtype=w.dtype))
    probe=torch.linspace(-1,1,m.n_nodes,device=w.device,dtype=w.dtype).reshape(-1,1)
    torch.testing.assert_close((ports@probe).T,m._readout(probe),atol=1e-6,rtol=1e-6)
    policy=dict(source=ident,group=a.group,chart=a.chart,budget=a.budget,slack=a.slack)
    if a.action=="fit":
        order=graph_order(rows,cols,w,m.n_nodes) if a.chart=="graph" else torch.arange(m.n_nodes,device=w.device)
        inv=torch.empty_like(order);inv[order]=torch.arange(m.n_nodes,device=w.device)
        c=GeneratorMemory(inv[rows],inv[cols],w,m.n_nodes,ports[:,order]/m.temperature,w.abs()+a.slack,
            steps=m.steps,readout_steps=m.readout_steps,alpha=m.alpha,group=a.group,budget=a.budget,identity=policy)
        c.chart_order=order
        sha=c.save(a.cache)
        print(json.dumps(dict(stage="fit",cache_sha=sha,tensor_bytes=c.tensor_bytes(),active_pairs=c.gpairs.numel(),generators=c.gen.numel(),residual_words=c.res.numel(),cold_words=c.cold.numel(),tied_edges=c.tied_ids.numel(),
                              elapsed=time.monotonic()-tick)),flush=True)
        return
    if not a.cache_sha or not a.output:raise ValueError("replay requires independently retained cache hash and output")
    c=GeneratorMemory.load(a.cache,a.cache_sha,identity=policy,device=a.device)
    order=c.chart_order
    if c.version!=0 or not torch.equal(_words(c.weights()),_words(w)) or not torch.equal(order[c.rows],rows) or not torch.equal(order[c.cols],cols):
        raise ValueError("not original frozen teacher cache")
    if not torch.equal(c.ports,ports[:,order]/m.temperature):
        raise ValueError("source readout mismatch")
    items=dataset.ArithmeticDataset.from_json(a.dataset,a.split).by_operation["+"]
    if not 0<=a.index<len(items):raise ValueError("example index")
    e,y=dataset.ArithmeticDataset.arrays([items[a.index]])
    encoded=torch.as_tensor(e,device=w.device,dtype=w.dtype)
    src,trace=m(encoded);drive=m._drive(encoded)
    elapsed=time.monotonic()
    def progress(rec):
        dt=time.monotonic()-elapsed
        print(json.dumps(dict(stage="replay",rate=rec["step"]/max(dt,1e-9),
              eta=dt*(m.steps-rec["step"])/rec["step"],**rec),allow_nan=False),flush=True)
    z,ids,key=c.run(drive[order],chunk=a.chunk,callback=progress,return_key=True)
    logits=z.T;err=float((logits-src).abs().sum(-1).max())
    save(a.output,dict(schema="malecns.generator.memory.replay.v1",identity=policy,cache_sha=a.cache_sha,
        split=a.split,index=a.index,target=int(y[0]),
        prefix=f'{items[a.index]["a"]} + {items[a.index]["b"]} =',group=sorted([int(items[a.index]["a"]),int(items[a.index]["b"])]),source_logits=src.cpu(),logits=logits.cpu(),
        source_key=trace["final_state"].T.cpu(),active_key=key.cpu(),source_node_indices=order[ids].cpu(),
        analytic_bound=sum(c.debt),observed_l1_error=err,agreement=bool(logits.argmax()==src.argmax()),
        generator_count=c.gen.numel(),residual_count=c.res.numel(),cold_count=c.cold.numel(),
        resident_tensor_bytes=c.tensor_bytes(),seconds=time.monotonic()-elapsed,
        task_acceptance=False,biological_memory_claim=False))
if __name__=="__main__":main()
