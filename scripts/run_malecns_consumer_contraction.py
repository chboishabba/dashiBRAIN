"""One actual pinned addition example; no synthetic substitute for checkpoint."""
import argparse,json,time
import torch
from run_malecns_e8_teacher import load_teacher,save
from dashi.analysis.malecns_group_spectral import graph_order
from dashi.analysis.malecns_consumer_contraction import contract

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    for k in ("graph","dataset","checkpoint","checkpoint-sha","output"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--group",default="c3xc3",choices=("c2","c3","c8","c9","c3xc3"))
    p.add_argument("--chart",default="graph",choices=("graph","identity"))
    p.add_argument("--split",default="validation",choices=("train","validation","test"))
    p.add_argument("--index",type=int,default=0)
    p.add_argument("--budget",type=float,default=0.)
    p.add_argument("--chunk",type=int,default=16384)
    a=p.parse_args();start=time.monotonic()
    m,identity,dataset,_=load_teacher(a)
    rows,cols=m.rows.long(),m.cols.long();w=m.theta*m.edge_scale
    order=graph_order(rows,cols,w,m.n_nodes) if a.chart=="graph" else torch.arange(m.n_nodes,device=w.device)
    inv=torch.empty_like(order);inv[order]=torch.arange(m.n_nodes,device=w.device)
    items=dataset.ArithmeticDataset.from_json(a.dataset,a.split).by_operation["+"]
    if not 0<=a.index<len(items):raise ValueError("example index")
    e,y=dataset.ArithmeticDataset.arrays([items[a.index]])
    encoded=torch.as_tensor(e,device=w.device,dtype=w.dtype)
    drive=m._drive(encoded)
    nodes=m.output_nodes.long()
    if nodes.ndim!=2 or not nodes.shape[1] or m.temperature<=0:
        raise ValueError("unexpected source readout")
    # Construct exact linear mean port from original interface; independently
    # check against source readout on a deterministic probe and final state.
    ports=w.new_zeros((nodes.shape[0],m.n_nodes))
    ports.scatter_add_(1,nodes,torch.full(nodes.shape,1/nodes.shape[1],device=w.device,dtype=w.dtype))
    probe=torch.linspace(-1,1,m.n_nodes,device=w.device,dtype=w.dtype).reshape(-1,1)
    torch.testing.assert_close((ports@probe).T,m._readout(probe),atol=1e-6,rtol=1e-6)
    source,trace=m(encoded)
    torch.testing.assert_close((ports@trace["final_state"]).T,m._readout(trace["final_state"]),atol=1e-6,rtol=1e-6)
    print(json.dumps(dict(stage="source",seconds=time.monotonic()-start)),flush=True)
    tick=time.monotonic()
    def progress(rec):
        elapsed=time.monotonic()-tick
        print(json.dumps(dict(stage="contract",rate=rec["step"]/max(elapsed,1e-9),
            eta=elapsed*(m.steps-rec["step"])/rec["step"],**rec),allow_nan=False),flush=True)
    z,b,rec=contract(inv[rows],inv[cols],w,m.n_nodes,drive[order],ports[:,order]/m.temperature,
        steps=m.steps,readout_steps=m.readout_steps,alpha=m.alpha,group=a.group,budget=a.budget,chunk=a.chunk,callback=progress)
    logits=z.T
    error=float((logits-source).abs().sum(-1).max())
    save(a.output,dict(schema="malecns.consumer.contraction.v1",identity=identity,group=a.group,chart=a.chart,
        split=a.split,index=a.index,target=int(y[0]),source_logits=source.cpu(),contracted_logits=logits.cpu(),
        analytic_bound=b,observed_l1_error=error,observed_bound_excess=max(0.,error-b),
        agreement=bool(logits.argmax()==source.argmax()),receipts=rec,
        elapsed_seconds=time.monotonic()-start,task_acceptance=False,biological_memory_claim=False,
        formal_owner="chboishabba/dashi_agda#1564",
        attribution="docs/malecns_consumer_contraction_p0_20261202.md"))
if __name__=="__main__":main()
