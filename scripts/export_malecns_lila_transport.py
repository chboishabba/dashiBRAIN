"""Export pinned trained MaleCNS operator and independent replay witness to LILA.
Uses original loader and original forward; no synthetic graph fallback.
One source example per invocation, GPU default, immutable packet.
"""
import argparse
import json
import time
import torch
from run_malecns_e8_teacher import load_teacher, save
from dashi.analysis.malecns_group_spectral import graph_order


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    for k in ("graph","dataset","checkpoint","checkpoint-sha","output"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--chart",choices=("identity","graph"),default="identity")
    p.add_argument("--split",choices=("train","validation","test"),default="validation")
    p.add_argument("--index",type=int,default=0)
    a=p.parse_args()
    t=time.monotonic()
    m,ident,dataset,_=load_teacher(a)
    print(json.dumps(dict(stage="source_loaded",seconds=time.monotonic()-t)),flush=True)
    rows,cols=m.rows.long(),m.cols.long()
    w=m.theta*m.edge_scale
    order=graph_order(rows,cols,w,m.n_nodes) if a.chart=="graph" else torch.arange(m.n_nodes,device=w.device)
    inv=torch.empty_like(order)
    inv[order]=torch.arange(m.n_nodes,device=w.device)
    nodes=m.output_nodes.long()
    ports=w.new_zeros((nodes.shape[0],m.n_nodes))
    ports.scatter_add_(1,nodes,torch.full(nodes.shape,1/nodes.shape[1],device=w.device,dtype=w.dtype))
    probe=torch.linspace(-1,1,m.n_nodes,device=w.device,dtype=w.dtype).reshape(-1,1)
    torch.testing.assert_close((ports@probe).T,m._readout(probe),atol=1e-6,rtol=1e-6)
    items=dataset.ArithmeticDataset.from_json(a.dataset,a.split).by_operation["+"]
    if not 0<=a.index<len(items):raise ValueError("source example index")
    e,_=dataset.ArithmeticDataset.arrays([items[a.index]])
    encoded=torch.as_tensor(e,device=w.device,dtype=w.dtype)
    logits,trace=m(encoded)
    print(json.dumps(dict(stage="original_forward",seconds=time.monotonic()-t)),flush=True)
    save(a.output,dict(schema="dashi.cns.lila.transport.v1",identity=ident,
        chart=a.chart,split=a.split,index=a.index,order=order.cpu(),
        rows=inv[rows].cpu(),cols=inv[cols].cpu(),weights=w.cpu(),
        ports=(ports[:,order]/m.temperature).cpu(),
        drive=m._drive(encoded)[order].cpu(),
        source_state=trace["final_state"][order].cpu(),source_logits=logits.cpu(),
        biological_equivalence=False))

if __name__=="__main__":main()
