"""Offline checkpointed embodied source snapshots, not the resident learner.
One immutable step per invocation. Original effective weights from the
pinned transport packet, explicit local sensory drives, no global map.
Neural arithmetic native device; edge slabs streamed from host.
"""
import argparse,json,time
from pathlib import Path
import torch
from run_malecns_e8_teacher import sha,save

def load(p,h):
    if sha(p)!=h:raise ValueError("artifact bytes")
    return torch.load(p,map_location="cpu",weights_only=True,mmap=True)

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    for k in ("source","source-sha","trace","trace-sha","ports","ports-sha","output"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--previous");p.add_argument("--previous-sha")
    p.add_argument("--step",type=int,required=True)
    p.add_argument("--edge-chunk",type=int,default=65536)
    p.add_argument("--device",default="cuda")
    a=p.parse_args();start=time.monotonic()
    s=load(a.source,a.source_sha)
    if s["schema"]!="dashi.cns.lila.transport.v1":raise ValueError("source packet")
    if sha(a.trace)!=a.trace_sha or sha(a.ports)!=a.ports_sha:raise ValueError("trace or ports bytes")
    trace=json.loads(Path(a.trace).read_text());ports=json.loads(Path(a.ports).read_text())
    if (trace["split"]!="train" or not trace.get("family") or
            not 0<=a.step<len(trace["drives"]) or a.edge_chunk<1):
        raise ValueError("train-only declared source trajectory")
    if (a.previous is None)!=(a.previous_sha is None) or (a.step==0)!=(a.previous is None):
        raise ValueError("source step checkpoint")
    n=s["order"].numel();order=s["order"];inv=torch.empty_like(order);inv[order]=torch.arange(n)
    ids=ports["sensors"]
    if not ids or len(set(ids))!=len(ids) or any(type(i)is not int or not 0<=i<n for i in ids):
        raise ValueError("sensor addresses")
    sensor=inv[torch.tensor(ids)].to(a.device)
    dtype=s["weights"].dtype
    x=torch.zeros((n,1),dtype=dtype,device=a.device)
    if a.previous is not None:
        prev=load(a.previous,a.previous_sha)
        if (prev["schema"]!="malecns.teacher.embodied.v1" or prev["source_sha"]!=a.source_sha
                or prev["trace_sha"]!=a.trace_sha or prev["ports_sha"]!=a.ports_sha
                or prev["index"]!=a.step-1 or not prev["source_replay"]):
            raise ValueError("previous source trajectory identity")
        x=prev["x"][order].to(a.device)
    u=x.new_tensor(trace["drives"][a.step]).reshape(-1,1)
    if u.shape!=(len(ids),1) or not torch.isfinite(u).all():raise ValueError("declared drive")
    v=torch.zeros_like(x);rows,cols,w=(s[k] for k in ("rows","cols","weights"))
    for lo in range(0,w.numel(),a.edge_chunk):
        hi=min(lo+a.edge_chunk,w.numel())
        rr=rows[lo:hi].to(a.device);cc=cols[lo:hi].to(a.device)
        v.index_add_(0,rr,w[lo:hi].to(a.device)[:,None]*x[cc])
        if lo//a.edge_chunk%32==0 or hi==w.numel():
            dt=time.monotonic()-start
            print(json.dumps(dict(edges=hi,total=w.numel(),rate=hi/max(dt,1e-9),
                eta=(w.numel()-hi)*dt/max(hi,1))),flush=True)
    unforced=torch.tanh(v)
    v.index_add_(0,sensor,u)
    phi=torch.tanh(v);alpha=s["identity"]["alpha"]
    x=(1-alpha)*x+alpha*phi
    if not torch.isfinite(x).all():raise ValueError("nonfinite source state")
    # Store source-order snapshots, as expected by both POD compilers.
    save(a.output,dict(schema="malecns.teacher.embodied.v1",identity=s["identity"],
        source_sha=a.source_sha,trace_sha=a.trace_sha,ports_sha=a.ports_sha,
        family=trace["family"],split="train",index=a.step,previous_sha=a.previous_sha,
        x=x.cpu()[inv],phi=phi.cpu()[inv],phi_unforced=unforced.cpu()[inv],source_replay=True,source_parity=False,
        seconds=time.monotonic()-start))

if __name__=="__main__":main()
