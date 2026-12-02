"""Native-device first source-bound codec diagnostic; not full task acceptance."""
import argparse,json,time
import torch
from run_malecns_e8_teacher import load_teacher,save
from dashi.analysis.malecns_rotational_codec import fit_rotational_codec,source_action,_words


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    for k in ("graph","dataset","checkpoint","checkpoint-sha","output"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--q",type=int,choices=(2,3,8,9),default=8)
    p.add_argument("--chunk",type=int,default=65536)
    a=p.parse_args()
    if a.chunk<1:raise ValueError("chunk")
    start=time.monotonic()
    m,identity,_,_=load_teacher(a)
    w=m.theta*m.edge_scale
    rows,cols=m.rows.long(),m.cols.long()
    print(json.dumps(dict(stage="source",edges=w.numel(),seconds=time.monotonic()-start)),flush=True)
    c=fit_rotational_codec(rows,cols,w,m.n_nodes,a.q)
    exact=torch.equal(_words(c.reopen()),_words(w))
    if not exact:raise RuntimeError("source word mismatch")
    print(json.dumps(dict(stage="codec",orbits=c.orbit_keys.numel(),residuals=c.residual_indices.numel())),flush=True)
    x=torch.linspace(-1,1,m.n_nodes,device=w.device,dtype=w.dtype).reshape(-1,1)
    source=source_action(rows,cols,w,x,a.chunk)
    spectral=c.action(x,chunk=a.chunk)
    coarse=c.action(x,reopen=False,chunk=a.chunk)
    error=(spectral-source).abs()
    # Measured diagnostics only: no unregistered task tolerance or speedup.
    save(a.output,dict(schema="malecns.rotational.codec.v1",identity=identity,
        q=a.q,source_word_exact=exact,edges=w.numel(),complete_orbits=c.orbit_keys.numel(),
        residual_words=c.residual_indices.numel(),codec_tensor_bytes=c.tensor_bytes(),
        raw_tensor_bytes=sum(t.numel()*t.element_size() for t in (rows,cols,w)),
        full_action_max_error=float(error.max()),coarse_action_max_error=float((coarse-source).abs().max()),
        seconds=time.monotonic()-start,task_acceptance=False,biological_memory_claim=False,
        attribution="docs/malecns_spectral_attribution_execution_20261202.md",
        formal_owner="chboishabba/dashi_agda#1564"))
if __name__=="__main__":main()
