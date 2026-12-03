"""One bounded source row per invocation, immutable weight-patch receipt."""
import argparse,json,time,math
from pathlib import Path
import torch
from scripts.run_malecns_spike_source import pin,gpu
from scripts.run_malecns_e8_teacher import sha,save
from dashi.analysis.malecns_sampled_writeback import solve_row,merge_targets

def main():
    p=argparse.ArgumentParser()
    for k in ("manifest","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--manifest-sha",required=True);p.add_argument("--row",type=int,required=True)
    p.add_argument("--soft-seconds",type=float,default=70.);a=p.parse_args();start=time.monotonic()
    if sha(a.manifest)!=a.manifest_sha or not 0<a.soft_seconds<=85:raise ValueError("registered row solve")
    s=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if s["schema"]!="malecns.sampled-writeback.v1":raise ValueError("source inverse manifest")
    def load(k):return torch.load(pin(base,s[k]),map_location="cpu",weights_only=True,mmap=True)
    source,basis,target=load("source"),load("basis"),load("target")
    if (source["schema"]!="dashi.cns.lila.transport.v1" or basis["schema"]!="cns.compact.basis.v1"
        or target["schema"]!="malecns.sampled-writeback-target.v1"
        or basis["source_sha"]!=s["source"]["sha256"] or target["source_sha"]!=s["source"]["sha256"]
        or target["basis_sha"]!=s["basis"]["sha256"] or target["fixed_basis"] is not True
        or basis.get("ports_sha")!=target["ports_sha"]):
        raise ValueError("same actual source, basis and port identity")
    order=source["order"];Q=basis["basis"]["Q"];sites=basis["basis"]["sites"]
    if order.dtype!=torch.long or not torch.equal(order.sort().values,torch.arange(len(order))) or len(Q)!=len(order):
        raise ValueError("source order")
    inv=torch.empty_like(order);inv[order]=torch.arange(len(order))
    sensors=inv[torch.tensor(target["ports"]["sensors"],dtype=torch.long)]
    tol=s["tolerance"]
    if not math.isfinite(tol) or tol<0:raise ValueError("explicit tolerance")
    rows=merge_targets(sites,sensors,target["C"],target["D"],tol)
    if a.row not in rows:raise ValueError("registered demanded source row")
    ids=torch.where(source["rows"]==a.row)[0];cols=source["cols"][ids]
    if not 0<=len(ids)*Q.shape[1]<=s["max_terms"] or torch.any((cols<0)|(cols>=len(Q))):
        raise ValueError("bounded row support")
    device=gpu();x=Q[cols].to(device);old=source["weights"][ids].to(device)
    wanted=torch.stack(rows[a.row]).double().to(device)
    desired=(wanted.max(0).values+wanted.min(0).values)/2
    word,r=solve_row(x,old,desired,max_delta=s["max_delta"],tolerance=tol,
        iterations=s["iterations"],deadline=start+a.soft_seconds)
    errors=(x.double().T@word.double()-wanted).abs().amax(dim=1)
    r["accepted"]=bool((errors<=tol).all())
    r["consumer_errors"]=errors.cpu().tolist()
    changed=word!=old
    save(a.output,dict(schema="malecns.sampled-writeback-row.v1",manifest_sha=a.manifest_sha,
        source_sha=s["source"]["sha256"],basis_sha=s["basis"]["sha256"],target_sha=s["target"]["sha256"],
        row=a.row,edge_ids=ids[changed.cpu()] if r["accepted"] else ids[:0],
        before=old[changed].cpu() if r["accepted"] else old[:0].cpu(),
        after=word[changed].cpu() if r["accepted"] else word[:0].cpu(),receipt=r,
        required_rows=sorted(rows),seconds=time.monotonic()-start,upstream_theta_written=False))
    print(json.dumps(dict(row=a.row,**r)),flush=True)
if __name__=="__main__":main()
