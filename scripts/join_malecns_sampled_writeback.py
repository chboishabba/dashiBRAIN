"""Join a complete set of independently paid sampled-source row patches.
The original trained source packet remains immutable. The candidate overlay
is a new effective-weight revision; upstream theta and learned symbol ports
are NOT included. Verify actual changed weight words and every demanded row.
"""
import argparse,json,time,math
from pathlib import Path
import torch
from scripts.run_malecns_spike_source import pin,gpu
from scripts.run_malecns_e8_teacher import sha,save
from dashi.analysis.malecns_sampled_writeback import merge_targets

def same_words(a,b):
    return a.dtype==b.dtype and a.shape==b.shape and torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    for k in ("manifest","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--manifest-sha",required=True);p.add_argument("--soft-seconds",type=float,default=75.)
    a=p.parse_args();start=time.monotonic()
    if sha(a.manifest)!=a.manifest_sha or not 0<a.soft_seconds<=85:raise ValueError("registered join")
    s=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if s["schema"]!="malecns.sampled-writeback-join.v1":raise ValueError("join contract")
    mp=pin(base,s["solve_manifest"]);m=json.loads(mp.read_bytes());mb=mp.parent
    if m["schema"]!="malecns.sampled-writeback.v1":raise ValueError("source inverse manifest")
    def load(k):return torch.load(pin(mb,m[k]),map_location="cpu",weights_only=True,mmap=True)
    source,basis,target=load("source"),load("basis"),load("target")
    if (source["schema"]!="dashi.cns.lila.transport.v1" or basis["schema"]!="cns.compact.basis.v1"
        or target["schema"]!="malecns.sampled-writeback-target.v1" or basis["source_sha"]!=m["source"]["sha256"]
        or target["source_sha"]!=m["source"]["sha256"] or target["basis_sha"]!=m["basis"]["sha256"]
        or target["fixed_basis"] is not True or basis.get("ports_sha")!=target["ports_sha"]):
        raise ValueError("same source and basis")
    order=source["order"];Q=basis["basis"]["Q"];sites=basis["basis"]["sites"]
    if order.dtype!=torch.long or not torch.equal(order.sort().values,torch.arange(len(order))) or len(Q)!=len(order):
        raise ValueError("source order")
    inv=torch.empty_like(order);inv[order]=torch.arange(len(order))
    sensors=inv[torch.tensor(target["ports"]["sensors"],dtype=torch.long)]
    tol,cap=m["tolerance"],m["max_delta"]
    if not all(math.isfinite(v) and v>=0 for v in (tol,cap)):raise ValueError("registered bounds")
    wanted=merge_targets(sites,sensors,target["C"],target["D"],tol)
    seen={};all_ids=[];all_before=[];all_after=[];errors={};device=gpu()
    for spec in s["rows"]:
        if time.monotonic()-start>=a.soft_seconds:raise TimeoutError("unpaid overlay join")
        r=torch.load(pin(base,spec),map_location="cpu",weights_only=True,mmap=True)
        j=r["row"]
        if (r["schema"]!="malecns.sampled-writeback-row.v1" or r["manifest_sha"]!=s["solve_manifest"]["sha256"]
            or r["source_sha"]!=m["source"]["sha256"] or r["basis_sha"]!=m["basis"]["sha256"]
            or r["target_sha"]!=m["target"]["sha256"] or r["receipt"]["accepted"] is not True
            or j not in wanted or j in seen or r["required_rows"]!=sorted(wanted)):
            raise ValueError("complete distinct paid rows")
        ids,before,after=r["edge_ids"],r["before"],r["after"]
        w=source["weights"];rr=source["rows"]
        if (ids.dtype!=torch.long or ids.ndim!=1 or len(torch.unique(ids))!=len(ids)
            or not bool(((ids>=0)&(ids<len(w))).all()) or not bool((rr[ids]==j).all())
            or not same_words(w[ids],before) or before.shape!=after.shape or after.dtype!=w.dtype
            or not bool(torch.isfinite(after).all())):raise ValueError("original source word binding")
        if (not bool(((after.double()-before.double()).abs()<=cap).all())
            or not bool(((before>0)&(after>=0)|(before<0)&(after<=0)|(before==0)&(after==0)).all())):
            raise ValueError("support/sign/update bound")
        rowids=torch.where(rr==j)[0];cols=source["cols"][rowids]
        if len(rowids)*Q.shape[1]>m["max_terms"]:raise ValueError("row budget")
        local=w[rowids].clone()
        loc=torch.searchsorted(rowids,ids)
        local[loc]=after
        actual=Q[cols].to(device,dtype=torch.float64).T@local.to(device,dtype=torch.float64)
        want=torch.stack(wanted[j]).to(device,dtype=torch.float64)
        error=(actual-want).abs().amax(dim=1)
        if not bool(torch.isfinite(error).all() and (error<=tol).all()):
            raise ValueError("independent sampled-row recomputation failed")
        errors[str(j)]=error.cpu().tolist();seen[j]=spec["sha256"]
        all_ids.append(ids);all_before.append(before);all_after.append(after)
    if set(seen)!=set(wanted):raise ValueError("incomplete source consumer family")
    ids=torch.cat(all_ids);perm=ids.argsort()
    save(a.output,dict(schema="malecns.sampled-weight-overlay.v1",source_sha=m["source"]["sha256"],
        basis_sha=m["basis"]["sha256"],target_sha=m["target"]["sha256"],manifest_sha=a.manifest_sha,
        edge_ids=ids[perm],before=torch.cat(all_before)[perm],after=torch.cat(all_after)[perm],
        row_receipts=seen,consumer_errors=errors,complete_sampled_row_family=True,
        full_source_trajectory_certified=False,upstream_theta_written=False,seconds=time.monotonic()-start))
if __name__=="__main__":main()
