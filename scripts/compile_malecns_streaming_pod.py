"""Immutable interval POD compiler; each stage can be rerun independently.
Reuse existing source snapshots and final edge-slab compiler. Hash-pinned
bank and row intervals replace the monolithic snapshot fit. No CI.
"""
import argparse,json,time
from pathlib import Path
import torch
from run_malecns_e8_teacher import sha,save
from dashi.analysis.malecns_streaming_pod import gram_interval,gram_join,basis_interval,finish_basis
from dashi.analysis.malecns_port_anchored_pod import build_anchors,rows,anchored_gram,anchored_coefficients,anchored_basis_rows,anchor_projection_error

def load(p,h):
    if sha(p)!=h:raise ValueError("artifact bytes")
    return torch.load(p,map_location="cpu",weights_only=True,mmap=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("anchors","gram","coeff","basis-rows","finish"))
    for k in ("source","source-sha","output"):p.add_argument("--"+k,required=True)
    for k in ("bank","bank-sha","ports","ports-sha","anchors","anchors-sha"):p.add_argument("--"+k)
    p.add_argument("--parts");p.add_argument("--coeff");p.add_argument("--coeff-sha")
    p.add_argument("--rank",type=int,default=96)
    p.add_argument("--start",type=int);p.add_argument("--stop",type=int)
    p.add_argument("--row-chunk",type=int,default=2048)
    p.add_argument("--max-columns",type=int,default=768)
    p.add_argument("--nonlinear-field",choices=("unforced","legacy_forced"),default="unforced")
    p.add_argument("--max-interval-bytes",type=int,default=128*1024*1024)
    p.add_argument("--pivot-workspace-bytes",type=int,default=2*1024*1024*1024)
    p.add_argument("--device",default="cuda")
    a=p.parse_args();t=time.monotonic()
    if a.rank<24 or a.rank%24 or a.row_chunk<1:raise ValueError("rank/row policy")
    source=load(a.source,a.source_sha)
    if source["schema"]!="dashi.cns.lila.transport.v1":raise ValueError("source packet")
    order=source["order"];n=order.numel()
    if a.stage=="anchors":
        if not a.ports or sha(a.ports)!=a.ports_sha:raise ValueError("ports identity")
        ports=json.loads(Path(a.ports).read_bytes())
        if order.dtype!=torch.long or not torch.equal(order.sort().values,torch.arange(n)):
            raise ValueError("source chart")
        inv=torch.empty_like(order);inv[order]=torch.arange(n)
        def remap(ids):
            if not ids or len(set(ids))!=len(ids) or any(type(i)is not int or not 0<=i<n for i in ids):
                raise ValueError("source port addresses")
            return inv[torch.tensor(ids)].tolist()
        anchors=build_anchors(n,remap(ports["sensors"]),[remap(g) for g in ports["motors"]],
                             remap(ports["readback"]),a.device,max_bytes=a.max_interval_bytes)
        save(a.output,dict(schema="cns.pod.anchors.v1",source_sha=a.source_sha,
            ports_sha=a.ports_sha,anchors=anchors))
        print(json.dumps(dict(stage=a.stage,anchor_rank=anchors["anchor_rank"],seconds=time.monotonic()-t)),flush=True)
        return
    if not a.bank or not a.bank_sha:raise ValueError("snapshot bank identity")
    if (a.anchors is None)!=(a.anchors_sha is None):raise ValueError("anchor identity")
    anchor=None;port_sha=None
    if a.anchors:
        v=load(a.anchors,a.anchors_sha)
        if v["schema"]!="cns.pod.anchors.v1" or v["source_sha"]!=a.source_sha:
            raise ValueError("anchor source binding")
        anchor=v["anchors"];port_sha=v["ports_sha"]
        if anchor["n"]!=n or not 0<anchor["anchor_rank"]<=a.rank:raise ValueError("anchor rank")
    if sha(a.bank)!=a.bank_sha:raise ValueError("snapshot manifest bytes")
    entries=json.loads(Path(a.bank).read_text());seen=set();bank=[];columns=0
    for e in entries:
        v=load(e["path"],e["sha256"])
        embodied=v["schema"]=="malecns.teacher.embodied.v1"
        key=(v["schema"],v.get("trace_sha"),v["split"],v["index"])
        source_ok=(v.get("source_sha")==a.source_sha and v.get("source_replay") is True) if embodied else (v["schema"]=="malecns.teacher.addition.v1" and v.get("source_parity") is True)
        if a.nonlinear_field=="unforced" and (not embodied or v.get("phi_unforced") is None):
            raise ValueError("unforced embodied snapshots required; recapture legacy forced-only data")
        if anchor is not None and embodied and v["ports_sha"]!=port_sha:
            raise ValueError("snapshot and anchor port identity")
        if a.nonlinear_field=="unforced":v=dict(v,phi=v["phi_unforced"])
        if (not source_ok or v["identity"]!=source["identity"]
                or v["split"]!="train" or key in seen
                or v["x"] is None or v["phi"] is None or v["x"].shape!=v["phi"].shape
                or v["x"].shape[0]!=n):raise ValueError("train source snapshot")
        seen.add(key);bank.append(v);columns+=v["x"].shape[1]
    if not a.rank<=columns<=a.max_columns:raise ValueError("snapshot column budget")
    identity=dict(source_sha=a.source_sha,bank_sha=a.bank_sha,rank=a.rank,columns=columns,
                  anchors_sha=a.anchors_sha,ports_sha=port_sha,nonlinear_field=a.nonlinear_field)
    def read_parts(kind):
        for e in json.loads(Path(a.parts).read_text()):
            v=load(e["path"],e["sha256"])
            if v["schema"]!=kind or v["identity"]!=identity:raise ValueError("part identity")
            if kind=="cns.pod.rows.v1" and v["coeff_sha"]!=a.coeff_sha:raise ValueError("coefficient identity")
            part=(v["lo"],v["hi"],v["x"],v["phi"])
            yield (*part,v["anchor_cross"]) if kind=="cns.pod.gram.v1" and anchor is not None else part
    if a.stage in ("gram","basis-rows"):
        lo,hi=a.start,a.stop
        if lo is None or hi is None or not 0<=lo<hi<=n:raise ValueError("row interval")
        # Charge concatenation plus gather staging; no full bank copy.
        if 4*(hi-lo)*columns*max(v["x"].element_size() for v in bank)+(0 if anchor is None else 8*(hi-lo)*anchor["anchor_rank"])>a.max_interval_bytes:
            raise ValueError("interval workspace; split interval")
        idx=order[lo:hi]
        x=torch.cat([v["x"][idx] for v in bank],1);phi=torch.cat([v["phi"][idx] for v in bank],1)
        if a.stage=="gram":
            if anchor is None:
                gx,gp=gram_interval(x,phi,0,hi-lo,a.device,row_chunk=a.row_chunk);extra={}
            else:
                gx,gp,h=anchored_gram(x,phi,rows(anchor,lo,hi),a.device,row_chunk=a.row_chunk)
                extra=dict(anchor_cross=h)
            out=dict(schema="cns.pod.gram.v1",identity=identity,lo=lo,hi=hi,x=gx,phi=gp,**extra)
        else:
            c=load(a.coeff,a.coeff_sha)
            if c["schema"]!="cns.pod.coeff.v1" or c["identity"]!=identity:raise ValueError("coeff identity")
            if anchor is None:q,u=basis_interval(x,phi,c["coeff"],0,hi-lo,a.device,row_chunk=a.row_chunk)
            else:q,u=anchored_basis_rows(x,phi,rows(anchor,lo,hi),c["coeff"],a.device,row_chunk=a.row_chunk)
            out=dict(schema="cns.pod.rows.v1",identity=identity,coeff_sha=a.coeff_sha,lo=lo,hi=hi,x=q,phi=u)
    elif a.stage=="coeff":
        if anchor is None:c=gram_join(read_parts("cns.pod.gram.v1"),n,columns,a.rank,a.device)
        else:c=anchored_coefficients(read_parts("cns.pod.gram.v1"),n,columns,a.rank,anchor["anchor_rank"],a.device)
        out=dict(schema="cns.pod.coeff.v1",identity=identity,coeff=c,parts_sha=sha(a.parts))
    else:
        c=load(a.coeff,a.coeff_sha)
        if c["schema"]!="cns.pod.coeff.v1" or c["identity"]!=identity:raise ValueError("coeff identity")
        basis=finish_basis(read_parts("cns.pod.rows.v1"),n,a.rank,a.device,
            row_chunk=a.row_chunk,pivot_workspace_bytes=a.pivot_workspace_bytes)
        if anchor is not None:
            error=anchor_projection_error(basis["Q"],anchor,a.device,row_chunk=a.row_chunk)
            if not error<=1e-5:raise ValueError("published FP32 port projection unpaid")
            basis["anchor_projection_error"]=error
        out=dict(schema="cns.compact.basis.v1",source_sha=a.source_sha,
            snapshot_manifest_sha=a.bank_sha,rank=a.rank,basis=basis,coeff_sha=a.coeff_sha,parts_sha=sha(a.parts),
            anchors_sha=a.anchors_sha,ports_sha=port_sha,anchor_rank=0 if anchor is None else anchor["anchor_rank"],
            nonlinear_field=a.nonlinear_field)
    save(a.output,out)
    print(json.dumps(dict(stage=a.stage,seconds=time.monotonic()-t)),flush=True)

if __name__=="__main__":main()
