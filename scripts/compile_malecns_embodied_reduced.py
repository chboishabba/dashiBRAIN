"""Staged, immutable MaleCNS -> compact embodied chart compiler.

Run one bounded interval per invocation; source graph is memory-mapped
on host. Snapshot basis stage is separate and must fit the declared
snapshot budget. Neural arithmetic is on the selected native device.
"""
import argparse,json,time
from pathlib import Path
import torch
from run_malecns_e8_teacher import sha,save
from dashi.analysis.malecns_embodied_reduced_chart import prepare_basis,sampled_edge_slab,finish_chart


def load(path,digest):
    if sha(path)!=digest:raise ValueError("artifact hash")
    return torch.load(path,map_location="cpu",weights_only=True,mmap=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("basis","slab","finish"))
    for k in ("source","source-sha","output"):p.add_argument("--"+k,required=True)
    for k in ("snapshots","basis","basis-sha","slabs","ports"):p.add_argument("--"+k)
    p.add_argument("--rank",type=int,default=96)
    p.add_argument("--max-snapshot-columns",type=int,default=192)
    p.add_argument("--max-basis-input-bytes",type=int,default=256*1024*1024)
    p.add_argument("--start",type=int);p.add_argument("--stop",type=int)
    p.add_argument("--edge-chunk",type=int,default=4096)
    p.add_argument("--device",default="cuda")
    a=p.parse_args();t=time.monotonic()
    source=load(a.source,a.source_sha)
    if source["schema"]!="dashi.cns.lila.transport.v1":raise ValueError("source packet")
    ident=source["identity"];order=source["order"]
    if a.stage=="basis":
        if not a.snapshots or a.rank<24 or a.rank%24 or a.max_snapshot_columns<a.rank:
            raise ValueError("basis input policy")
        entries=json.loads(Path(a.snapshots).read_text())
        xs=[];ps=[];columns=0;total=0;seen=set()
        for item in entries:
            v=load(item["path"],item["sha256"])
            key=(v["split"],v["index"])
            if (v["schema"]!="malecns.teacher.addition.v1" or v["identity"]!=ident
                    or v["split"]!="train" or not v["source_parity"] or key in seen
                    or v["x"] is None or v["phi"] is None):
                raise ValueError("pinned train-only snapshot")
            seen.add(key);x=v["x"];phi=v["phi"]
            if x.shape!=phi.shape or x.shape[0]!=order.numel():raise ValueError("snapshot carrier")
            columns+=x.shape[1];total+=2*x.numel()*x.element_size()
            if columns>a.max_snapshot_columns or total>a.max_basis_input_bytes:
                raise ValueError("basis input budget; choose a smaller declared train bank")
            xs.append(x[order]);ps.append(phi[order])
        if columns<a.rank:raise ValueError("insufficient train snapshots")
        basis=prepare_basis(torch.cat(xs,1).to(a.device),torch.cat(ps,1).to(a.device),a.rank)
        save(a.output,dict(schema="cns.compact.basis.v1",source_sha=a.source_sha,
            snapshot_manifest_sha=sha(a.snapshots),rank=a.rank,basis=basis))
    else:
        if not a.basis or not a.basis_sha:raise ValueError("basis identity")
        packet=load(a.basis,a.basis_sha)
        if packet["schema"]!="cns.compact.basis.v1" or packet["source_sha"]!=a.source_sha:
            raise ValueError("basis source mismatch")
        basis=packet["basis"];count=source["weights"].numel()
        if not a.ports:raise ValueError("bind sensory addresses before compiling intervals")
        ports=json.loads(Path(a.ports).read_text());ports_sha=sha(a.ports)
        if packet.get("anchors_sha") and packet.get("ports_sha")!=ports_sha:
            raise ValueError("anchored basis port identity")
        inv=torch.empty_like(order);inv[order]=torch.arange(order.numel())
        def remap(ids):
            if not ids or len(set(ids))!=len(ids) or any(type(i)is not int or not 0<=i<order.numel() for i in ids):
                raise ValueError("source port address")
            return inv[torch.tensor(ids)].tolist()
        if a.stage=="slab":
            if a.start is None or a.stop is None or not 0<=a.start<a.stop<=count:
                raise ValueError("explicit source interval")
            value=sampled_edge_slab(source["rows"],source["cols"],source["weights"],
                basis,a.start,a.stop,device=a.device,edge_chunk=a.edge_chunk,sensors=remap(ports["sensors"]))
            save(a.output,dict(schema="cns.compact.slab.v1",source_sha=a.source_sha,
                basis_sha=a.basis_sha,ports_sha=ports_sha,start=a.start,stop=a.stop,value=value))
        else:
            if not a.slabs:raise ValueError("cover manifest")
            def contributions():
                for entry in json.loads(Path(a.slabs).read_text()):
                    s=load(entry["path"],entry["sha256"])
                    if s["schema"]!="cns.compact.slab.v1" or s["source_sha"]!=a.source_sha or s["basis_sha"]!=a.basis_sha or s.get("ports_sha")!=ports_sha:
                        raise ValueError("slab identity")
                    yield s["start"],s["stop"],s["value"]
            chart=finish_chart(basis,contributions(),count,remap(ports["sensors"]),
                [remap(g) for g in ports["motors"]],remap(ports["readback"]),device=a.device,sensor_correction=True)
            save(a.output,dict(schema="cns.compact.embodied.v1",source_sha=a.source_sha,
                source=ident,basis_sha=a.basis_sha,slab_manifest_sha=sha(a.slabs),
                ports_sha=sha(a.ports),ports=ports,chart=chart,
                anchors_sha=packet.get("anchors_sha"),anchor_rank=packet.get("anchor_rank",0),
                nonlinear_field=packet.get("nonlinear_field","legacy_forced"),
                source_parity=False,biological_equivalence=False))
    print(json.dumps(dict(stage=a.stage,seconds=time.monotonic()-t)),flush=True)

if __name__=="__main__":main()
