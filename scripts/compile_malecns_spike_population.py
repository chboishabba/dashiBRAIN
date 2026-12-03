"""Compile a source-order population chart from actual MaleCNS metadata.
Use explicit annotation columns, no label fitting or neural activity.
Unannotated cells excluded (-1), not silently identified with another
population. This is an anatomical grouping, not functional admission.
"""
import argparse,json,os
from pathlib import Path
import numpy as np
import torch
from dashi.io.malecns_loader import _aligned_annotations
from scripts.run_malecns_e8_teacher import sha,save
from scripts.run_malecns_spike_source import pin

def publish(p,obj):
    tmp=p.with_name(p.name+".partial")
    with tmp.open("x") as f:
        json.dump(obj,f,allow_nan=False,indent=2);f.flush();os.fsync(f.fileno())
    os.link(tmp,p);tmp.unlink()

def main():
    p=argparse.ArgumentParser()
    for k in ("manifest","order","population","receipt"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--manifest-sha",required=True);a=p.parse_args()
    if sha(a.manifest)!=a.manifest_sha:raise ValueError("manifest bytes")
    s=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if s["schema"]!="malecns.spike-population.v1" or not s["columns"] or len(set(s["columns"]))!=len(s["columns"]) or not 1<=s["max_groups"]<=2048:
        raise ValueError("registered annotation chart")
    q=torch.load(pin(base,s["graph"]),map_location="cpu",weights_only=True,mmap=True)
    if q["schema"]!="malecns.spike-csr.v1":raise ValueError("actual anatomical graph")
    ids=q["ids"];del q
    metadata,_=_aligned_annotations(np.asarray(ids),pin(base,s["annotations"]))
    if any(k not in metadata for k in s["columns"]):raise ValueError("actual named annotation columns")
    words=list(zip(*(metadata[k].tolist() for k in s["columns"])))
    names=sorted({w for w in words if all(w)})
    if not 1<=len(names)<=s["max_groups"]:raise ValueError("population rank; use coarser declared columns")
    lookup={k:i for i,k in enumerate(names)};pop=torch.tensor([lookup.get(w,-1) for w in words],dtype=torch.long)
    if len({a.order,a.population,a.receipt})!=3 or any(p.exists() for p in (a.order,a.population,a.receipt)):
        raise ValueError("exclusive chart outputs")
    publish(a.order,ids);save(a.population,pop)
    publish(a.receipt,dict(schema="malecns.spike-population.receipt.v1",manifest_sha=a.manifest_sha,
        graph_sha=s["graph"]["sha256"],annotation_sha=s["annotations"]["sha256"],columns=s["columns"],
        groups=[dict(id=i,label=list(w),neurons=int((pop==i).sum())) for i,w in enumerate(names)],
        excluded=int((pop<0).sum()),order_sha=sha(a.order),population_sha=sha(a.population),
        functional_equivalence=False))
if __name__=="__main__":main()
