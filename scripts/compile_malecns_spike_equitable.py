"""Register a source-bound equitable partition; never infer source symmetry
from population labels. One-time sparse CPU preparation, native execution
separately. A capped unsuccessful compile publishes nothing.
"""
import argparse,json,time
from pathlib import Path
import torch
from scripts.run_malecns_spike_source import pin
from scripts.run_malecns_e8_teacher import sha,save
from dashi.analysis.malecns_spike_equitable import compile_registered

def main():
    p=argparse.ArgumentParser()
    for k in ("manifest","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--manifest-sha",required=True);a=p.parse_args()
    started=time.monotonic()
    if sha(a.manifest)!=a.manifest_sha:raise ValueError("manifest identity")
    s=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if s["schema"]!="malecns.spike-equitable-compile.v1":raise ValueError("registered partition")
    mp=pin(base,s["model"]);m=json.loads(mp.read_bytes())
    graph=torch.load(pin(mp.parent,m["graph"]),map_location="cpu",weights_only=True,mmap=True)
    order=json.loads(pin(base,s["neuron_order"]).read_bytes())
    pop=torch.load(pin(base,s["population"]),map_location="cpu",weights_only=True)
    receipt=json.loads(pin(base,s["population_receipt"]).read_bytes())
    if (graph["ids"]!=order or pop.dtype!=torch.long or pop.shape!=(len(order),)
            or receipt["schema"]!="malecns.spike-population.receipt.v1"
            or receipt["graph_sha"]!=m["graph"]["sha256"]
            or receipt["order_sha"]!=s["neuron_order"]["sha256"]
            or receipt["population_sha"]!=s["population"]["sha256"]):
        raise ValueError("same registered source and population")
    def progress(rounds,classes):
        print(json.dumps(dict(round=rounds,classes=classes,source_nodes=len(order),seconds=time.monotonic()-started)),flush=True)
    q=compile_registered(m,graph,pop.numpy(),s.get("max_rounds",32),progress,cut_depth=s.get("cut_depth"))
    if s.get("cut_depth") is not None:
        if "conductance_shadow" in m or "conductance_reference" in m:raise ValueError("current-only approximate lane")
        from dashi.analysis.malecns_spike_defect_cut import pack_rows
        q["center_packet"]=pack_rows(q["ptr"],q["dst"],q["weights"])
        q["defect_packet"]=pack_rows(q["defect_ptr"],q["defect_dst"],q["defect_weights"])
        q["cut_depth"]=s["cut_depth"]
    q.update(model_sha=s["model"]["sha256"],graph_sha=m["graph"]["sha256"],
        population_sha=s["population"]["sha256"],neuron_order_sha=s["neuron_order"]["sha256"],
        population_receipt_sha=s["population_receipt"]["sha256"],manifest_sha=a.manifest_sha,
        seconds=time.monotonic()-started)
    save(str(a.output),q)
    print(json.dumps(dict(classes=q["classes"],source_nodes=q["source_nodes"],source_edges=q["source_edges"],
        quotient_nodes=len(q["multiplicity"]),quotient_edges=len(q["weights"]),seconds=q["seconds"],
        floating_point_certified=False,stable=q["stable"],
        hot_operator_bytes=sum(q[k]["bytes_after"] for k in ("center_packet","defect_packet")) if "center_packet" in q else None,
        defect_edges=len(q["defect_weights"]) if "defect_weights" in q else 0)),flush=True)
if __name__=="__main__":main()
