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
    q=compile_registered(m,graph,pop.numpy(),s.get("max_rounds",32),progress)
    q.update(model_sha=s["model"]["sha256"],graph_sha=m["graph"]["sha256"],
        population_sha=s["population"]["sha256"],neuron_order_sha=s["neuron_order"]["sha256"],
        population_receipt_sha=s["population_receipt"]["sha256"],manifest_sha=a.manifest_sha,
        seconds=time.monotonic()-started)
    save(str(a.output),q)
    print(json.dumps(dict(classes=q["classes"],source_nodes=q["source_nodes"],source_edges=q["source_edges"],
        quotient_nodes=len(q["multiplicity"]),quotient_edges=len(q["weights"]),seconds=q["seconds"],
        floating_point_certified=False)),flush=True)
if __name__=="__main__":main()
