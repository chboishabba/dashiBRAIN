"""Bounded actual CNS + LILA paired rollout on declared shared-world fixture.
Requires original checkpoints and a locally installed LeechTransformer source
on PYTHONPATH. No mock agents or hidden-state oracle in learner inputs.
"""
import argparse,json,time
from pathlib import Path
import torch
from run_malecns_e8_teacher import load_teacher,save
from dashi.analysis.embodied_proof_world import Scene,Arena,run_paired
from dashi.analysis.embodied_cns_port import build_source_memory
from scripts.x369_embodied_world_port import LilaWorldPort

def main():
    p=argparse.ArgumentParser()
    for k in ("graph","dataset","checkpoint","checkpoint-sha","manifest","output"):p.add_argument("--"+k,required=True)
    p.add_argument("--device",default="cuda")
    a=p.parse_args();start=time.monotonic()
    path=Path(a.manifest);s=json.loads(path.read_text())
    if s["schema"]!="malecns.lila.embodied.v1" or s["split"] not in ("train","validation","test"):
        raise ValueError("registered paired experiment")
    m,identity,_,_=load_teacher(a)
    c=build_source_memory(m.rows.long(),m.cols.long(),(m.theta*m.edge_scale).detach(),m.n_nodes,s["sensors"],s["motors"],
        source_identity=identity,steps=m.steps,readout_steps=m.readout_steps,alpha=m.alpha,
        slack=s["slack"],group=s["group"],budget=s["budget"])
    # One explicitly registered scene; runner never chooses hidden barrier
    # from evaluation outcomes. Heldout split isolation is external manifest.
    raw=s["scene"];scene=Scene(raw["episode"],raw["width"],raw["height"],tuple(raw["start"]),tuple(raw["target"]),
        raw["color"],tuple(map(tuple,raw["barrier_options"])),tuple(raw["barrier"]),raw["family"])
    l=LilaWorldPort(s["lila"],path.parent,layer=s["layer"],max_tokens=s["max_tokens"])
    print(json.dumps(dict(stage="loaded",seconds=time.monotonic()-start)),flush=True)
    with torch.no_grad():
        rows=run_paired(Arena(scene),c,l,driver=s["driver"],max_steps=s["max_steps"],native_argv=s.get("native_argv"))
    save(a.output,dict(schema="malecns.lila.embodied.rollout.v1",manifest=s,
        fly_identity=c.identity,lila_identity=l.identity,records=rows,
        elapsed_seconds=time.monotonic()-start,task_acceptance=False,biological_memory_claim=False))
if __name__=="__main__":main()
