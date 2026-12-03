"""Compile actual MaleCNS anatomical CSR using existing loader, then run
bounded, immutable timed event shards. CPU graph preparation only; native
ROCm event engine, no CPU fallback. All path refs {path,sha256}.
One source revision (model manifest hash) across body episodes.
"""
import argparse,json,math,time
from pathlib import Path
import torch
from dashi.io.malecns_loader import load_malecns_graph
from dashi.analysis.malecns_spike_source import SpikeSource
from dashi.analysis.malecns_conductance_shadow import ConductanceShadow, ConductanceReference
from scripts.run_malecns_e8_teacher import sha,save

def pin(base,r):
    p=(base/r["path"]).resolve()
    if sha(p)!=r["sha256"]:raise ValueError("pinned source bytes")
    return p

def read(base,r):return json.loads(pin(base,r).read_bytes())

def compile_graph(s,base,out):
    if s["schema"]!="malecns.anatomical-spike-graph.v1" or not s.get("release") or s.get("sign_policy")!="existing_coarse_transmitter_sign":
        raise ValueError("explicit anatomical source and sign model")
    g=load_malecns_graph(pin(base,s["weights"]),neurotransmitters_path=pin(base,s["transmitters"]),
                         signed_by_transmitter=True,min_weight=s["min_weight"])
    a=g.carrier.tocsr();a.sort_indices()
    if not a.nnz or len(g.idx_to_id)!=s["expected_nodes"] or a.nnz!=s["expected_edges"]:
        raise ValueError("registered anatomical extent")
    save(out,dict(schema="malecns.spike-csr.v1",source=s,ids=g.idx_to_id,
        ptr=torch.from_numpy(a.indptr.astype("int64")),dst=torch.from_numpy(a.indices.astype("int64")),
        counts=torch.from_numpy(a.data.copy()),orientation="pre_post",biological_equivalence=False))

def gpu():
    if not torch.cuda.is_available() or not torch.version.hip:raise RuntimeError("native ROCm required")
    p=torch.cuda.get_device_properties(0)
    if not str(getattr(p,"gcnArchName","")).split(":")[0]=="gfx803":raise RuntimeError("registered gfx803 required")
    return torch.device("cuda:0")

def engine(model,base,device):
    if model["schema"]!="malecns.spike-model.v1" or not all(model.get(k) for k in ("parameter_provenance","port_provenance","port_revision","clock_revision")):
        raise ValueError("registered model and engineered ports")
    q=torch.load(pin(base,model["graph"]),map_location="cpu",weights_only=True,mmap=True)
    if q["schema"]!="malecns.spike-csr.v1" or q["orientation"]!="pre_post":raise ValueError("anatomical carrier")
    if not math.isfinite(model["synapse_mv"]) or model["synapse_mv"]<=0:raise ValueError("synapse scale")
    w=q["counts"].to(device)*model["synapse_mv"]
    e=SpikeSource(q["ptr"].to(device),q["dst"].to(device),w,**model["lif"])
    ids=q["ids"];lookup={v:i for i,v in enumerate(ids)}
    if len(lookup)!=e.n:raise ValueError("neuron identity")
    ports=model["ports"];sensor_dim=model["sensor_dim"]
    if type(sensor_dim)is not int or sensor_dim<1 or not ports:raise ValueError("explicit sensory port")
    addresses=[];features=[];gains=[]
    for p in ports:
        if p["neuron_id"] not in lookup or type(p["feature"])is not int or not 0<=p["feature"]<sensor_dim or not math.isfinite(p["gain_mv"]):
            raise ValueError("attributed local drive")
        addresses.append(lookup[p["neuron_id"]]);features.append(p["feature"]);gains.append(p["gain_mv"])
    return e,torch.tensor(addresses,device=device),torch.tensor(features,device=device),w.new_tensor(gains),ids

def run(s,base,manifest_sha,out,parent,parent_sha,max_ticks,soft):
    started=time.monotonic()
    if s["schema"]!="malecns.timed-spike-run.v1" or not 1<=max_ticks<=10000 or not 0<soft<=85:
        raise ValueError("bounded episode shard")
    mp=pin(base,s["model"]);model=json.loads(mp.read_bytes());device=gpu()
    e,addr,feat,gain,ids=engine(model,mp.parent,device)
    if "conductance_shadow" in model and "conductance_reference" in model:
        raise ValueError("one registered physical model lane")
    mode="current";shadow=None
    if "conductance_shadow" in model:
        mode="shadow";shadow=ConductanceShadow(e,**model["conductance_shadow"])
    elif "conductance_reference" in model:
        mode="reference";shadow=ConductanceReference(e,**model["conductance_reference"],
            **{k:model["lif"][k] for k in ("dt","tau_m","tau_s")})
    bank=read(base,s["word"]);episodes=[v for v in bank if v["id"]==s["episode_id"]]
    if len(episodes)!=1:raise ValueError("unique timed word")
    ep=episodes[0];r=ep["records"]
    if not 3<=len(r)<=256:raise ValueError("bounded timed body word")
    dt=model["lif"]["dt"];ticks=[v["tick"] for v in r]
    if ticks[0]!=0 or any(type(v["tick"])is not int or type(v["next_tick"])is not int
            or v["phase"]!="post_observation_pre_action" or v["tick_seconds"]!=dt
            or v["episode_id"]!=ep["id"] or v["split"]!=ep["split"] or v["step"]!=i
            or v["next_tick"]<=v["tick"] or len(v["observation"])!=model["sensor_dim"]
            or any(not math.isfinite(x) or abs(x)>1 for x in v["observation"])
            or (i and (r[i-1]["terminal"] or r[i-1]["next_tick"]!=v["tick"] or r[i-1]["next_observation"]!=v["observation"]))
            for i,v in enumerate(r)):raise ValueError("exact physics clock and causal observations")
    # No event emitted after the last predicting boundary is needed.
    final=ticks[-1];state=(shadow or e).reset();prior=None
    if (parent is None)!=(parent_sha is None):raise ValueError("parent identity")
    if parent is not None:
        if sha(parent)!=parent_sha:raise ValueError("parent bytes")
        q=torch.load(parent,map_location="cpu",weights_only=True)
        if q["schema"]!="malecns.spike-shard.v1" or q["manifest_sha"]!=manifest_sha or q["end"]>=final or q.get("refinement_required") is not None:
            raise ValueError("same unfinished episode")
        state={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in q["state"].items()}
        if state["tick"]!=q["end"] or not 0<=state["tick"]<final:raise ValueError("carried boundary")
        if ("q" in state)!=bool(shadow) or ("error" in state)!=bool(shadow) or q.get("physical_model","current")!=mode:
            raise ValueError("same physical refinement state")
        prior=parent_sha
    begin=state["tick"];end=min(final,begin+max_ticks);ts=[];ns=[];work=0;events=0
    j=0;drive=e.w.new_zeros(e.n);old=-1;refusal=None;ambiguous=None;max_bound=0.;max_shunt=0.
    while state["tick"]<end:
        if time.monotonic()-started>=soft:break
        t=state["tick"]
        while j+1<len(ticks) and ticks[j+1]<=t:j+=1
        if j!=old:
            obs=e.w.new_tensor(r[j]["observation"]);drive.zero_();drive.index_add_(0,addr,gain*obs[feat]);old=j
        if shadow is None:
            fired,n=e.step(state,drive);work+=n
        else:
            nxt,fired,receipt=shadow.step(state,drive)
            work+=receipt["edge_actions"]
            max_bound=max(max_bound,receipt["max_error_mv"]);max_shunt=max(max_shunt,receipt["max_shunt"])
            if nxt is None:
                refusal=receipt;ambiguous=fired.cpu();break
            state=nxt
        if fired.numel():
            events+=fired.numel()
            if events>2_000_000:raise ValueError("spike shard event budget")
            ts.append(torch.full((fired.numel(),),state["tick"],dtype=torch.long));ns.append(fired.cpu())
        if (state["tick"]-begin)%100==0:
            elapsed=max(time.monotonic()-started,1e-9)
            print(json.dumps(dict(tick=state["tick"],total=final,rate=(state["tick"]-begin)/elapsed,
                eta_seconds=(final-state["tick"])*elapsed/(state["tick"]-begin),edge_actions=work)),flush=True)
    if state["tick"]==begin and refusal is None:raise TimeoutError("no progress before deadline")
    torch.cuda.synchronize()
    save(out,dict(schema="malecns.spike-shard.v1",manifest_sha=manifest_sha,parent_sha=prior,
        model_sha=s["model"]["sha256"],word_sha=s["word"]["sha256"],episode_id=ep["id"],
        begin=begin,end=state["tick"],final=final,state={k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in state.items()},
        ticks=torch.cat(ts) if ts else torch.empty(0,dtype=torch.long),
        neurons=torch.cat(ns) if ns else torch.empty(0,dtype=torch.long),
        node_count=len(ids),edge_actions=work,seconds=time.monotonic()-started,
        peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
        signal_kind="simulated_spikes",physical_model=mode,conductance_shadow=mode=="shadow",
        refinement_required=refusal,ambiguous_neurons=ambiguous,max_shadow_bound_mv=max_bound,
        max_shadow_shunt=max_shunt,floating_point_certified=False))

def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("compile","run"))
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--manifest-sha",required=True)
    p.add_argument("--output",required=True);p.add_argument("--parent",type=Path);p.add_argument("--parent-sha")
    p.add_argument("--max-ticks",type=int,default=100);p.add_argument("--soft-seconds",type=float,default=65.)
    a=p.parse_args()
    if sha(a.manifest)!=a.manifest_sha:raise ValueError("manifest bytes")
    s=json.loads(a.manifest.read_bytes())
    if a.stage=="compile":compile_graph(s,a.manifest.parent,a.output)
    else:run(s,a.manifest.parent,a.manifest_sha,a.output,a.parent,a.parent_sha,a.max_ticks,a.soft_seconds)
if __name__=="__main__":main()
