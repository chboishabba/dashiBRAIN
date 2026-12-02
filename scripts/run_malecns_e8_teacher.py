"""Staged first MaleCNS teacher -> E8 recurrent chart reproduction.

Install pinned upstream code in environment. Capture one source example per
invocation; fit only train packets; score frozen chart on validation/test.
No synthetic stand-in for absent checkpoint/data. GPU default, CPU allowed
only when explicitly selected for a reference run. 90s external deadline
per invocation; completed packet never overwritten.
"""
import argparse,hashlib,inspect,json,os,time
from pathlib import Path
import numpy as np
import torch
from dashi.analysis.malecns_e8_teacher import fit_chart,rollout

UPSTREAM="68eb83160a5f5bd5c148d0fe8a58c36ef1425d7f"
GRAPH="e906f5f47da85b625c3941a411882d507ff7383c98097ac07819a83ee998266a"

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
    return h.hexdigest()

def blob(module,want):
    b=Path(inspect.getfile(module)).read_bytes()
    if hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()!=want:
        raise ValueError("upstream source mismatch: "+module.__name__)

def load_teacher(a):
    from flystudy import model,sparse_ops,dataset,train
    for mod,expected in ((model,"9123ddcd9273fc43cb7ae4f3fa5835afc6ca28ac"),
                         (sparse_ops,"ac35db3057745468f1352ea726df3d3cd645f1b7"),
                         (dataset,"64ca8b0b808844a80f052e88647444437d55e1ae"),
                         (train,"f5924d6de9c8c2e3ee8e6c62c0800d1f05d3d94e")):blob(mod,expected)
    graph=Path(a.graph)/"graph.npz"
    if sha(graph)!=GRAPH:raise ValueError("not the pinned anatomical graph")
    if sha(a.checkpoint)!=a.checkpoint_sha:raise ValueError("checkpoint hash")
    cp=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    if cp["graph_sha256"]!=GRAPH or cp["config"]["dataset_sha256"]!=sha(a.dataset):
        raise ValueError("checkpoint graph/dataset correspondence")
    cfg=cp["config"]
    if not isinstance(cp.get("epoch"),int) or "validationLoss" not in cp:
        raise ValueError("selected validation checkpoint required")
    with np.load(graph,allow_pickle=False) as f:
        arrays={k:f[k] for k in ("rows","cols","counts","body_ids")}
    m,_=train._model_from_graph(arrays,cfg)
    if m.n_nodes!=166700 or m.theta.numel()!=25582938:raise ValueError("teacher extent")
    with torch.no_grad():m.theta.copy_(cp["theta"])
    ident=dict(upstream=UPSTREAM,graph=GRAPH,checkpoint=a.checkpoint_sha,dataset=sha(a.dataset),
               epoch=cp["epoch"],steps=m.steps,readout_steps=m.readout_steps,alpha=m.alpha,temperature=m.temperature)
    return m.to(a.device).eval(),ident,dataset,sparse_ops

def save(path,packet):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise FileExistsError(p)
    tmp=p.with_name(p.name+".tmp."+str(os.getpid()))
    try:
        torch.save(packet,tmp)
        with tmp.open("rb") as f:os.fsync(f.fileno())
        os.link(tmp,p)
    finally:
        tmp.unlink(missing_ok=True)
    print(json.dumps(dict(output=str(p),sha256=sha(p)),allow_nan=False),flush=True)

@torch.no_grad()
def capture(a):
    start=time.monotonic();m,ident,dataset,sparse_ops=load_teacher(a)
    rows=dataset.ArithmeticDataset.from_json(a.dataset,a.split).by_operation["+"]
    if not 0<=a.index<len(rows):raise ValueError("source index")
    row=rows[a.index];e,y=dataset.ArithmeticDataset.arrays([row])
    encoded=torch.as_tensor(e,device=a.device,dtype=m.theta.dtype)
    drive=m._drive(encoded);x=torch.zeros_like(drive)
    w=m.theta*m.edge_scale;xs=[];ps=[];outs=[]
    for t in range(m.steps):
        phi=torch.tanh(drive+sparse_ops.edge_index_mm(w,m.rows,m.cols,x,n_nodes=m.n_nodes,chunk_size=m.chunk_size))
        x=(1-m.alpha)*x+m.alpha*phi
        if a.split=="train" and (t%a.stride==0 or t==m.steps-1):
            xs.append(x.cpu());ps.append(phi.cpu())
        if t>=m.steps-m.readout_steps:outs.append(m._readout(x))
        elapsed=time.monotonic()-start
        print(json.dumps(dict(stage="capture",step=t+1,total=m.steps,rate=(t+1)/max(elapsed,1e-9),
                              eta=elapsed*(m.steps-t-1)/(t+1))),flush=True)
    logits=torch.stack(outs).mean(0)/m.temperature
    # Independent original forward comparison, can be charged separately.
    orig,trace=m(encoded)
    torch.testing.assert_close(logits,orig,atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(x,trace["final_state"],atol=1e-6,rtol=1e-6)
    save(a.output,dict(schema="malecns.teacher.addition.v1",identity=ident,split=a.split,index=a.index,
        expression=f'{row["a"]} + {row["b"]} =',group=sorted([int(row["a"]),int(row["b"])]),
        encoded=encoded.cpu(),target=int(y[0]),source_logits=orig.cpu(),source_key=x.cpu(),
        x=torch.cat(xs,1) if xs else None,phi=torch.cat(ps,1) if ps else None,
        source_parity=True,source_seconds=time.monotonic()-start))

def packets(manifest):
    """Explicit immutable packet list with exact expected hashes."""
    records=json.loads(Path(manifest).read_text())
    if not isinstance(records,list) or not records:raise ValueError("nonempty packet manifest")
    seen=set()
    for item in records:
        path=item["path"]
        if sha(path)!=item["sha256"]:raise ValueError("packet bytes changed")
        p=torch.load(path,map_location="cpu",weights_only=True)
        key=(p["split"],p["index"])
        if p["schema"]!="malecns.teacher.addition.v1" or not p["source_parity"] or key in seen:raise ValueError("packet identity")
        seen.add(key);yield p

@torch.no_grad()
def fit(a):
    m,ident,_,_=load_teacher(a)
    xs=[];ps=[];groups=[]
    for p in packets(a.manifest):
        if p["identity"]!=ident or p["split"]!="train" or p["x"] is None:raise ValueError("train-only source")
        xs.append(p["x"]);ps.append(p["phi"]);groups.append(p["group"])
    x=torch.cat(xs,1).to(a.device);phi=torch.cat(ps,1).to(a.device)
    chart=fit_chart(x,phi,m.rows,m.cols,m.theta*m.edge_scale,m.input_nodes,m.output_nodes,
                    rank=a.rank,amplitude=m.input_amplitude,scale=a.scale)
    save(a.output,dict(schema="malecns.e8.addition.v1",identity=ident,fit_manifest_sha=sha(a.manifest),
         fit_groups=groups,chart={k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in chart.items()}))

@torch.no_grad()
def score(a):
    if sha(a.chart)!=a.chart_sha:raise ValueError("chart bytes")
    c=torch.load(a.chart,map_location="cpu",weights_only=True)
    if c["schema"]!="malecns.e8.addition.v1":raise ValueError("chart schema")
    ident=c["identity"];chart={k:v.to(a.device) if isinstance(v,torch.Tensor) and k not in ("Q","sites") else v
                              for k,v in c["chart"].items()}
    counts=dict(n=0,teacher_correct=0,continuous_correct=0,e8_correct=0,continuous_agree=0,e8_agree=0)
    keys=[];start=time.monotonic();fit_groups={tuple(v) for v in c["fit_groups"]}
    for p in packets(a.manifest):
        if p["identity"]!=ident or p["split"]!=a.split or (a.split!="train" and tuple(p["group"]) in fit_groups):
            raise ValueError("source mismatch/leakage")
        args=dict(steps=ident["steps"],readout_steps=ident["readout_steps"],alpha=ident["alpha"],temperature=ident["temperature"])
        e=p["encoded"].to(a.device)
        y,z=rollout(chart,e,**args);q,zq=rollout(chart,e,quantize=True,**args)
        t=p["target"];s=int(p["source_logits"].argmax());u=int(y.argmax());v=int(q.argmax())
        counts["n"]+=1;counts["teacher_correct"]+=int(s==t);counts["continuous_correct"]+=int(u==t)
        counts["e8_correct"]+=int(v==t);counts["continuous_agree"]+=int(u==s);counts["e8_agree"]+=int(v==s)
        # No answer in prefix; paired actual source/reduced keys for later transfer.
        keys.append(dict(index=p["index"],group=p["group"],split=p["split"],prefix=p["expression"],answer=str(t),
                         teacher_correct=s==t,continuous_correct=u==t,e8_correct=v==t,source_key=p["source_key"].T,continuous_key=z.T.cpu(),e8_key=zq.T.cpu(),
                         source_logits=p["source_logits"],continuous_logits=y.cpu(),e8_logits=q.cpu()))
        elapsed=time.monotonic()-start
        print(json.dumps(dict(stage="score",examples=counts["n"],rate=counts["n"]/max(elapsed,1e-9))),flush=True)
    compact=sum(chart[k].numel()*chart[k].element_size() for k in ("M","C","B","R"))
    save(a.output,dict(schema="malecns.e8.addition.score.v1",identity=ident,chart_sha=a.chart_sha,
         manifest_sha=sha(a.manifest),counts=counts,compact_tensor_bytes=compact,elapsed_seconds=time.monotonic()-start,
         records=keys,biological_memory_claim=False))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("capture","fit","score","train-keys"))
    p.add_argument("--device",default="cuda")
    for k in ("graph","dataset","checkpoint","checkpoint-sha","manifest","chart","chart-sha"):p.add_argument("--"+k)
    p.add_argument("--output",required=True);p.add_argument("--split",choices=("train","validation","test"),default="train")
    p.add_argument("--index",type=int,default=0);p.add_argument("--stride",type=int,default=8)
    p.add_argument("--rank",type=int,default=8);p.add_argument("--scale",type=float,default=.05)
    a=p.parse_args()
    if a.stride<1 or a.rank<8 or a.rank%8 or not np.isfinite(a.scale) or a.scale<=0:raise ValueError("explicit chart policy")
    if torch.device(a.device).type=="cuda" and not torch.cuda.is_available():raise RuntimeError("native device unavailable")
    if a.action=="score" and a.split=="train":raise ValueError("use train-keys for fit-only transfer export")
    if a.action=="train-keys" and a.split!="train":raise ValueError("train-only transfer export")
    {"capture":capture,"fit":fit,"score":score,"train-keys":score}[a.action](a)
if __name__=="__main__":main()
