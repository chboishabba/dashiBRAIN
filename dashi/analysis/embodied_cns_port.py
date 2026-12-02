"""Actual source-bound MaleCNS GeneratorMemory sensor/action interface.

Johl Brown embodied reciprocal learning proposal; Cho/Kang/Kim source teacher;
DASHI adapter. The fixed external feature and motor/token maps are declared
engineering assistance, not biological sensory or motor equivalence.
"""
import torch
from .embodied_proof_world import digest
from .malecns_spectral_generators import GeneratorMemory

ACTIONS=("left","right","up","down","look","wait")
FEATURES=("x","y","visible","dx","dy","left_possible","right_possible",
          "up_possible","down_possible","barrier_count","red","blue","green",
          "prior_rejected","prior_ambiguous")

def features(view):
    if view.get("modality")!="abstract_sensor":raise ValueError("declared sensor view")
    x,y=view["position"];offset=view["relative_target"];b=set(tuple(p) for p in view["barrier_candidates"])
    fb=view.get("previous_check",{}).get("decision")
    return (float(x),float(y),float(offset is not None),
        0. if offset is None else float(offset[0]),0. if offset is None else float(offset[1]),
        float((x-1,y) in b),float((x+1,y) in b),float((x,y+1) in b),float((x,y-1) in b),
        float(len(b)),*(float(view["target_color"]==s) for s in ("red","blue","green")),
        float(fb=="reject"),float(fb=="abstain"))

class CnsWorldPort:
    def __init__(self,memory,sensors,*,source_identity,scale=1.):
        if not isinstance(memory,GeneratorMemory) or len(sensors)!=len(FEATURES) or memory.ports.shape[0]!=len(ACTIONS):
            raise ValueError("source generator/action port")
        if any(type(i)!=int or not 0<=i<memory.n for i in sensors) or len(set(sensors))!=len(sensors):
            raise ValueError("explicit disjoint chart sensor addresses")
        if not torch.isfinite(torch.tensor(scale)) or scale<=0:raise ValueError("sensor scale")
        self.memory=memory;self.sensors=tuple(sensors);self.scale=float(scale)
        self.source_identity=source_identity;self.last=None
    @property
    def identity(self):
        return digest(dict(source=self.source_identity,version=self.memory.version,
                           sensors=self.sensors,scale=self.scale,actions=ACTIONS))
    def drive(self,views):
        w=self.memory.gen;d=w.new_zeros((self.memory.n,len(views)))
        d[list(self.sensors)]=w.new_tensor([features(v) for v in views]).T*self.scale
        return d
    @torch.no_grad()
    def propose(self,view):
        out,ids,key=self.memory.run(self.drive([view]),return_key=True)
        if not torch.isfinite(out).all():raise ValueError("nonfinite proposal")
        a=ACTIONS[int(out[:,0].argmax())]
        self.last=(digest(view),key[0].cpu().clone(),ids.cpu().clone(),self.identity)
        return a,a
    def key(self,view):
        if self.last is None or self.last[0]!=digest(view) or self.last[3]!=self.identity:
            raise ValueError("key revision")
        return self.last[1].clone()
    def learn_action(self,records,lr,*,expected_version):
        """Train-only action labels from declared demonstrator/checker.
        No assertion that an admitted action is uniquely optimal.
        Caller must retain demonstrator provenance and family split manifest.
        """
        if not records or any(r["split"]!="train" or r["action"] not in ACTIONS or not r.get("demonstrator_ref") for r in records):
            raise ValueError("train-only attributed demonstration")
        views=[r["view"] for r in records]
        d=self.drive(views)
        target=torch.tensor([ACTIONS.index(r["action"]) for r in records],device=d.device)
        rec=self.memory.learn(d,target,lr,expected_version=expected_version,
            loss_fn=lambda y,t:torch.nn.functional.cross_entropy(y.T,t))
        self.last=None
        return rec

def build_source_memory(rows,cols,w,n,sensors,motors,*,source_identity,steps,readout_steps,alpha,slack,group="c3xc3",budget=0.):
    """Rows/cols and addresses in original pinned graph order.
    Caller binds checkpoint and explicit source index mapping. No hidden
    target/readout oracle; motor outputs are new task ports, not original
    arithmetic logits. Original source graph/checkpoint remains comparator.
    """
    if len(motors)!=len(ACTIONS) or any(not m or any(type(i)!=int or not 0<=i<n for i in m) for m in motors):
        raise ValueError("six declared motor readout groups")
    if not torch.isfinite(torch.tensor(slack)) or slack<0:raise ValueError("weight envelope")
    ports=w.new_zeros((len(ACTIONS),n))
    for i,m in enumerate(motors):
        if len(set(m))!=len(m):raise ValueError("duplicate motor address")
        ports[i,list(m)]=1/len(m)
    policy=dict(source=source_identity,sensors=list(sensors),motors=[list(m) for m in motors],group=group,budget=budget,slack=slack)
    c=GeneratorMemory(rows,cols,w,n,ports,w.abs()+slack,steps=steps,readout_steps=readout_steps,
                     alpha=alpha,group=group,budget=budget,identity=policy)
    return CnsWorldPort(c,sensors,source_identity=policy)
