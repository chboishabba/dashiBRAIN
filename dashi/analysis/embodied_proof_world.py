"""Finite shared-world fixture and proof-side-stream loop.

Johl Brown: reciprocal embodied co-learning and proof sidestream.
DASHI: finite instantiation of PredicateNormalWorldModelCore, Animalexic
and ConsumerFamilyRefinementKernelExact. No new SLR semantics here:
external knowledge requests go to native Rust ingress; candidates do not
authorize actions. No empirical fly/controller or language claim.
"""
from dataclasses import dataclass, asdict
from enum import Enum
from hashlib import sha256
import json
import subprocess
from typing import Protocol
from .animalexic_governance import Decision, GovernedCandidate


def digest(v):
    return sha256(json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


class Action(str,Enum):
    LEFT="left"
    RIGHT="right"
    UP="up"
    DOWN="down"
    LOOK="look"
    WAIT="wait"


@dataclass(frozen=True)
class Scene:
    episode: str
    width: int
    height: int
    start: tuple[int,int]
    target: tuple[int,int]
    color: str
    barrier_options: tuple[tuple[int,int],...]
    barrier: tuple[int,int]
    family: str

    def __post_init__(self):
        if self.width<2 or self.height<2 or not self.episode or not self.family or not self.color:
            raise ValueError("scene")
        pts=(self.start,self.target,*self.barrier_options)
        if any(len(p)!=2 or not (0<=p[0]<self.width and 0<=p[1]<self.height) for p in pts):
            raise ValueError("bounds")
        if self.barrier not in self.barrier_options or self.start==self.target or self.start in self.barrier_options or self.target in self.barrier_options:
            raise ValueError("scene support")


@dataclass(frozen=True)
class Observation:
    episode: str
    tick: int
    position: tuple[int,int]
    width: int
    height: int
    possible_barriers: tuple[tuple[int,int],...]
    target_color: str
    target_offset: tuple[int,int]|None
    family: str

    @property
    def revision(self):
        return digest(asdict(self))


@dataclass(frozen=True)
class Proposal:
    actor: str
    action: Action
    observation_revision: str
    intention: str


@dataclass(frozen=True)
class Check:
    proposal: Proposal
    decision: Decision
    counterexamples: tuple[tuple[int,int],...]
    compatible_count: int
    reason: str


def destination(o,a):
    dx,dy={Action.LEFT:(-1,0),Action.RIGHT:(1,0),Action.UP:(0,1),Action.DOWN:(0,-1),Action.LOOK:(0,0),Action.WAIT:(0,0)}[a]
    return o.position[0]+dx,o.position[1]+dy


def check(o,p):
    """Universal check over registered finite compatible barrier worlds.
    No hidden-state oracle and no vacuous approval for empty belief support.
    This checks simulator geometry only, not real-world law/physics.
    """
    if p.observation_revision!=o.revision:
        return Check(p,Decision.ABSTAIN,(),len(o.possible_barriers),"stale observation")
    if not o.possible_barriers:
        return Check(p,Decision.ABSTAIN,(),0,"empty compatible set")
    xy=destination(o,p.action)
    if not (0<=xy[0]<o.width and 0<=xy[1]<o.height):
        return Check(p,Decision.REJECT,tuple(o.possible_barriers),len(o.possible_barriers),"outside arena")
    bad=tuple(b for b in o.possible_barriers if b==xy)
    if bad:
        return Check(p,Decision.ABSTAIN if len(bad)<len(o.possible_barriers) else Decision.REJECT,bad,len(o.possible_barriers),"barrier discriminator")
    return Check(p,Decision.PROMOTED,(),len(o.possible_barriers),"finite geometry check")


class Arena:
    def __init__(self,scene):
        self.scene=scene;self.pos=scene.start;self.tick=0;self.known=False;self.history=[]
    def observe(self):
        s=self.scene
        # Target visibility is independent of the true barrier until sensed.
        offset=(s.target[0]-self.pos[0],s.target[1]-self.pos[1])
        return Observation(s.episode,self.tick,self.pos,s.width,s.height,
            (s.barrier,) if self.known else s.barrier_options,s.color,
            offset if abs(offset[0])+abs(offset[1])<=2 else None,s.family)
    def views(self):
        o=self.observe()
        # Independently rendered symbolic sensor and token views of same event.
        # No target coordinates when hidden, no true barrier unless acquired.
        common=dict(event_ref=f"{o.episode}:{o.tick}",revision=o.revision,family=o.family)
        fly=dict(common,modality="abstract_sensor",position=o.position,
                 target_color=o.target_color,relative_target=o.target_offset,
                 barrier_candidates=o.possible_barriers)
        lila=dict(common,modality="grounded_tokens",
                  tokens=["position",str(o.position[0]),str(o.position[1]),"target",o.target_color,
                          "visible" if o.target_offset is not None else "unknown"]+
                         ([] if o.target_offset is None else [str(i) for i in o.target_offset])+
                         ["barrier_candidates"]+[str(v) for p in o.possible_barriers for v in p])
        return fly,lila
    def step(self,proposal):
        o=self.observe();c=check(o,proposal)
        # Recompute admission locally. The existing governance object does
        # not accept caller-supplied proof or receipt by assertion.
        g=GovernedCandidate(o,proposal,c.decision,c,lambda p:destination(o,p.action),
                             lambda obs,p,r:r==check(obs,p) and r.decision==Decision.PROMOTED)
        before=self.views()
        if c.decision==Decision.PROMOTED:
            self.pos=g.promoted_state()
            if proposal.action==Action.LOOK:self.known=True
            self.tick+=1
        event=dict(before=before,proposal=asdict(proposal),check=asdict(c),
                   after=self.views(),executed=c.decision==Decision.PROMOTED,
                   # evaluation-only outcome, must not be fed to observation port
                   reached=self.pos==self.scene.target)
        self.history.append(event)
        return event


class LearnerPort(Protocol):
    """Adapters must bind actual source model/checkpoint and modality.
    Proposals are not proof receipts. Training is explicitly outside rollout.
    """
    identity: str
    def propose(self,view:dict)->tuple[Action,str]: ...
    def key(self,view:dict): ...


def run_paired(arena,fly:LearnerPort,lila:LearnerPort,*,driver,max_steps,native_argv=None):
    """Both observe same event; only named driver executes a proposal.
    Other agent's counterfactual proposal is retained, not executed.
    No labels passed to either learner; evaluator records outcome separately.
    """
    if driver not in ("fly","lila") or max_steps<1 or not fly.identity or not lila.identity:
        raise ValueError("registered ports/driver")
    out=[]
    feedback=None
    for attempt in range(max_steps):
        f,l=arena.views();o=arena.observe()
        if feedback is not None:
            (f if driver=="fly" else l)["previous_check"]=feedback
        fa,fi=fly.propose(f);la,li=lila.propose(l)
        fp=Proposal("fly",Action(fa),o.revision,fi);lp=Proposal("lila",Action(la),o.revision,li)
        out.append(dict(event_ref=f["event_ref"],revision=o.revision,family=o.family,
            fly_identity=fly.identity,lila_identity=lila.identity,fly_key=fly.key(f),lila_key=lila.key(l),
            proposals=[asdict(fp),asdict(lp)],checks=[asdict(check(o,fp)),asdict(check(o,lp))],
            transition=arena.step(fp if driver=="fly" else lp)))
        out[-1]["attempt"]=attempt
        checked=check(o,fp if driver=="fly" else lp)
        feedback=dict(decision=checked.decision.value,reason=checked.reason,
                      counterexamples=checked.counterexamples)
        if checked.decision!=Decision.PROMOTED:
            request=proof_request(o,checked,proposition_ref="simulator:admissible:"+checked.proposal.action.value)
            out[-1]["proof_request"]=request
            if native_argv is not None:out[-1]["native_frontier"]=native_frontier(request,native_argv)
        if out[-1]["transition"]["reached"]:break
    return out


def proof_request(o,c,*,proposition_ref,producer_class_ref="producer:world-observation",observations=()):
    """Transport only; SLR owns frontier, acquisition and semantic evidence."""
    if c.proposal.observation_revision!=o.revision or c.decision==Decision.PROMOTED:
        raise ValueError("require current unpaid obligation")
    a=digest(asdict(c.proposal));ref=digest([o.revision,a,proposition_ref])
    return dict(schema="dashi.embodied.proof-request.v1",consumer_ref=c.proposal.actor,
        frontier_ref="frontier:"+ref,world_revision=o.revision,action_ref=a,
        gaps=[dict(residual_ref="gap:"+ref,proposition_ref=proposition_ref,
                   producer_class_ref=producer_class_ref,dependency_refs=[o.revision,a],salience=1)],
        observations=list(observations))


def native_frontier(request,argv,*,timeout=90):
    """Call built native SLR ingress (no shell, no Python semantic inference).
    Result is only candidate frontier, never an execution receipt.
    """
    if not argv or timeout<=0 or timeout>90:raise ValueError("bounded native call")
    cp=subprocess.run(argv,input=json.dumps(request),text=True,capture_output=True,check=True,timeout=timeout)
    r=json.loads(cp.stdout)
    if r.get("schema")!="dashi.embodied.proof-frontier.v1" or any(r.get(k)!=request[k] for k in ("consumer_ref","frontier_ref","world_revision","action_ref")) or r.get("candidate_only") is not True or r.get("creates_semantic_authority") is not False or r.get("action_authorized") is not False:
        raise ValueError("native response boundary")
    return r
