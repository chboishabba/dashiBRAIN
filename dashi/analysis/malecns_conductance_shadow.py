"""Consumer-directed conductance shadow of the existing current LIF source.

Reference family, in voltage relative to rest and leak-normalized units:
 tau_m v' = -(1+q)v + g + u, q'=-q/tau_s, g'=-g/tau_s.
At arrival, each signed current weight w is interpreted as q=w/E,
with registered E>0 for positive and E<0 for negative w. This matches
the coarse current at rest, not a fitted physiological receptor model.
Same fixed delay, decay, threshold, reset and refractory rule as source.

Real-arithmetic comparison bound conditional on identical prior events:
 |v_f-v_c| <= exp(-dt/tau_m)*old_error
             +(1-exp(-dt/tau_m))*q_at_start*M,
 M=max(abs(v_c_start),abs(u)+abs(g_at_start)).
Refuse an ambiguous spike, do not silently reset the fine residual.
Torch arithmetic is a diagnostic, not outward interval certification.
"""
import math
import torch
from dashi.analysis.malecns_spike_source import SpikeSource

class ConductanceShadow:
    def __init__(self,source,*,reversals,guard_mv=0.):
        if not isinstance(source,SpikeSource):raise TypeError("existing source")
        ep,en=reversals
        if not all(math.isfinite(x) for x in (ep,en,guard_mv)) or not en<0<ep or guard_mv<0:
            raise ValueError("registered reversal and numerical diagnostic guard")
        self.source=source;self.reversals=(ep,en);self.guard=guard_mv

    def reset(self,start=0):
        s=self.source.reset(start)
        s["q"]=torch.zeros_like(s["v"]);s["error"]=torch.zeros_like(s["v"])
        return s

    def predict(self,s,drive,g,q):
        e=self.source
        v=e.a*s["v"]+e.k*g+(1-e.a)*drive
        M=torch.maximum(s["v"].abs(),drive.abs()+g.abs())
        bound=e.a*s["error"]+(1-e.a)*q*M
        return v,bound

    @torch.no_grad()
    def step(self,s,drive):
        e=self.source;t=s["tick"];ring=s["ring"];slot=t%len(ring)
        for x in (s["v"],s["g"],s["q"],s["error"],drive):
            if x.shape!=(e.n,) or x.device!=e.w.device or x.dtype!=e.w.dtype or not bool(torch.isfinite(x).all()):
                raise ValueError("finite source chart")
        if bool((s["q"]<0).any()) or bool((s["error"]<0).any()):
            raise ValueError("admissible shunt and error")
        active=ring[slot].nonzero().flatten()
        incoming,work,shunt=e.action(active,reversals=self.reversals)
        g=s["g"]+incoming;q=s["q"]+shunt
        free=s["refractory"]==0
        v,bound=self.predict(s,drive,g,q)
        margin=(v-e.threshold).abs()
        ambiguous=free & (margin<=bound+self.guard)
        if not all(bool(torch.isfinite(x).all()) for x in (v,bound,q)):
            raise FloatingPointError("nonfinite refinement")
        fired=free & (v>=e.threshold)
        receipt=dict(tick=t+1,edge_actions=work,ambiguous=int(ambiguous.sum()),
            max_error_mv=float(bound.max()),max_shunt=float(q.max()),
            min_free_margin_mv=float(margin[free].min()) if bool(free.any()) else None,
            floating_point_certified=False,physiology_calibrated=False)
        if bool(ambiguous.any()):
            # All tensors of the old state are unchanged, including queue.
            return None,ambiguous.nonzero().flatten(),receipt
        r=ring.clone();r[slot].zero_();r[(t+1+e.delay)%len(r)]|=fired
        new=dict(tick=t+1,v=torch.where(free & ~fired,v,0.),g=e.b*g,q=e.b*q,
            error=torch.where(free & ~fired,bound,0.),
            refractory=torch.where(fired,e.ref,(s["refractory"]-1).clamp_min(0)),ring=r)
        return new,fired.nonzero().flatten(),receipt

    def channel_coordinates(self,s):
        # g = E+ q+ + E- q-, q=q+ + q-. Exact real inverse, not
        # arbitrary state admissibility or distinct receptor time scales.
        ep,en=self.reversals
        pos=(s["g"]-en*s["q"])/(ep-en)
        neg=(ep*s["q"]-s["g"])/(ep-en)
        return pos,neg


class ConductanceReference(ConductanceShadow):
    """Same event owner, fine voltage solve with frozen-channel substeps.

    On a substep h, exact frozen linear evolution uses q_i,g_i at its
    start. The true exponential-decay channel error is enclosed in real
    arithmetic by exp(-h/tau_m)*r + (1-exp(-h/tau_m))*delta*
    (q_i*M+abs(g_i)), delta=1-exp(-h/tau_s), and
    M=max(abs(v_i),abs((g_i+u)/(1+q_i))).
    Thus the fine lane can separate an inconclusive coarse margin without
    claiming the fine state was recoverable from the coarse state alone.
    Replay from reset or a previously saved FINE state; never seed from
    a coarse shadow checkpoint as if it held a fine voltage.
    """
    def __init__(self,source,*,reversals,dt,tau_m,tau_s,substeps,guard_mv=0.):
        super().__init__(source,reversals=reversals,guard_mv=guard_mv)
        if (type(substeps)is not int or not 1<=substeps<=256
                or any(not math.isfinite(x) or x<=0 for x in (dt,tau_m,tau_s))
                or math.exp(-dt/tau_m)!=source.a or math.exp(-dt/tau_s)!=source.b):
            raise ValueError("same registered fine and coarse clock")
        self.substeps=substeps;self.hm=dt/(substeps*tau_m);self.hs=dt/(substeps*tau_s)
        self.a0=math.exp(-self.hm);self.delta=-math.expm1(-self.hs)

    def predict(self,s,drive,g,q):
        v=s["v"];r=s["error"]
        for i in range(self.substeps):
            decay=math.exp(-i*self.hs);gi=g*decay;qi=q*decay
            target=(drive+gi)/(1+qi)
            M=torch.maximum(v.abs(),target.abs())
            frac=-torch.expm1(-(1+qi)*self.hm)
            v=v+frac*(target-v)
            r=self.a0*r+(1-self.a0)*self.delta*(qi*M+gi.abs())
        return v,r
