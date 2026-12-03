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
        v=e.a*s["v"]+e.k*g+(1-e.a)*drive
        M=torch.maximum(s["v"].abs(),drive.abs()+g.abs())
        bound=e.a*s["error"]+(1-e.a)*q*M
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
