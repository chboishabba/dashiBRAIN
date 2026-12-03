"""Shared event-action generators and finite current-LIF defect cut.
The source graph remains cold. Real arithmetic bound, not an IEEE
enclosure. Only a common discrete event prefix is paid; refusal is atomic.
"""
import math
import numpy as np
import torch
from .malecns_spike_source import SpikeSource

def pack_rows(ptr,dst,w):
    # Exact complete row words; independent exceptions remain private.
    n=len(ptr)-1;keys={};mapping=[];p=[0];d=[];v=[]
    for i in range(n):
        a,b=int(ptr[i]),int(ptr[i+1]);key=(dst[a:b].numpy().tobytes(),w[a:b].numpy().tobytes())
        if key not in keys:
            keys[key]=len(keys);d.append(dst[a:b]);v.append(w[a:b]);p.append(p[-1]+b-a)
        mapping.append(keys[key])
    d=torch.cat(d);v=torch.cat(v);p=torch.tensor(p+[p[-1]]*(n-len(keys)),dtype=torch.long)
    m=torch.tensor(mapping,dtype=torch.long)
    before=sum(x.numel()*x.element_size() for x in (ptr,dst,w))
    after=sum(x.numel()*x.element_size() for x in (p,d,v,m))
    if after>=before:return dict(ptr=ptr,dst=dst,weights=w,groups=None,bytes_before=before,bytes_after=before)
    return dict(ptr=p,dst=d,weights=v,groups=m,bytes_before=before,bytes_after=after)

class SharedSpikeSource(SpikeSource):
    def __init__(self,packet,device,**lif):
        super().__init__(packet["ptr"].to(device),packet["dst"].to(device),packet["weights"].to(device),**lif)
        self.groups=None if packet["groups"] is None else packet["groups"].to(device)
        if self.groups is not None and (self.groups.shape!=(self.n,) or self.groups.dtype!=torch.long
                or bool(((self.groups<0)|(self.groups>=self.n)).any())):
            raise ValueError("generator mapping")
    def action(self,active,*,reversals=None):
        if self.groups is None:return super().action(active,reversals=reversals)
        g,c=torch.unique(self.groups[active],sorted=True,return_counts=True)
        return super().action(g,reversals=reversals,multiplicity=c)

class CurrentDefectCut:
    """One center and componentwise source radii per synchronous block.

    Under the common prior event word, delta >= |incoming fine-center|.
    Synaptic error before decay: G = old_g_radius + delta.
    Voltage before reset: R = a*old_v_radius + k*G.
    Strict threshold separation closes the same-event induction.
    All fine cells in a block have the same refractory and delayed word.
    """
    def __init__(self,center,defect,guard_mv=0.):
        if center.n!=defect.n or center.w.device!=defect.w.device or center.w.dtype!=defect.w.dtype or bool((defect.w<0).any()):
            raise ValueError("same cut chart and nonnegative envelope")
        if not math.isfinite(guard_mv) or guard_mv<0 or center.k<0:
            raise ValueError("registered margin")
        self.center=center;self.defect=defect;self.guard=guard_mv

    def reset(self,start=0):
        s=self.center.reset(start)
        s["g_radius"]=torch.zeros_like(s["g"]);s["v_radius"]=torch.zeros_like(s["v"])
        return s

    @torch.no_grad()
    def step(self,s,drive,*,history=None):
        e=self.center;t=s["tick"];ring=s["ring"];slot=t%len(ring)
        if drive.shape!=(e.n,) or drive.dtype!=e.w.dtype or drive.device!=e.w.device or not bool(torch.isfinite(drive).all()):
            raise ValueError("finite same sensory chart")
        active=ring[slot].nonzero().flatten()
        inc,w=e.action(active);delta,d=self.defect.action(active)
        g=s["g"]+inc;G=s["g_radius"]+delta
        v=e.a*s["v"]+e.k*g+(1-e.a)*drive
        R=e.a*s["v_radius"]+e.k*G
        if not all(bool(torch.isfinite(x).all()) for x in (g,G,v,R)) or bool((G<0).any() or (R<0).any()):
            raise FloatingPointError("nonfinite or invalid defect")
        free=s["refractory"]==0
        bad=free & ((v-e.threshold).abs()<=R+self.guard)
        rec=dict(tick=t+1,edge_actions=w+d,center_edges=w,defect_edges=d,
            max_voltage_radius=float(R.max()),max_synaptic_radius=float(G.max()),
            ambiguous=int(bad.sum()),floating_point_certified=False)
        if bool(bad.any()):return None,bad.nonzero().flatten(),rec
        fired=free & (v>=e.threshold);keep=free & ~fired
        if history is not None:
            if history.tick!=t or history.n!=e.n:raise ValueError('same paid history')
            history.append(ring[slot],keep)
        r=ring.clone();r[slot].zero_();r[(t+1+e.delay)%len(r)]|=fired
        return dict(tick=t+1,v=torch.where(keep,v,0.),g=e.b*g,
            v_radius=torch.where(keep,R,0.),g_radius=e.b*G,
            refractory=torch.where(fired,e.ref,(s["refractory"]-1).clamp_min(0)),ring=r),fired.nonzero().flatten(),rec

def open_cut(model,q,device,guard_mv=0.):
    if q["schema"]!="malecns.spike-defect-cut.v1" or "conductance_shadow" in model or "conductance_reference" in model:
        raise ValueError("current-only registered source cut")
    e=SharedSpikeSource(q["center_packet"],device,**model["lif"])
    d=SharedSpikeSource(q["defect_packet"],device,**model["lif"])
    return e,q["addr"].to(device),q["feat"].to(device),q["gain"].to(device),CurrentDefectCut(e,d,guard_mv)
