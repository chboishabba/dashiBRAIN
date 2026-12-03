"""Offline anatomical spike comparator, not trained E8CNS or measured spikes.
Shiu et al. (Nature 2024, doi:10.1038/s41586-024-07763-9) motivates
parameters; this is an explicitly defined discrete-time exponential
synapse LIF adaptation, not an exact Brian2 reproduction.
A[pre,post] CSR from existing MaleCNS loader. GPU tensor event action:
only active outgoing incidences, bounded temporary chunks, no dense N².
"""
import math
import torch

class SpikeSource:
    def __init__(self,ptr,dst,w,*,dt,tau_m,tau_s,threshold,delay_ticks,refractory_ticks,chunk=65536):
        n=ptr.numel()-1
        if (ptr.ndim!=1 or dst.ndim!=1 or w.shape!=dst.shape or ptr.dtype!=torch.long or dst.dtype!=torch.long
                or ptr.device!=dst.device or w.device!=dst.device or not w.is_floating_point()
                or n<1 or int(ptr[0])!=0 or int(ptr[-1])!=len(dst)
                or bool((ptr[1:]<ptr[:-1]).any()) or bool(((dst<0)|(dst>=n)).any())
                or not bool(torch.isfinite(w).all())):raise ValueError("source CSR")
        if any(not math.isfinite(v) or v<=0 for v in (dt,tau_m,tau_s,threshold)) or any(type(v)is not int or v<1 for v in (delay_ticks,refractory_ticks,chunk)) or chunk>262144:
            raise ValueError("discrete LIF parameters")
        if n*(delay_ticks+1)>64_000_000:raise ValueError("delay ring budget")
        self.ptr,self.dst,self.w=ptr,dst,w;self.n=n;self.delay=delay_ticks;self.ref=refractory_ticks;self.chunk=chunk
        self.a=math.exp(-dt/tau_m);self.b=math.exp(-dt/tau_s)
        d=1/tau_m-1/tau_s
        self.k=self.a*dt/tau_m if abs(d*dt)<1e-10 else self.a*math.expm1(d*dt)/(tau_m*d)
        self.threshold=threshold

    def reset(self,start=0):
        return dict(tick=start,v=self.w.new_zeros(self.n),g=self.w.new_zeros(self.n),
            refractory=torch.zeros(self.n,device=self.w.device,dtype=torch.int32),
            ring=torch.zeros((self.delay+1,self.n),device=self.w.device,dtype=torch.bool))

    def action(self,active,*,reversals=None,multiplicity=None):
        out=self.w.new_zeros(self.n)
        if reversals is not None:
            ep,en=reversals
            if not math.isfinite(ep) or not math.isfinite(en) or not en<0<ep:
                raise ValueError('signed reversal potentials relative to rest')
            shunt=torch.zeros_like(out)
        if multiplicity is not None and (multiplicity.shape!=active.shape or multiplicity.device!=active.device):
            raise ValueError('active generator multiplicity')
        starts=self.ptr[active];lengths=self.ptr[active+1]-starts
        ends=lengths.cumsum(0);total=int(ends[-1]) if ends.numel() else 0
        for lo in range(0,total,self.chunk):
            ix=torch.arange(lo,min(lo+self.chunk,total),device=self.w.device)
            j=torch.searchsorted(ends,ix,right=True)
            e=starts[j]+ix-(ends-lengths)[j]
            w=self.w[e];dest=self.dst[e]
            if multiplicity is not None:w=w*multiplicity[j]
            out.index_add_(0,dest,w)
            if reversals is not None:
                shunt.index_add_(0,dest,torch.where(w>=0,w/ep,w/en))
        return (out,total) if reversals is None else (out,total,shunt)

    @torch.no_grad()
    def step(self,s,drive):
        # Arrival at t precedes integration [t,t+1]. Threshold is sampled
        # at t+1; emitted event is timestamped t+1, scheduled at t+1+delay.
        t=s["tick"];ring=s["ring"];slot=t%len(ring)
        active=ring[slot].nonzero().flatten();ring[slot].zero_()
        incoming,work=self.action(active)
        g=s["g"]+incoming
        free=s["refractory"]==0
        v=self.a*s["v"]+self.k*g+(1-self.a)*drive
        v=torch.where(free,v,0.)
        fired=free & (v>=self.threshold)
        s["v"]=torch.where(fired,0.,v);s["g"]=self.b*g
        s["refractory"]=torch.where(fired,self.ref,(s["refractory"]-1).clamp_min(0))
        s["tick"]=t+1
        ring[(t+1+self.delay)%len(ring)]|=fired
        return fired.nonzero().flatten(),work


def registered_engine(model,q,device):
    if model["schema"]!="malecns.spike-model.v1" or not all(model.get(k) for k in ("parameter_provenance","port_provenance","port_revision","clock_revision")):
        raise ValueError("registered model and engineered ports")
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
