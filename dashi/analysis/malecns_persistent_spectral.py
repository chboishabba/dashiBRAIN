"""Persistent finite-horizon spectral pair operators.

Uses existing consumer-contraction schedule and C3xC3 character geometry.
Johl Brown: rotational memory proposal. DASHI: persistent pair ownership,
envelope-bounded invalidation and implementation. Classical DFT and adjoint
methods retain upstream attribution; see committed roadmap. No fly memory claim.
"""
import hashlib
import math
import os
from pathlib import Path
import torch
from .malecns_consumer_contraction import GROUPS, plan, positions, sites


def _spectral(m, group, q):
    # F W F^-1, including off-diagonal mode interactions.
    if group == "c3xc3":
        a=m.reshape(-1,3,3,3,3)
        return torch.fft.ifftn(torch.fft.fftn(a,dim=(1,2)),dim=(3,4)).reshape(-1,q,q)
    return torch.fft.ifft(torch.fft.fft(m,dim=1),dim=2)


def _transform(x,group,q,inverse=False):
    if group=="c3xc3":
        fn=torch.fft.ifftn if inverse else torch.fft.fftn
        return fn(x.reshape(-1,3,3,x.shape[-1]),dim=(1,2)).reshape(-1,q,x.shape[-1])
    fn=torch.fft.ifft if inverse else torch.fft.fft
    return fn(x,dim=1)


def file_sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
    return h.hexdigest()


class PersistentSpectral:
    """Fixed graph/chart/ports and weight envelope; resident pair cache.
    
    Weights in original source edge order, endpoints in frozen chart order.
    The plan uses an upper envelope of abs(weight), not its initial values.
    Consequently the same support/error certificate survives bounded updates.
    """
    def __init__(self,rows,cols,w,n,ports,envelope,*,steps,readout_steps,alpha,group="c3xc3",budget=0.,identity=None):
        if group not in GROUPS or rows.dtype!=torch.long or cols.dtype!=torch.long or rows.ndim!=1 or rows.shape!=cols.shape or rows.shape!=w.shape or envelope.shape!=w.shape or n<1:
            raise ValueError("carrier")
        if w.dtype not in (torch.float32,torch.float64) or ports.ndim!=2 or ports.shape[1]!=n or ports.dtype!=w.dtype or envelope.dtype!=w.dtype or any(x.device!=w.device for x in (rows,cols,ports,envelope)):
            raise ValueError("dtype/device")
        if not torch.isfinite(w).all() or not torch.isfinite(envelope).all() or not torch.isfinite(ports).all() or not (envelope>=w.abs()).all() or not ((rows>=0)&(rows<n)&(cols>=0)&(cols<n)).all() or torch.unique(rows*n+cols).numel()!=rows.numel():
            raise ValueError("finite simple source and dominating envelope")
        self.identity=identity; self.group=group;self.q=GROUPS[group];self.n=n
        self.alpha=alpha;self.steps=steps;self.readout_steps=readout_steps;self.budget=budget
        self.rows=rows.detach().clone();self.cols=cols.detach().clone()
        self.w=w.detach().clone();self.envelope=envelope.detach().clone();self.ports=ports.detach().clone()
        q=self.q;nb=(n+q-1)//q;self.nb=nb
        s=plan(rows,cols,envelope,n,ports.double().abs().sum(0),steps=steps,
               readout_steps=readout_steps,alpha=alpha,group=group,budget=budget)
        self.debt=s.debt;self.blocks=s.blocks;self.version=0
        edge_keys=(rows//q)*nb+cols//q
        pairkeys,edgepair=torch.unique(edge_keys,sorted=True,return_inverse=True)
        # Determine the union of pair dependencies over the registered horizon.
        selected=torch.zeros_like(pairkeys,dtype=torch.bool)
        prev=rows.new_empty(0);temp=[]
        for cur in self.blocks:
            di,dk=positions(cur,pairkeys//nb);si,sk=positions(prev,pairkeys%nb)
            ids=torch.nonzero(dk&sk,as_tuple=False).flatten()
            selected[ids]=True
            old,valid=positions(sites(prev,q),sites(cur,q))
            temp.append((ids,di[ids],si[ids],old,valid))
            prev=cur
        self.keys=pairkeys[selected]
        global_to_cache=torch.full_like(pairkeys,-1)
        global_to_cache[selected]=torch.arange(self.keys.numel(),device=w.device)
        self.edge_slot=global_to_cache[edgepair]
        self.active_ids=torch.nonzero(self.edge_slot>=0,as_tuple=False).flatten()
        self.active_ids=self.active_ids[torch.argsort(self.edge_slot[self.active_ids],stable=True)]
        self.ptr=torch.searchsorted(self.edge_slot[self.active_ids],torch.arange(self.keys.numel()+1,device=w.device))
        self.transitions=[(global_to_cache[i],d,s,o,v) for i,d,s,o,v in temp]
        dtype=torch.complex64 if w.dtype==torch.float32 else torch.complex128
        self.operators=torch.empty((self.keys.numel(),q,q),dtype=dtype,device=w.device)
        for i in range(0,self.keys.numel(),16384):
            ids=torch.arange(i,min(i+16384,self.keys.numel()),device=w.device)
            self.operators[ids]=self._build(ids,self.w)
    
    def _edges(self,slots):
        starts=self.ptr[slots];lens=self.ptr[slots+1]-starts
        total=int(lens.sum())
        off=lens.cumsum(0)-lens
        loc=torch.repeat_interleave(starts,lens)+torch.arange(total,device=slots.device)-torch.repeat_interleave(off,lens)
        return self.active_ids[loc],torch.repeat_interleave(torch.arange(slots.numel(),device=slots.device),lens)

    def _build(self,slots,w):
        ids,p=self._edges(slots)
        q=self.q
        m=w.new_zeros((slots.numel(),q,q))
        m=m.index_put((p,self.rows[ids]%q,self.cols[ids]%q),w[ids])
        return _spectral(m,self.group,q)

    @torch.no_grad()
    def update(self,ids,values,*,expected_version):
        """Replace exact source words, recompile only changed cached pairs.
        Any out-of-envelope update is refused before modifying the state.
        """
        if expected_version!=self.version:raise ValueError("stale revision")
        if ids.dtype!=torch.long or ids.ndim!=1 or ids.shape!=values.shape or ids.device!=self.w.device or values.device!=self.w.device or values.dtype!=self.w.dtype or torch.unique(ids).numel()!=ids.numel() or not ((ids>=0)&(ids<self.w.numel())).all() or not torch.isfinite(values).all():
            raise ValueError("edge patch")
        if not (values.abs()<=self.envelope[ids]).all():raise ValueError("envelope exceeded: replan required")
        # Build replacement blocks before committing new weights. No full
        # weight clone: use only the edge words of affected cached pairs.
        slots=torch.unique(self.edge_slot[ids],sorted=True);slots=slots[slots>=0]
        replacement=[]
        for i in range(0,slots.numel(),16384):
            sub=slots[i:i+16384];edges,p=self._edges(sub)
            ordered,perm=ids.sort();pos,ok=positions(ordered,edges)
            vals=self.w[edges].clone()
            if ok.any():vals[ok]=values[perm[pos[ok]]]
            q=self.q
            m=self.w.new_zeros((sub.numel(),q,q)).index_put((p,self.rows[edges]%q,self.cols[edges]%q),vals)
            replacement.append((sub,_spectral(m,self.group,q)))
        self.w[ids]=values
        for sub,op in replacement:self.operators[sub]=op
        self.version+=1
        return dict(version=self.version,changed_edges=ids.numel(),rebuilt_pairs=slots.numel(),retained_pairs=self.keys.numel()-slots.numel())

    def run(self,drive,*,operators=None,chunk=16384,callback=None,return_key=False):
        if drive.ndim!=2 or drive.shape[0]!=self.n or drive.dtype!=self.w.dtype or drive.device!=self.w.device or chunk<1:
            raise ValueError("source drive")
        op=self.operators if operators is None else operators
        q=self.q;x=drive.new_zeros((0,q,drive.shape[1]));out=drive.new_zeros((self.ports.shape[0],drive.shape[1]))
        for t,(cur,tr) in enumerate(zip(self.blocks,self.transitions)):
            slots,dst,src,old,valid=tr
            ids=sites(cur,q);real=ids<self.n
            oldx=drive.new_zeros((ids.numel(),drive.shape[1]))
            if valid.any():oldx[valid]=x.reshape(-1,drive.shape[1])[old[valid]]
            if slots.numel():
                xf=_transform(x,self.group,q)
                yf=op.new_zeros((cur.numel(),q,drive.shape[1]))
                for j in range(0,slots.numel(),chunk):
                    sel=slice(j,j+chunk)
                    yf=yf.index_add(0,dst[sel],op[slots[sel]]@xf[src[sel]])
                act=_transform(yf,self.group,q,True).real.reshape(-1,drive.shape[1])
            else:act=oldx.new_zeros(oldx.shape)
            d=drive.new_zeros(oldx.shape);d[real]=drive[ids[real]]
            y=(1-self.alpha)*oldx+self.alpha*torch.tanh(act+d)
            y=y*real[:,None];x=y.reshape(-1,q,drive.shape[1])
            if t>=self.steps-self.readout_steps:out=out+self.ports[:,ids[real]]@y[real]/self.readout_steps
            if callback is not None:callback(dict(step=t+1,active_nodes=int(real.sum()),active_pairs=slots.numel(),step_debt=self.debt[t]))
        if return_key:
            return out,ids[real],y[real].T.contiguous()
        return out

    def learning_step(self,drive,target,lr,*,expected_version,loss_fn=None):
        """Native differentiable Fourier action; SGD on existing active edges.
        Training the contracted consumer is not full teacher gradient parity.
        All active edge values are differentiable; omitted edges stay frozen.
        Reject, rather than silently clip, updates exceeding the envelope.
        """
        if expected_version!=self.version or not math.isfinite(lr) or lr<=0:raise ValueError("learning policy")
        if not self.active_ids.numel():raise ValueError("no active trainable edges")
        v=self.w[self.active_ids].detach().clone().requires_grad_(True)
        q=self.q;p=self.edge_slot[self.active_ids]
        m=v.new_zeros((self.keys.numel(),q,q)).index_put((p,self.rows[self.active_ids]%q,self.cols[self.active_ids]%q),v)
        out=self.run(drive,operators=_spectral(m,self.group,q))
        loss=(out-target).square().mean() if loss_fn is None else loss_fn(out,target)
        if loss.ndim or not torch.isfinite(loss):raise ValueError("scalar finite loss")
        g,=torch.autograd.grad(loss,v)
        new=(v-lr*g).detach()
        # Only changed words, including signed zero, trigger invalidation.
        word=torch.int32 if new.dtype==torch.float32 else torch.int64
        changed=new.contiguous().view(word)!=v.detach().contiguous().view(word)
        rec=self.update(self.active_ids[changed],new[changed],expected_version=expected_version)
        return dict(loss=float(loss.detach()),**rec)

    def save(self,path):
        """Immutable trusted-checkpoint artifact; hash must be kept separately.
        The source identity and policy are retained, not inferred from filenames.
        """
        p=Path(path);tmp=p.with_name(p.name+".tmp."+str(os.getpid()))
        p.parent.mkdir(parents=True,exist_ok=True)
        try:
            torch.save(dict(schema="malecns.persistent.spectral.v1",state=vars(self)),tmp)
            with tmp.open("rb") as f:os.fsync(f.fileno())
            os.link(tmp,p)
        finally:tmp.unlink(missing_ok=True)
        return file_sha(p)

    @classmethod
    def load(cls,path,sha,*,identity,device):
        if file_sha(path)!=sha:raise ValueError("checkpoint bytes")
        d=torch.load(path,map_location=device,weights_only=True)
        if d["schema"]!="malecns.persistent.spectral.v1" or d["state"]["identity"]!=identity:raise ValueError("checkpoint source identity")
        c=cls.__new__(cls);c.__dict__.update(d["state"])
        return c

    def tensor_bytes(self):
        def count(x):
            if isinstance(x,torch.Tensor):return x.numel()*x.element_size()
            if isinstance(x,(tuple,list)):return sum(map(count,x))
            return 0
        return sum(count(x) for x in vars(self).values())
