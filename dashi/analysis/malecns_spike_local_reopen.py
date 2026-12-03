"""Paid-event local reconstruction and nested current-LIF cut promotion.

Given a common event prefix and equal drives, signed incoming row
differences determine local voltage/synapse differences without replaying
the fine network. CPU sparse source preparation, native tensor history
contraction. Real arithmetic only; not a floating-point certificate.
"""
import math
import numpy as np
import scipy.sparse as sp
import torch
from .malecns_spike_equitable import dyadic,incoming

class PaidHistory:
    """Packed host bit words; no fine neuronal trajectory is stored.
    Append only AFTER a paid step; keep=free and not fired.
    Budget charges packed payload, not Python allocator overhead.
    """
    def __init__(self,n,budget=64*1024*1024):
        if type(n)is not int or n<1 or type(budget)is not int or budget<1:raise ValueError("history budget")
        self.n=n;self.budget=budget;self.arrivals=[];self.keeps=[]
    @property
    def tick(self):return len(self.arrivals)
    @property
    def bytes(self):return 2*((self.n+7)//8)*self.tick
    def check_append(self):
        if self.bytes+2*((self.n+7)//8)>self.budget:raise MemoryError("paid history budget")
    def append(self,arrival,keep):
        self.check_append()
        if any(z.dtype!=torch.bool or z.shape!=(self.n,) for z in (arrival,keep)):
            raise ValueError("complete paid block word")
        a,k=(np.packbits(z.detach().cpu().numpy(),bitorder="little") for z in (arrival,keep))
        self.arrivals.append(a);self.keeps.append(k)
    def word(self,t,columns,which,device,dtype):
        rows=self.arrivals if which=="arrival" else self.keeps
        c=np.asarray(columns,dtype=np.int64)
        return torch.as_tensor((rows[t][c//8]>>(c%8))&1,device=device,dtype=dtype)
    def transport(self,parent):
        parent=np.asarray(parent,dtype=np.int64)
        if parent.ndim!=1 or not len(parent) or np.any((parent<0)|(parent>=self.n)):
            raise ValueError("nested history map")
        h=PaidHistory(len(parent),self.budget)
        if 2*((h.n+7)//8)*self.tick>h.budget:raise MemoryError("transported history budget")
        for a,k in zip(self.arrivals,self.keeps):
            h.arrivals.append(np.packbits((a[parent//8]>>(parent%8))&1,bitorder="little"))
            h.keeps.append(np.packbits((k[parent//8]>>(parent%8))&1,bitorder="little"))
        return h

def source_rows(ptr,dst,weights,colour,representatives,targets):
    """Exact signed dyadic row differences on selected source target cells.
    Only selected incoming rows are aggregated; original graph scan is
    charged preparation, not a recurrent full-source execution.
    """
    p=np.asarray(ptr,dtype=np.int64);d=np.asarray(dst,dtype=np.int64)
    c=np.asarray(colour,dtype=np.int64);rep=np.asarray(representatives,dtype=np.int64)
    ids=np.asarray(targets,dtype=np.int64)
    n=len(c);k=len(rep)
    if (p.shape!=(n+1,) or p[0]!=0 or p[-1]!=len(d) or np.any(np.diff(p)<0)
        or np.any((d<0)|(d>=n)) or len(weights)!=len(d) or not k
        or np.any((c<0)|(c>=k)) or np.any((rep<0)|(rep>=n))
        or not np.array_equal(c[rep],np.arange(k))
        or ids.ndim!=1 or np.any((ids<0)|(ids>=n))):
        raise ValueError("source row identity")
    needed=np.unique(np.r_[ids,rep[c[ids]]])
    index=np.full(n,-1,dtype=np.int64);index[needed]=np.arange(len(needed))
    take=index[d]>=0;src=np.repeat(np.arange(n,dtype=np.int64),np.diff(p))[take]
    ints,unit=dyadic(np.asarray(weights)[take])
    a=incoming(src,index[d[take]],ints,c,len(needed),k)
    r=(a[index[ids]]-a[index[rep[c[ids]]]]).tocsr();r.eliminate_zeros()
    if np.any(np.abs(r.data)>2**53):raise ValueError("exact residual binary64 budget")
    values=np.ldexp(r.data.astype(np.float64),unit)
    if not np.array_equal(np.ldexp(values,-unit).astype(np.int64),r.data):
        raise ValueError("exact residual conversion")
    return sp.csr_matrix((values,r.indices,r.indptr),shape=r.shape)

@torch.no_grad()
def reopen(center,state,history,rows,parents,*,deadline=None):
    """Contract selected residual rows against the paid causal word.
    No threshold decisions are recomputed. Initial fine/center residual=0.
    Returns real-arithmetic fine-state reconstruction (FP diagnostic).
    """
    import time
    parents=np.asarray(parents,dtype=np.int64)
    if (history.tick!=state["tick"] or history.n!=center.n or rows.shape!=(len(parents),center.n)
        or np.any((parents<0)|(parents>=center.n))):raise ValueError("same paid prefix")
    device=state["v"].device;dtype=state["v"].dtype
    j=torch.as_tensor(parents,device=device,dtype=torch.long)
    r=rows.tocoo();cols=np.unique(r.col)
    inverse=np.searchsorted(cols,r.col)
    dest=torch.as_tensor(r.row,device=device,dtype=torch.long)
    src=torch.as_tensor(inverse,device=device,dtype=torch.long)
    w=torch.as_tensor(r.data,device=device,dtype=dtype)
    dg=state["v"].new_zeros(len(j));dv=torch.zeros_like(dg)
    for t in range(history.tick):
        if deadline is not None and time.monotonic()>=deadline:raise TimeoutError("local residual contraction")
        a=history.word(t,cols,"arrival",device,dtype)
        keep=history.word(t,parents,"keep",device,dtype).bool()
        inc=torch.zeros_like(dg).index_add_(0,dest,w*a[src])
        g=dg+inc;dv=torch.where(keep,center.a*dv+center.k*g,0.)
        dg=center.b*g
    if not bool(torch.isfinite(dg).all() and torch.isfinite(dv).all()):
        raise FloatingPointError("nonfinite reconstructed residual")
    return state["v"][j]+dv,state["g"][j]+dg,dv,dg

@torch.no_grad()
def promote(center,state,history,old,new,ptr,dst,weights,*,deadline=None):
    """Reopen new representative coordinates only; nested cuts mandatory.
    Unsplit/unchanged representative reuse is automatic (zero row defect).
    Non-singleton child inherits conservative old radius + displacement.
    Singleton child has zero structural residual, not zero roundoff.
    """
    def arr(q,k):return np.asarray(q[k],dtype=np.int64)
    oc,nc=arr(old,"colour"),arr(new,"colour")
    ore,nre=arr(old,"representatives"),arr(new,"representatives")
    if oc.shape!=nc.shape or len(ore)!=center.n or len(nre)<len(ore) or not np.array_equal(nc[nre],np.arange(len(nre))):
        raise ValueError("nested source chart")
    parent=oc[nre]
    if not np.array_equal(parent[nc],oc):raise ValueError("crossing cut")
    h=history.transport(parent)
    rows=source_rows(ptr,dst,weights,oc,ore,nre)
    v,g,dv,dg=reopen(center,state,history,rows,parent,deadline=deadline)
    j=torch.as_tensor(parent,device=v.device,dtype=torch.long)
    singleton=torch.as_tensor(np.bincount(nc,minlength=len(nre))==1,device=v.device)
    out=dict(tick=state["tick"],v=v,g=g,refractory=state["refractory"][j].clone(),ring=state["ring"][:,j].clone(),
        v_radius=torch.where(singleton,0.,state["v_radius"][j]+dv.abs()),
        g_radius=torch.where(singleton,0.,state["g_radius"][j]+dg.abs()))
    return out,h,dict(source_edges_scanned=len(dst),residual_terms=int(rows.nnz),
        contraction_terms=int(rows.nnz)*history.tick,history_bytes=h.bytes,
        old_blocks=len(ore),new_blocks=len(nre),floating_point_certified=False)
