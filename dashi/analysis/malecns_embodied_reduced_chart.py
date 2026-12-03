"""Compile the existing POD/DEIM MaleCNS chart for arbitrary embodied ports.
Source graph stays host-resident; only bounded edge/coordinate slabs and
reduced arithmetic are on the requested native device. Q/U fitting is the
existing upstream donor and is a separate stage. No biological E8 claim.
"""
import torch
from .malecns_e8_teacher import basis_from_snapshots, interpolation_sites


@torch.no_grad()
def prepare_basis(x,phi,rank):
    """Fit ONLY train snapshots; caller binds immutable split/source receipt."""
    if x.shape!=phi.shape or x.ndim!=2 or rank%24:
        raise ValueError("paired snapshots and complete 24D charts")
    q=basis_from_snapshots(x,rank)
    u=basis_from_snapshots(phi,rank)
    sites=interpolation_sites(u)
    m=torch.linalg.solve(u[sites].double().T,(q.double().T@u.double()).T).T.to(q)
    return dict(Q=q.cpu(),sites=sites.cpu(),M=m.cpu())


@torch.no_grad()
def sampled_edge_slab(rows,cols,weights,basis,start,stop,*,device,edge_chunk=4096,sensors=None):
    """One independently resumable source-edge interval's contribution to C.
    rows=destination; cols=source; original edge order is preserved.
    No sorting or full graph transfer. Caller sums disjoint covering slabs
    in canonical interval order and binds source/basis digests to each.
    """
    q,sites=basis["Q"],basis["sites"]
    if (q.device.type!="cpu" or sites.device.type!="cpu" or rows.device.type!="cpu"
            or cols.device.type!="cpu" or weights.device.type!="cpu"
            or rows.ndim!=1 or rows.shape!=cols.shape or rows.shape!=weights.shape
            or rows.dtype!=torch.long or cols.dtype!=torch.long
            or weights.dtype!=q.dtype or not 0<=start<=stop<=rows.numel()
            or type(edge_chunk)is not int or edge_chunk<1):
        raise ValueError("bounded host source interval")
    n,r=q.shape
    lookup=torch.full((n,),-1,dtype=torch.long)
    selected=sites if sensors is None else torch.cat((sites,torch.tensor(sensors,dtype=torch.long)))
    if sensors is not None and (not sensors or len(set(sensors))!=len(sensors) or any(type(i)is not int or not 0<=i<n for i in sensors)):
        raise ValueError("explicit unique sensor addresses")
    # A selected node can occur in both sampled and sensor ledgers.
    unique,inverse=torch.unique(selected,sorted=True,return_inverse=True)
    lookup[unique]=torch.arange(unique.numel())
    c=torch.zeros((unique.numel(),r),dtype=q.dtype,device=device)
    for lo in range(start,stop,edge_chunk):
        hi=min(lo+edge_chunk,stop)
        rr,cc,w=rows[lo:hi],cols[lo:hi],weights[lo:hi]
        if not ((rr>=0)&(rr<n)&(cc>=0)&(cc<n)).all() or not torch.isfinite(w).all():
            raise ValueError("source edge interval")
        dest=lookup[rr];mask=dest>=0
        if mask.any():
            c.index_add_(0,dest[mask].to(device),
                w[mask].to(device)[:,None]*q[cc[mask]].to(device))
    return c.cpu()[inverse]


@torch.no_grad()
def finish_chart(basis,slabs,edge_count,sensors,motors,readback,*,device,sensor_correction=False):
    """Canonical covering slab assembly; compact inference needs no Q."""
    q,sites,m=basis["Q"],basis["sites"],basis["M"]
    n,r=q.shape
    c=m.new_zeros((r+(len(sensors) if sensor_correction else 0),r),device=device);cursor=0
    for lo,hi,value in slabs:
        if lo!=cursor or not lo<hi<=edge_count or value.shape!=c.shape or value.dtype!=m.dtype or not torch.isfinite(value).all():
            raise ValueError("noncovering or invalid source slab")
        c+=value.to(device);cursor=hi
    if cursor!=edge_count:raise ValueError("unpaid source intervals")
    def addresses(ids):
        if not ids or len(set(ids))!=len(ids) or any(type(i)is not int or not 0<=i<n for i in ids):
            raise ValueError("explicit source addresses")
        return ids
    sensors=addresses(sensors);readback=addresses(readback)
    if len(motors)!=6:raise ValueError("six motor groups")
    b=(sites[:,None]==torch.tensor(sensors)[None,:]).to(m.dtype)
    R=torch.stack([q[addresses(g)].mean(0) for g in motors])
    H=q[readback]
    if sensor_correction:
        # Project the exact sparse input increment rather than assuming
        # every sensory neuron is a DEIM pivot. Unforced DEIM only.
        return dict(M=m,C=c[:r].cpu(),B=torch.zeros_like(b),R=R,H=H,
                    D=c[r:].cpu(),P=q[sensors].T.contiguous())
    return dict(M=m,C=c.cpu(),B=b,R=R,H=H)
