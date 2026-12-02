"""Finite horizon consumer contraction for signed recurrent graph.

Johl Brown: rotational memory proposal; DASHI implementation. Standard
reverse-mode adjoint/induced absolute comparison, not new mathematics.
See attributed source roadmap and Agda #1564. No biological identity.
"""
from dataclasses import dataclass
import math
import torch
from .malecns_group_spectral import fit_group

GROUPS={"c2":2,"c3":3,"c8":8,"c9":9,"c3xc3":9}


def positions(sorted_ids, ids):
    if not sorted_ids.numel():
        return torch.zeros_like(ids),torch.zeros_like(ids,dtype=torch.bool)
    p=torch.searchsorted(sorted_ids,ids)
    safe=p.clamp(max=sorted_ids.numel()-1)
    return safe,(p<sorted_ids.numel())&(sorted_ids[safe]==ids)


def sites(blocks,q):
    return (blocks[:,None]*q+torch.arange(q,device=blocks.device)).flatten()


@dataclass
class Schedule:
    group: str
    n: int
    alpha: float
    blocks: list
    debt: list
    budget: float
    readout_steps: int

    def bound(self):
        return sum(self.debt)


@torch.no_grad()
def plan(rows,cols,w,n,readout_mass,*,steps,readout_steps,alpha,group="c3xc3",budget=0.):
    """Preplan finite horizon using absolute backward demand.
    readout_mass is sum of absolute linear readout coefficients per node,
    including scaling but not temporal averaging. Chart-order source indices.
    Zero initial state and tanh imply each omitted coordinate error <= 1.
    FP calculations not interval-certified. Planning scans source graph;
    executor below does not scan it at every recurrent step.
    """
    if group not in GROUPS or n<1 or not 1<=readout_steps<=steps or not 0<alpha<=1 or budget<0 or not math.isfinite(budget):
        raise ValueError("plan policy")
    if rows.ndim!=1 or rows.shape!=cols.shape or rows.shape!=w.shape or rows.dtype!=torch.long or cols.dtype!=torch.long or rows.device!=w.device or cols.device!=w.device:
        raise ValueError("source arrays")
    if not torch.isfinite(w).all() or not ((rows>=0)&(rows<n)&(cols>=0)&(cols<n)).all():
        raise ValueError("source")
    if readout_mass.shape!=(n,) or readout_mass.device!=w.device or not (torch.isfinite(readout_mass)&(readout_mass>=0)).all():
        raise ValueError("readout mass")
    q=GROUPS[group]; padded=((n+q-1)//q)*q
    d=w.new_zeros(n,dtype=torch.float64); aw=w.double().abs(); obs=readout_mass.double()/readout_steps
    blocks=[]; debt=[]
    for t in range(steps,0,-1):
        if t>steps-readout_steps:d=d+obs
        if not torch.isfinite(d).all():raise OverflowError("backward demand overflow")
        mass=torch.cat((d,d.new_zeros(padded-n))).reshape(-1,q).sum(1)
        order=torch.argsort(mass,stable=True)
        omit=mass[order].cumsum(0)<=budget/steps
        keep=torch.ones_like(omit);keep[order[omit]]=False
        blocks.append(torch.nonzero(keep,as_tuple=False).flatten())
        debt.append(float(mass[~keep].sum()))
        prev=(1-alpha)*d
        prev.index_add_(0,cols,alpha*aw*d[rows])
        d=prev
    return Schedule(group,n,alpha,blocks[::-1],debt[::-1],budget,readout_steps)


@dataclass
class Transition:
    previous: torch.Tensor
    current: torch.Tensor
    union: torch.Tensor
    prev_local: torch.Tensor
    cur_local: torch.Tensor
    old_for_cur: torch.Tensor
    old_valid: torch.Tensor
    codec: object


class Compiler:
    """CSR destination index compiled once; local operator built on demand."""
    def __init__(self,rows,cols,w,n):
        idx=torch.argsort(rows,stable=True)
        self.rows=rows[idx];self.cols=cols[idx];self.w=w[idx];self.n=n
        self.ptr=torch.searchsorted(self.rows,torch.arange(n+1,device=rows.device))
    def transition(self,previous,current,group):
        q=GROUPS[group]
        p=sites(previous,q); c=sites(current,q)
        u=sites(torch.unique(torch.cat((previous,current)),sorted=True),q)
        pl,_=positions(u,p);cl,_=positions(u,c)
        old,valid=positions(p,c)
        real=c[c<self.n]; starts=self.ptr[real]; lens=self.ptr[real+1]-starts
        total=int(lens.sum())
        local_starts=lens.cumsum(0)-lens
        ids=torch.repeat_interleave(starts,lens)+torch.arange(total,device=c.device)-torch.repeat_interleave(local_starts,lens)
        _,keep=positions(p,self.cols[ids]);ids=ids[keep]
        r,_=positions(u,self.rows[ids]);s,_=positions(u,self.cols[ids])
        codec=fit_group(r,s,self.w[ids],u.numel(),group) if u.numel() else None
        return Transition(previous,current,u,pl,cl,old,valid,codec)


@torch.no_grad()
def execute(compiler,schedule,drive,ports,*,chunk=16384,callback=None):
    """Only scheduled block state is carried between steps.
    ports: (outcomes, number of nodes), dense readout allowed, restricted
    to active columns at execution. Full-dimensional drive remains source
    interface. Local union operators use group spectral and exact residual
    action; no global state vector reconstruction in recurrence.
    """
    n=schedule.n;q=GROUPS[schedule.group];a=schedule.alpha
    if compiler.n!=n or drive.ndim!=2 or drive.shape[0]!=n or ports.ndim!=2 or ports.shape[1]!=n or drive.device!=ports.device or drive.dtype!=ports.dtype or drive.dtype!=compiler.w.dtype:
        raise ValueError("consumer interface")
    # Bind consumer actually executed to the plan's required mass externally.
    # This entry point validates the mass and graph by re-planning only via
    # caller; it is not an authenticated certificate for arbitrary schedules.
    prev=torch.empty(0,dtype=torch.long,device=drive.device)
    x=drive.new_empty((0,drive.shape[1]));out=drive.new_zeros((ports.shape[0],drive.shape[1]))
    receipts=[]
    for t,cur in enumerate(schedule.blocks):
        tr=compiler.transition(prev,cur,schedule.group)
        ids=sites(cur,q); real=ids<n
        old=drive.new_zeros((ids.numel(),drive.shape[1]))
        if tr.old_valid.any():old[tr.old_valid]=x[tr.old_for_cur[tr.old_valid]]
        if tr.codec is not None:
            xu=drive.new_zeros((tr.union.numel(),drive.shape[1]));xu[tr.prev_local]=x
            act=tr.codec.action_chart(xu,all_residual=True,chunk=chunk)[0][tr.cur_local]
        else:act=old
        d=drive.new_zeros(old.shape);d[real]=drive[ids[real]]
        x=(1-a)*old+a*torch.tanh(act+d);x[~real]=0
        if t>=len(schedule.blocks)-schedule.readout_steps:
            out+=ports[:,ids[real]]@x[real]/schedule.readout_steps
        rec=dict(step=t+1,active_nodes=int(real.sum()),union_nodes=tr.union.numel(),
                 active_edges=0 if tr.codec is None else tr.codec.rows.numel(),
                 step_debt=schedule.debt[t])
        receipts.append(rec)
        if callback is not None:callback(rec)
        prev=cur
    return out,receipts


@torch.no_grad()
def contract(rows,cols,w,n,drive,ports,*,steps,readout_steps,alpha,group="c3xc3",budget=0.,chunk=16384,callback=None):
    """Bind plan to actual graph, readout and policy in one invocation."""
    schedule=plan(rows,cols,w,n,ports.double().abs().sum(0),steps=steps,
        readout_steps=readout_steps,alpha=alpha,group=group,budget=budget)
    out,rec=execute(Compiler(rows,cols,w,n),schedule,drive,ports,chunk=chunk,callback=callback)
    return out,schedule.bound(),rec
