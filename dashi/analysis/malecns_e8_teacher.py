"""Consumer-relative E8 chart of an executable signed recurrent teacher.

DASHI extension of Cho, Kang, Kim arXiv:2610.10014. Classical POD and
discrete empirical interpolation (Chaturantabut/Sorensen 2010), not
a claim that biological neurons lie in E8. E8 nearest point uses the
D8 union D8+half coset; original source state remains independent.
All tensor arithmetic on explicitly supplied device. Frozen inference.
"""
import math
import torch


def _even_coset(x):
    q=x.round()
    # Nearest even-sum integer vector: change coordinate with
    # least additional squared distance if parity is odd.
    r=x-q
    j=r.abs().argmax(-1,keepdim=True)
    v=r.gather(-1,j)
    change=torch.where(v<0,-torch.ones_like(v),torch.ones_like(v))
    odd=q.sum(-1,keepdim=True).remainder(2)!=0
    return q.scatter_add(-1,j,change*odd.to(x.dtype))


def e8_round(z,scale):
    """Exact real lattice nearest-point formula, numerical implementation.
    Scale is positive and frozen from training. No codeword storage claim.
    """
    if z.shape[0]%8 or not math.isfinite(scale) or scale<=0:
        raise ValueError("8D blocks and positive frozen scale")
    x=z.T.reshape(z.shape[1],-1,8)/scale
    if not bool(torch.isfinite(x).all()) or float(x.abs().max())>=2**20:
        raise ValueError("finite bounded lattice coordinate")
    a=_even_coset(x);b=_even_coset(x-.5)+.5
    choose=(x-b).square().sum(-1,keepdim=True)<(x-a).square().sum(-1,keepdim=True)
    return (torch.where(choose,b,a)*scale).reshape(z.shape[1],-1).T.contiguous()


def basis_from_snapshots(x,rank):
    """Thin POD via snapshot Gram; reject rank deficiency.
    x: neurons x train observations. No full neuron-square matrix.
    """
    if x.ndim!=2 or not 0<rank<=min(x.shape) or not bool(torch.isfinite(x).all()):
        raise ValueError("snapshot rank")
    x=x.double()
    vals,v=torch.linalg.eigh(x.T@x)
    vals=vals[-rank:]
    if float(vals[0])<=float(vals[-1])*1e-12:
        raise ValueError("requested numerical rank unavailable")
    q=(x@v[:,-rank:])/vals.sqrt()
    return torch.linalg.qr(q,mode="reduced")[0].to(torch.float32)


def interpolation_sites(u):
    """Greedy pivoted row selection; preserve original neuron addresses."""
    r=u.double().clone();idx=[]
    for _ in range(u.shape[1]):
        score=r.square().sum(-1)
        if idx:score[torch.stack(idx)]=-1
        j=score.argmax()
        v=r[j];norm=v.norm()
        if float(norm)<=1e-10:raise ValueError("singular interpolation chart")
        v=v/norm
        r=r-(r@v)[:,None]*v[None,:]
        idx.append(j)
    return torch.stack(idx)


@torch.no_grad()
def fit_chart(x,phi,rows,cols,values,input_nodes,output_nodes,*,rank,amplitude,scale):
    """Fit to actual source trajectories. For x=Qz, sample A Q and
    use U to reconstruct nonlinear activity from selected neurons.
    A rows=post, cols=pre. Edge weights are actual trained scalars.
    Only selected incoming rows are contracted, not dense full A.
    """
    if x.shape!=phi.shape or rank%8 or rows.ndim!=1 or rows.shape!=cols.shape or rows.shape!=values.shape:
        raise ValueError("aligned teacher and E8 chart")
    if bool((rows[1:]<rows[:-1]).any()):raise ValueError("sorted post rows required")
    Q=basis_from_snapshots(x,rank);U=basis_from_snapshots(phi,rank)
    sites=interpolation_sites(U)
    # Sampled nonlinear action M = Q^T U (U_S)^-1.
    M=torch.linalg.solve(U[sites].double().T,(Q.double().T@U.double()).T).T.float()
    lo=torch.searchsorted(rows,sites.to(rows.dtype),right=False).tolist()
    hi=torch.searchsorted(rows,sites.to(rows.dtype),right=True).tolist()
    C=torch.stack([(values[l:h,None]*Q[cols[l:h].long()]).sum(0) for l,h in zip(lo,hi)])
    # Exact source input interface, restricted to sampled coordinates.
    lookup=torch.full((x.shape[0],),-1,device=x.device,dtype=torch.long)
    lookup[input_nodes.flatten()]=torch.arange(input_nodes.shape[0],device=x.device).repeat_interleave(input_nodes.shape[1])
    channels=lookup[sites]
    B=Q.new_zeros((rank,input_nodes.shape[0]))
    active=channels>=0
    B[torch.arange(rank,device=x.device)[active],channels[active]]=amplitude
    R=Q[output_nodes.flatten()].reshape(output_nodes.shape[0],output_nodes.shape[1],rank).mean(1)
    if not all(bool(torch.isfinite(v).all()) for v in (M,C,B,R)):raise ValueError("nonfinite chart")
    # Q is separately retained for exact source-relative diagnostic;
    # compact inference uses only M,C,B,R and the scalar scale.
    return dict(Q=Q,M=M,C=C,B=B,R=R,sites=sites,scale=float(scale))


@torch.no_grad()
def rollout(chart,encoded,*,steps,readout_steps,alpha,temperature,quantize=False):
    """Reduced-only recurrent execution: no full graph or N-vector."""
    M,C,B,R=(chart[k] for k in ("M","C","B","R"))
    if not 1<=readout_steps<=steps or not 0<alpha<=1 or temperature<=0:
        raise ValueError("source dynamics")
    z=M.new_zeros((M.shape[0],encoded.shape[0]));drive=B@encoded.T
    out=[]
    for t in range(steps):
        z=(1-alpha)*z+alpha*(M@torch.tanh(C@z+drive))
        if quantize:z=e8_round(z,chart["scale"])
        if t>=steps-readout_steps:out.append((R@z).T)
    return torch.stack(out).mean(0)/temperature,z
