"""Paper 9 stable interval pattern for snapshot POD/DEIM acquisition.
Neural arithmetic on explicitly chosen device. Host storage/indexing only.
The snapshot matrix is supplied as aligned host blocks; no full snapshot
tensor on GPU. This is numerical Gram POD, not exact integer arithmetic.
"""
import torch
from .malecns_e8_teacher import interpolation_sites

@torch.no_grad()
def gram_interval(x,phi,lo,hi,device,*,row_chunk=2048):
    if (x.device.type!="cpu" or phi.device.type!="cpu" or x.shape!=phi.shape
            or x.ndim!=2 or not 0<=lo<hi<=x.shape[0] or row_chunk<1):
        raise ValueError("host snapshot interval")
    s=x.shape[1]
    gx=torch.zeros((s,s),dtype=torch.float64,device=device);gp=torch.zeros_like(gx)
    for a in range(lo,hi,row_chunk):
        b=min(a+row_chunk,hi)
        xx=x[a:b].to(device=device,dtype=torch.float64)
        pp=phi[a:b].to(device=device,dtype=torch.float64)
        if not torch.isfinite(xx).all() or not torch.isfinite(pp).all():raise ValueError("nonfinite snapshots")
        gx.addmm_(xx.T,xx);gp.addmm_(pp.T,pp)
    return gx.cpu(),gp.cpu()

@torch.no_grad()
def gram_join(parts,n,columns,rank,device):
    if not 0<rank<=min(n,columns):raise ValueError("rank")
    gx=torch.zeros((columns,columns),dtype=torch.float64,device=device)
    gp=torch.zeros_like(gx);cursor=0
    for lo,hi,x,p in parts:
        if (lo!=cursor or not lo<hi<=n or x.shape!=gx.shape or p.shape!=gp.shape
                or x.dtype!=torch.float64 or p.dtype!=torch.float64
                or not torch.isfinite(x).all() or not torch.isfinite(p).all()):
            raise ValueError("noncovering Gram intervals")
        gx+=x.to(device);gp+=p.to(device);cursor=hi
    if cursor!=n:raise ValueError("incomplete Gram cover")
    def coefficients(g):
        vals,v=torch.linalg.eigh(g);vals=vals[-rank:]
        if float(vals[0])<=float(vals[-1])*1e-12 or float(vals[0])<=0:
            raise ValueError("numerical rank unavailable")
        return (v[:,-rank:]/vals.sqrt()).cpu()
    return coefficients(gx),coefficients(gp)

@torch.no_grad()
def basis_interval(x,phi,coeff,lo,hi,device,*,row_chunk=2048):
    if (x.device.type!="cpu" or phi.device.type!="cpu" or x.shape!=phi.shape
            or not 0<=lo<hi<=x.shape[0] or row_chunk<1):
        raise ValueError("basis interval")
    ax,ap=(v.to(device) for v in coeff);qs=[];us=[]
    for a in range(lo,hi,row_chunk):
        b=min(a+row_chunk,hi)
        qs.append((x[a:b].to(device=device,dtype=torch.float64)@ax).float().cpu())
        us.append((phi[a:b].to(device=device,dtype=torch.float64)@ap).float().cpu())
    return torch.cat(qs),torch.cat(us)

@torch.no_grad()
def finish_basis(parts,n,rank,device,*,row_chunk=2048,gram_tol=1e-4):
    # Host basis and nonlinear basis, bounded device row workspaces.
    q=torch.empty((n,rank),dtype=torch.float32);u=torch.empty_like(q)
    cursor=0
    for lo,hi,a,b in parts:
        if lo!=cursor or not lo<hi<=n or a.shape!=(hi-lo,rank) or b.shape!=a.shape:
            raise ValueError("basis row cover")
        q[lo:hi]=a;u[lo:hi]=b;cursor=hi
    if cursor!=n:raise ValueError("incomplete basis")
    eye=torch.eye(rank,dtype=torch.float64,device=device)
    qg=torch.zeros_like(eye);ug=torch.zeros_like(eye);cross=torch.zeros_like(eye)
    for a in range(0,n,row_chunk):
        b=min(a+row_chunk,n)
        x=q[a:b].to(device=device,dtype=torch.float64);p=u[a:b].to(device=device,dtype=torch.float64)
        qg.addmm_(x.T,x);ug.addmm_(p.T,p);cross.addmm_(x.T,p)
    defect=max(float((qg-eye).abs().max()),float((ug-eye).abs().max()))
    if not defect<=gram_tol:raise ValueError("basis orthogonality unpaid")
    # Stream greedy DEIM residual-row pivots. Keep only rank selected
    # orthonormal row directions on device. Recompute residual slabs
    # rather than holding a neuron-by-rank device residual workspace.
    dirs=[];sites=[]
    for _ in range(rank):
        best=-1.;idx=None;bestv=None
        d=torch.stack(dirs) if dirs else None
        for a in range(0,n,row_chunk):
            b=min(a+row_chunk,n)
            p=u[a:b].to(device=device,dtype=torch.float64)
            if d is not None:
                for _pass in range(2):p=p-(p@d.T)@d
            score=p.square().sum(-1)
            for j in sites:
                if a<=j<b:score[j-a]=-1
            val,i=score.max(0);v=float(val);j=int(i)
            if v>best:best=v;idx=a+j;bestv=p[j].clone()
        if idx is None or best<=1e-20:raise ValueError("singular sampled basis")
        sites.append(idx);dirs.append(bestv/bestv.norm())
    sites=torch.tensor(sites,dtype=torch.long)
    sampled=u[sites].to(device=device,dtype=torch.float64)
    M=torch.linalg.solve(sampled.T,cross.T).T.float().cpu()
    if not torch.isfinite(M).all():raise ValueError("nonfinite nonlinear map")
    return dict(Q=q,sites=sites,M=M,orthogonality_defect=defect)
