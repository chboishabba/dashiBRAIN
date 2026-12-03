"""Paper 9 stable interval pattern for snapshot POD/DEIM acquisition.
Neural arithmetic on explicitly chosen device. Host storage/indexing only.
The snapshot matrix is supplied as aligned host blocks; no full snapshot
tensor on GPU. This is numerical Gram POD, not exact integer arithmetic.
"""
import torch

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
def finish_basis(parts,n,rank,device,*,row_chunk=2048,gram_tol=1e-4,pivot_workspace_bytes=2*1024*1024*1024):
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
    # Paper 9 resident workspace pattern: reuse one FP64 residual
    # instead of recomputing all earlier pivot projections for each row.
    # This cap charges the two main residual-sized tensors (update may
    # allocate another); it is a logical workspace gate, not peak VRAM.
    if 3*n*rank*8>pivot_workspace_bytes:
        raise ValueError("DEIM resident workspace budget; smaller rank or staged pivot required")
    residual=u.to(device=device,dtype=torch.float64)
    sites=[]
    for _ in range(rank):
        # Same greedy pivot as the original owner; squared row norm
        # via batched dot avoids retaining a second squared matrix.
        score=torch.einsum("ij,ij->i",residual,residual)
        if sites:score[torch.stack(sites)]=-1
        j=score.argmax();v=residual[j].clone();norm=v.norm()
        if float(norm)<=1e-10:raise ValueError("singular sampled basis")
        v=v/norm;sites.append(j)
        # Rank-one update in-place; no expanded outer-product tensor.
        residual.addr_(residual@v,v,alpha=-1)
    sites=torch.stack(sites).cpu()
    del residual
    sampled=u[sites].to(device=device,dtype=torch.float64)
    M=torch.linalg.solve(sampled.T,cross.T).T.float().cpu()
    if not torch.isfinite(M).all():raise ValueError("nonfinite nonlinear map")
    return dict(Q=q,sites=sites,M=M,orthogonality_defect=defect)
