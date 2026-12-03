"""Consumer-first constrained snapshot POD, extending streaming POD.
Anchor the declared input, motor and readback covectors before fitting
snapshot residuals. In exact real arithmetic with orthonormal Q this
preserves those linear reads under Q Q^T; it is not dynamical equivalence.
Only the union of declared port supports is used to construct anchors.
"""
import torch
from .malecns_streaming_pod import gram_interval

@torch.no_grad()
def build_anchors(n,sensors,motors,readback,device,*,max_bytes=256*1024*1024,tol=1e-10):
    groups=[[i] for i in sensors]+motors+[[i] for i in readback]
    if (not sensors or len(motors)!=6 or not readback
            or any(not g or len(set(g))!=len(g) or any(type(i)is not int or not 0<=i<n for i in g) for g in groups)):
        raise ValueError("declared source port support")
    ids=sorted({i for g in groups for i in g});k=len(groups)
    if 4*8*(len(ids)*k+k*k)>max_bytes:raise ValueError("anchor workspace budget")
    loc={i:j for j,i in enumerate(ids)}
    raw=torch.zeros((len(ids),k),dtype=torch.float64,device=device)
    for j,g in enumerate(groups):
        raw[torch.tensor([loc[i] for i in g],device=device),j]=1/len(g)
    vals,v=torch.linalg.eigh(raw.T@raw)
    keep=vals>vals[-1]*1e-12
    A=(raw@v[:,keep])/vals[keep].sqrt()
    # Reorthogonalize small actual support; verify every input/readout
    # covector lies in the span. Near-dependent unpaid directions refuse.
    A=torch.linalg.qr(A,mode="reduced").Q
    orth=float((A.T@A-torch.eye(A.shape[1],device=device,dtype=A.dtype)).abs().max())
    err=float((raw-A@(A.T@raw)).norm(dim=0).max())
    if not orth<=tol or not err<=tol:raise ValueError("anchor span unpaid")
    return dict(ids=torch.tensor(ids,dtype=torch.long),A=A.cpu(),n=n,
                anchor_rank=A.shape[1],span_error=err,orthogonality=orth)

def rows(packet,lo,hi):
    if not 0<=lo<hi<=packet["n"]:raise ValueError("anchor interval")
    ids=packet["ids"];a=packet["A"];m=(ids>=lo)&(ids<hi)
    out=a.new_zeros((hi-lo,a.shape[1]));out[ids[m]-lo]=a[m]
    return out

@torch.no_grad()
def anchored_gram(x,phi,a,device,*,row_chunk=2048):
    gx,gp=gram_interval(x,phi,0,x.shape[0],device,row_chunk=row_chunk)
    if a.shape[0]!=x.shape[0] or a.dtype!=torch.float64:raise ValueError("anchor rows")
    h=torch.zeros((a.shape[1],x.shape[1]),dtype=torch.float64,device=device)
    for lo in range(0,x.shape[0],row_chunk):
        hi=min(lo+row_chunk,x.shape[0]);h.addmm_(a[lo:hi].to(device).T,x[lo:hi].to(device=device,dtype=h.dtype))
    return gx,gp,h.cpu()

@torch.no_grad()
def anchored_coefficients(parts,n,columns,rank,anchor_rank,device):
    if not 0<anchor_rank<=rank<=min(n,columns):raise ValueError("anchor rank budget")
    gx=torch.zeros((columns,columns),dtype=torch.float64,device=device);gp=torch.zeros_like(gx)
    h=torch.zeros((anchor_rank,columns),dtype=gx.dtype,device=device);cursor=0
    for lo,hi,x,p,c in parts:
        if (lo!=cursor or not lo<hi<=n or x.shape!=gx.shape or p.shape!=gp.shape or c.shape!=h.shape
                or any(v.dtype!=torch.float64 or not torch.isfinite(v).all() for v in (x,p,c))):
            raise ValueError("noncovering anchored Gram intervals")
        gx+=x.to(device);gp+=p.to(device);h+=c.to(device);cursor=hi
    if cursor!=n:raise ValueError("incomplete anchor Gram cover")
    def coef(g,r):
        if r==0:return g.new_empty((columns,0)).cpu()
        vals,v=torch.linalg.eigh(g);vals=vals[-r:]
        if not float(vals[0])>max(0.,float(vals[-1])*1e-12):raise ValueError("residual rank unavailable")
        return (v[:,-r:]/vals.sqrt()).cpu()
    # Gram of (I-AA^T)X, without materializing that full matrix.
    return dict(x=coef(gx-h.T@h,rank-anchor_rank),phi=coef(gp,rank),h=h.cpu())

@torch.no_grad()
def anchored_basis_rows(x,phi,a,coef,device,*,row_chunk=2048):
    if a.shape[0]!=x.shape[0] or x.shape!=phi.shape:raise ValueError("aligned basis rows")
    vx,vp,h=(coef[k].to(device) for k in ("x","phi","h"));qs=[];us=[]
    for lo in range(0,x.shape[0],row_chunk):
        hi=min(lo+row_chunk,x.shape[0]);aa=a[lo:hi].to(device)
        xx=x[lo:hi].to(device=device,dtype=aa.dtype);pp=phi[lo:hi].to(device=device,dtype=aa.dtype)
        qs.append(torch.cat((aa,(xx-aa@h)@vx),1).float().cpu())
        us.append((pp@vp).float().cpu())
    return torch.cat(qs),torch.cat(us)


@torch.no_grad()
def anchor_projection_error(q,packet,device,*,row_chunk=2048):
    """Independent measured Q Q^T A - A after FP32 basis publication.
    No full neuron-by-rank temporary on device. Absolute column norm.
    """
    if q.device.type!="cpu" or q.ndim!=2 or q.shape[0]!=packet["n"] or row_chunk<1:
        raise ValueError("published basis")
    ids,A=packet["ids"],packet["A"];k=A.shape[1]
    cross=torch.zeros((q.shape[1],k),dtype=torch.float64,device=device)
    for lo in range(0,ids.numel(),row_chunk):
        hi=min(lo+row_chunk,ids.numel())
        cross.addmm_(q[ids[lo:hi]].to(device=device,dtype=cross.dtype).T,A[lo:hi].to(device))
    err=torch.zeros(k,dtype=cross.dtype,device=device)
    for lo in range(0,q.shape[0],row_chunk):
        hi=min(lo+row_chunk,q.shape[0])
        diff=q[lo:hi].to(device=device,dtype=cross.dtype)@cross-rows(packet,lo,hi).to(device)
        err+=diff.square().sum(0)
    return float(err.sqrt().max())
