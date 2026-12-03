"""Fixed-basis source inverse for C=(WQ)_J and D=(WQ)_S.
Support is fixed; all existing source edge addresses preserved. A bounded
native projected solve may refuse a feasible target; refusal is UNKNOWN.
The result is a candidate effective-weight overlay, NOT an upstream theta
checkpoint or a proof of full nonlinear trajectory equivalence.
"""
import math,time
import torch

@torch.no_grad()
def solve_row(q,old,target,*,max_delta,tolerance,iterations,deadline=None):
    if (q.ndim!=2 or old.shape!=(q.shape[0],) or target.shape!=(q.shape[1],)
        or q.device!=old.device or q.device!=target.device
        or not old.is_floating_point() or not all(bool(torch.isfinite(x).all()) for x in (q,old,target))
        or not math.isfinite(max_delta) or max_delta<0 or not math.isfinite(tolerance) or tolerance<0
        or type(iterations)is not int or not 1<=iterations<=4096):
        raise ValueError("registered bounded inverse")
    X=q.double();w=old.double();target=target.double()
    lo=torch.maximum(w-max_delta,torch.where(w>=0,torch.zeros_like(w),torch.full_like(w,-float("inf"))))
    hi=torch.minimum(w+max_delta,torch.where(w<=0,torch.zeros_like(w),torch.full_like(w,float("inf"))))
    # Zero entries remain zero; a nonzero source edge may be reduced to zero
    # but never change sign or create a new support address.
    lo=torch.where(w==0,0.,lo);hi=torch.where(w==0,0.,hi)
    L=float(X.square().sum())
    z=w.clone();best=w.clone();err=float((X.T@w-target).abs().max())
    attempts=0
    if not math.isfinite(L) or not math.isfinite(err):raise ValueError("finite row geometry")
    # Frobenius norm squared upper-bounds the Lipschitz constant.
    for i in range(iterations):
        if err<=tolerance or L==0:break
        if deadline is not None and time.monotonic()>=deadline:raise TimeoutError("unpaid row solve")
        z=(z-X@(X.T@z-target)/L).clamp(lo,hi)
        # Pay actual source dtype words, not the unrounded optimizer state.
        word=z.to(old.dtype).double()
        admissible=bool((word>=lo).all() and (word<=hi).all())
        residual=float((X.T@word-target).abs().max());attempts=i+1
        if admissible and residual<err:err=residual;best=word.clone()
    word=best.to(old.dtype)
    return word,dict(accepted=err<=tolerance,max_error=err,iterations=attempts,
        changed=int((word!=old).sum()),max_delta_observed=float((word.double()-w).abs().max()) if w.numel() else 0.,
        source_dtype=str(old.dtype),floating_point_certified=False,
        feasibility_certified=False)

def merge_targets(sites,sensors,C,D,tolerance):
    if C.ndim!=2 or D.ndim!=2 or C.shape[1]!=D.shape[1] or len(sites)!=len(C) or len(sensors)!=len(D):
        raise ValueError("complete sampled rows and sensor rows")
    if not all(bool(torch.isfinite(v).all()) for v in (C,D)):
        raise ValueError("finite targets")
    rows={}
    for addresses,values in ((sites,C),(sensors,D)):
        for j,v in zip(addresses,values):
            j=int(j)
            if j in rows:
                # Choose midpoint only if both targets admit it. The final
                # row receipt still checks EACH original target separately.
                if float((rows[j][0]-v).abs().max())>2*tolerance:
                    raise ValueError("inconsistent duplicate source row")
                rows[j].append(v)
            else:rows[j]=[v]
    return rows
