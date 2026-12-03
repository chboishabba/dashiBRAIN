"""Weighted incoming-equitable refinement of the registered spike graph.
Classical equitable partitions / balanced synchrony; DASHI source weld.
CPU sparse preparation, exact integer dyadic sums of scaled IEEE weights.
No dense neuron-square; bounded approximate cuts carry explicit defects.
"""
import math
import numpy as np
import scipy.sparse as sp
import torch

def canonical(keys):
    lookup={};out=[]
    for k in keys:
        if k not in lookup:lookup[k]=len(lookup)
        out.append(lookup[k])
    return np.asarray(out,dtype=np.int64)

def dyadic(w):
    """Common binary unit, exact signed int64 coefficients, guarded total."""
    w=np.asarray(w,dtype=np.float64)
    if w.ndim!=1 or not np.isfinite(w).all():raise ValueError("finite weights")
    nz=w!=0
    if not nz.any():return np.zeros(len(w),dtype=np.int64),0
    mant,ex=np.frexp(w[nz])
    sig=np.ldexp(mant,53).astype(np.int64)
    # Strip common powers of two from each significand.
    mag=np.abs(sig)
    low=mag & -mag
    shift=np.frexp(low.astype(np.float64))[1]-1
    sig=np.right_shift(sig,shift)
    exp=ex.astype(np.int64)-53+shift
    unit=int(exp.min());delta=exp-unit
    if int(delta.max())>61 or np.any(np.ldexp(np.abs(sig).astype(np.float64),delta)>2**61):
        raise ValueError("dyadic integer budget")
    v=np.left_shift(sig,delta)
    # Conservative total absolute mass check, even before sparse summation.
    if len(v)*int(np.abs(v).max())>=2**62:
        raise ValueError("guarded int64 sum budget")
    out=np.zeros(len(w),dtype=np.int64);out[nz]=v
    if not np.array_equal(np.ldexp(out.astype(np.float64),unit),w):raise AssertionError("dyadic reconstruction")
    return out,unit

def incoming(src,dst,w,colour,n,k):
    a=sp.coo_matrix((w,(dst,colour[src])),shape=(n,k),dtype=np.int64).tocsr()
    a.sum_duplicates();a.eliminate_zeros();a.sort_indices()
    return a

def row(a,j):
    lo,hi=a.indptr[j:j+2]
    return a.indices[lo:hi].astype("<i8",copy=False).tobytes(),a.data[lo:hi].astype("<i8",copy=False).tobytes()

def refine(ptr,dst,w,ports,pop,*,max_rounds=32,progress=None,cut_depth=None):
    """Ports are per-neuron sorted multisets of (feature, exact gain word).
    Preserves population labels incl -1 and both nonnegative edge channels.
    Exact mode refuses unfinished refinement; cut_depth admits a bounded coarse cut.
    """
    ptr=np.asarray(ptr,dtype=np.int64);dst=np.asarray(dst,dtype=np.int64)
    n=len(ptr)-1;pop=np.asarray(pop,dtype=np.int64)
    if (n<1 or ptr[0]!=0 or ptr[-1]!=len(dst) or np.any(np.diff(ptr)<0)
            or np.any((dst<0)|(dst>=n)) or len(w)!=len(dst) or len(ports)!=n
            or pop.shape!=(n,) or np.any(pop< -1) or not 1<=max_rounds<=256):
        raise ValueError("source partition carrier")
    if cut_depth is not None and (type(cut_depth)is not int or not 0<=cut_depth<=max_rounds):
        raise ValueError('bounded registered cut depth')
    ints,unit=dyadic(w);src=np.repeat(np.arange(n,dtype=np.int64),np.diff(ptr))
    plus=np.maximum(ints,0);minus=np.maximum(-ints,0)
    colour=canonical((int(pop[j]),tuple(ports[j])) for j in range(n));sizes=[int(colour.max())+1]
    stable=False
    for rnd in range(max_rounds+1):
        k=sizes[-1]
        a=incoming(src,dst,plus,colour,n,k);b=incoming(src,dst,minus,colour,n,k)
        new=canonical((int(colour[j]),row(a,j),row(b,j)) for j in range(n))
        stable=np.array_equal(colour,new)
        if stable or (cut_depth is not None and rnd==cut_depth):break
        if rnd==max_rounds:raise RuntimeError('unfinished equitable refinement; no quotient published')
        sizes.append(int(new.max())+1)
        if progress:progress(rnd+1,sizes[-1])
        colour=new
    first=np.full(k,n,dtype=np.int64);np.minimum.at(first,colour,np.arange(n))
    mult=np.bincount(colour,minlength=k)
    # Exact mode has identical rows; coarse mode keeps representative rows and a defect. Build
    # pre-block -> post-block CSR; retain positive/negative duplicates.
    ar=a[first].tocoo();br=b[first].tocoo()
    rs=np.concatenate((ar.col,br.col)).astype(np.int64)
    cs=np.concatenate((ar.row,br.row)).astype(np.int64)
    v=np.concatenate((ar.data,-br.data))
    order=np.lexsort((v<0,cs,rs));rs=rs[order];cs=cs[order];v=v[order]
    qw=np.ldexp(v.astype(np.float64),unit)
    if np.any(np.abs(v)>2**53) or not np.array_equal(np.ldexp(qw,-unit).astype(np.int64),v):
        raise ValueError("quotient weight exact binary64 budget")
    qp=np.r_[0,np.cumsum(np.bincount(rs,minlength=k))].astype(np.int64)
    out=dict(colour=colour,representatives=first,multiplicity=mult,ptr=qp,dst=cs,weights=qw,
        integer_weights=v,unit=unit,classes=sizes,population=pop[first],source_nodes=n,source_edges=len(dst),stable=stable)
    if cut_depth is not None:
        out.update(defect_packet(a,b,colour,first,mult,unit))
    return out

def port_words(model,ids,dtype):
    lookup={v:i for i,v in enumerate(ids)}
    if len(lookup)!=len(ids):raise ValueError("unique source IDs")
    ports=[[] for _ in ids]
    for p in model["ports"]:
        feature=p["feature"]
        if type(feature)is not int or not 0<=feature<model["sensor_dim"]:raise ValueError("sensory feature")
        value=float(torch.tensor(p["gain_mv"],dtype=dtype))
        if not math.isfinite(value):raise ValueError("finite port gain")
        ports[lookup[p["neuron_id"]]].append((feature,value.hex()))
    # Preserve order as a conservative extra constraint on float reduction.
    return ports

def compile_registered(model,graph,pop,max_rounds=32,progress=None,cut_depth=None):
    from .malecns_spike_source import registered_engine
    e,addr,feat,gain,ids=registered_engine(model,graph,"cpu")
    ports=port_words(model,ids,e.w.dtype)
    q=refine(e.ptr.numpy(),e.dst.numpy(),e.w.numpy(),ports,pop,max_rounds=max_rounds,progress=progress,cut_depth=cut_depth)
    address=[];feature=[];gains=[]
    for i,j in enumerate(q["representatives"]):
        for f,v in ports[j]:
            address.append(i);feature.append(f);gains.append(float.fromhex(v))
    out={k:torch.from_numpy(v.copy()) if isinstance(v,np.ndarray) else v for k,v in q.items()}
    out.update(schema="malecns.spike-equitable.v1" if cut_depth is None else "malecns.spike-defect-cut.v1",addr=torch.tensor(address,dtype=torch.long),
        feat=torch.tensor(feature,dtype=torch.long),gain=torch.tensor(gains,dtype=torch.float64),
        real_arithmetic_only=True,floating_point_certified=False)
    return out

def open_quotient(model,q,device):
    from .malecns_spike_source import SpikeSource
    if q["schema"]!="malecns.spike-equitable.v1":raise ValueError("registered quotient")
    e=SpikeSource(q["ptr"].to(device),q["dst"].to(device),q["weights"].to(device),**model["lif"])
    return e,q["addr"].to(device),q["feat"].to(device),q["gain"].to(device)


def defect_packet(a,b,colour,first,mult,unit):
    """For each target block/source block, max individual channel defect.
    Missing sparse entries are zero, not missing data. Separate positive
    and negative channels; summing their maxima is conservative for net
    current. Exact integer arithmetic under the existing dyadic budget.
    """
    k=len(first)
    def envelope(mat):
        x=mat.tocoo()
        dst=colour[x.row];src=x.col;v=x.data
        if not len(v):return sp.csr_matrix((k,k),dtype=np.int64)
        order=np.lexsort((src,dst));dst=dst[order];src=src[order];v=v[order]
        starts=np.r_[0,np.flatnonzero((dst[1:]!=dst[:-1])|(src[1:]!=src[:-1]))+1]
        d=dst[starts];s=src[starts]
        count=np.diff(np.r_[starts,len(v)])
        lo=np.minimum.reduceat(v,starts);hi=np.maximum.reduceat(v,starts)
        lo=np.where(count==mult[d],lo,0)
        rep=np.asarray(mat[first[d],s]).reshape(-1)
        r=np.maximum(hi-rep,rep-lo)
        q=sp.coo_matrix((r,(s,d)),shape=(k,k),dtype=np.int64).tocsr()
        q.eliminate_zeros();q.sort_indices()
        return q
    r=envelope(a)+envelope(b);r.eliminate_zeros();r.sort_indices()
    if np.any(r.data<0) or np.any(r.data>2**53):raise ValueError("exact defect word budget")
    w=np.ldexp(r.data.astype(np.float64),unit)
    if not np.array_equal(np.ldexp(w,-unit).astype(np.int64),r.data):raise ValueError("defect conversion")
    return dict(defect_ptr=r.indptr.astype(np.int64),defect_dst=r.indices.astype(np.int64),
        defect_weights=w,defect_integer_weights=r.data.copy())
