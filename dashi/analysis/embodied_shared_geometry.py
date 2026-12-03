"""Train-only paired shared/private spectral geometry.

DASHI bridge: independent view PCA + paired SVD/CCA-style whitened alignment,
not the Balestriero/LeCun JEPA theorem or Stanford Plato's Key implementation.
Original source authors retain credit. Exact residual words remain source
authority; fit is a diagnostic, not evidence of functional transfer.
"""
import torch
from .malecns_rotational_codec import _words

def _basis(x,rank):
    m=x.mean(0);u,s,v=torch.linalg.svd(x-m,full_matrices=False)
    if rank<1 or rank>min(x.shape) or s[rank-1]<=s[0]*1e-8:raise ValueError("rank")
    return m,v[:rank].T,s[:rank]/(x.shape[0]-1)**.5

def fit(fly,lila,events,families,*,rank):
    if fly.dtype not in (torch.float32,torch.float64) or lila.dtype!=fly.dtype or lila.device!=fly.device or fly.ndim!=2 or lila.ndim!=2 or fly.shape[0]!=lila.shape[0] or fly.shape[0]<2 or len(events)!=fly.shape[0] or len(set(events))!=len(events) or len(families)!=len(events) or not (torch.isfinite(fly).all() and torch.isfinite(lila).all()):
        raise ValueError("paired finite train bank")
    fm,fq,fs=_basis(fly,rank);lm,lq,ls=_basis(lila,rank)
    a=((fly-fm)@fq)/fs;b=((lila-lm)@lq)/ls
    u,s,v=torch.linalg.svd(a.T@b/(len(events)-1))
    return dict(fm=fm,fq=fq,fs=fs,lm=lm,lq=lq,ls=ls,u=u,v=v.T,
                correlation=s,train_events=tuple(events),train_families=tuple(sorted(set(families))))

def encode(chart,x,side):
    if side not in ("f","l"):raise ValueError("side")
    m,q,s=(chart[side+k] for k in ("m","q","s"));rot=chart["u" if side=="f" else "v"]
    z=((x-m)@q/s)@rot
    base=((z@rot.T)*s)@q.T+m
    residual=x-base
    candidate=base+residual
    mismatch=_words(candidate).reshape(-1)!=_words(x).reshape(-1)
    idx=torch.nonzero(mismatch,as_tuple=False).flatten()
    # retain signed residual plus only the bitwise reconstruction exceptions.
    return dict(z=z,residual=residual,word_indices=idx,word_values=x.reshape(-1)[idx].detach().clone(),side=side)

def reopen(chart,p):
    side=p["side"];m,q,s=(chart[side+k] for k in ("m","q","s"));rot=chart["u" if side=="f" else "v"]
    base=((p["z"]@rot.T)*s)@q.T+m
    candidate=(base+p["residual"]).contiguous()
    candidate.view(-1)[p["word_indices"]]=p["word_values"]
    return candidate

def heldout(chart,fly,lila,events,families):
    if set(events)&set(chart["train_events"]) or set(families)&set(chart["train_families"]):raise ValueError("heldout family leakage")
    if fly.shape[0]!=lila.shape[0] or len(events)!=fly.shape[0] or len(set(events))!=len(events) or len(families)!=len(events):raise ValueError("paired bank")
    a=encode(chart,fly,"f");b=encode(chart,lila,"l")
    return dict(fly=a,lila=b,alignment_mse=float((a["z"]-b["z"]).square().mean()))
