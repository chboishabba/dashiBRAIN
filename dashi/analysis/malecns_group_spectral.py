"""Graph-chart group spectral execution for the pinned MaleCNS teacher.

Johl Brown: rotational memory-code proposal. DASHI: graph chart, signed
residual budget and runtime synthesis. Classical finite group characters,
Fourier convolution and induced norms retain original mathematics attribution.
Source claims and formal links: docs/malecns_spectral_attribution_execution_20261202.md.
No biological memory claim.
"""
from dataclasses import dataclass
import math
import torch
from .malecns_rotational_codec import _words, source_action
from .malecns_e8_teacher import e8_round


def graph_order(rows, cols, weights, n, snapshots=None):
    """Deterministic feature chart, not a proven optimal graph partition.

    Use only the frozen source graph/trained weights and optional train-only
    snapshots. Callers own the split receipt. No labels are used.
    """
    degree = weights.new_zeros((4,n),dtype=torch.float64)
    w=weights.double()
    degree[0].index_add_(0,rows,torch.ones_like(w))
    degree[1].index_add_(0,cols,torch.ones_like(w))
    degree[2].index_add_(0,rows,w)
    degree[3].index_add_(0,cols,w)
    # Neighborhood context uses sparse edges, no n-by-n matrix.
    neighbor=torch.zeros_like(degree[0])
    neighbor.index_add_(0,rows,degree[1,cols])
    neighbor/=degree[0].clamp_min(1)
    features=[degree[0],degree[1],degree[2],degree[3],neighbor]
    if snapshots is not None:
        if snapshots.ndim!=2 or snapshots.shape[0]!=n or snapshots.device!=weights.device or not torch.isfinite(snapshots).all():
            raise ValueError("aligned train snapshots required")
        features += [snapshots.double().mean(1),snapshots.double().square().mean(1)]
    order=torch.arange(n,device=rows.device)
    for f in reversed(features):
        order=order[torch.argsort(f[order],stable=True)]
    return order


def _shift(r,c,group,q):
    if group=="c3xc3":
        return ((r//3-c//3)%3)*3+(r%3-c%3)%3
    return (r-c)%q


def _key(rows,cols,n,group,q):
    blocks=(n+q-1)//q
    return ((rows//q)*blocks+cols//q)*q+_shift(rows%q,cols%q,group,q)


@dataclass
class GroupCodec:
    n: int
    group: str
    q: int
    order: torch.Tensor
    rows: torch.Tensor
    cols: torch.Tensor
    keys: torch.Tensor
    coeff: torch.Tensor
    residual_ids: torch.Tensor
    residual_words: torch.Tensor
    residual_base: torch.Tensor
    fibre_keys: torch.Tensor
    fibre_index: torch.Tensor
    fibre_mass: torch.Tensor

    def base_weights(self):
        k=_key(self.rows,self.cols,self.n,self.group,self.q)
        b=self.coeff.new_zeros(k.shape)
        if self.keys.numel():
            idx=torch.searchsorted(self.keys,k)
            safe=idx.clamp(max=self.keys.numel()-1)
            ok=(idx<self.keys.numel())&(self.keys[safe]==k)
            b[ok]=self.coeff[safe[ok]]
        return b

    def reopen(self):
        b=self.base_weights()
        b[self.residual_ids]=self.residual_words
        return self.order[self.rows],self.order[self.cols],b

    def tensor_bytes(self):
        return sum(v.numel()*v.element_size() for v in vars(self).values() if isinstance(v,torch.Tensor))

    def select(self,x,budget):
        """Real-arithmetic infinity-norm bound via block-pair residual mass.

        Sum of omitted bounds upper-bounds every output coordinate, for
        the supplied state. FP rounding is not certified by this diagnostic.
        """
        if budget<0 or not math.isfinite(budget):
            raise ValueError("finite nonnegative budget")
        if not self.fibre_keys.numel():
            return torch.empty(0,device=x.device,dtype=torch.bool),0.
        q=self.q; blocks=(self.n+q-1)//q
        padded=torch.cat((x,x.new_zeros((blocks*q-self.n,x.shape[1]))),0)
        peak=padded.reshape(blocks,q,-1).abs().amax((1,2)).double()
        bound=self.fibre_mass*peak[self.fibre_keys%blocks]
        if not torch.isfinite(bound).all():
            raise ValueError("nonfinite residual bound")
        order=torch.argsort(bound,stable=True)
        omit=bound[order].cumsum(0)<=budget
        keep=torch.ones_like(omit)
        keep[order[omit]]=False
        return keep,float(bound[~keep].sum())

    def action_chart(self,x,*,budget=0.,chunk=16384,all_residual=False):
        """Complete group translations via characters, cold residuals on demand.

        Input/output in chart order; nonlinear step may decode locally.
        No dense node-square or block-pair matrix. Full dimension retained.
        """
        if x.ndim!=2 or x.shape[0]!=self.n or x.device!=self.rows.device or x.dtype!=self.coeff.dtype or chunk<1:
            raise ValueError("state carrier")
        q=self.q; blocks=(self.n+q-1)//q
        pad=blocks*q-self.n
        xb=torch.cat((x,x.new_zeros((pad,x.shape[1]))),0).reshape(blocks,q,-1)
        if self.group=="c3xc3":
            xf=torch.fft.fftn(xb.reshape(blocks,3,3,-1),dim=(1,2)).reshape(blocks,q,-1)
        else:
            xf=torch.fft.fft(xb,dim=1)
        yf=torch.zeros_like(xf)
        freq=torch.arange(q,device=x.device,dtype=torch.long)
        for i in range(0,self.keys.numel(),chunk):
            k=self.keys[i:i+chunk]; shift=k%q
            if self.group=="c3xc3":
                angle=((shift[:,None]//3)*(freq[None,:]//3)+(shift[:,None]%3)*(freq[None,:]%3)).to(x.dtype)*(-2*math.pi/3)
            else:
                angle=(shift[:,None]*freq[None,:]).to(x.dtype)*(-2*math.pi/q)
            phase=torch.polar(torch.ones_like(angle),angle)
            yf.index_add_(0,k//q//blocks,self.coeff[i:i+chunk,None,None]*phase[:,:,None]*xf[k//q%blocks])
        if self.group=="c3xc3":
            y=torch.fft.ifftn(yf.reshape(blocks,3,3,-1),dim=(1,2)).real.reshape(blocks*q,-1)[:self.n].contiguous()
        else:
            y=torch.fft.ifft(yf,dim=1).real.reshape(blocks*q,-1)[:self.n].contiguous()
        if all_residual:
            keep=torch.ones_like(self.fibre_keys,dtype=torch.bool); omitted=0.
        else:
            keep,omitted=self.select(x,budget)
        ids=torch.nonzero(keep[self.fibre_index],as_tuple=False).flatten()
        for i in range(0,ids.numel(),chunk):
            j=ids[i:i+chunk]; e=self.residual_ids[j]
            delta=self.residual_words[j]-self.residual_base[j]
            y.index_add_(0,self.rows[e],delta[:,None]*x[self.cols[e]])
        return y,omitted,int(keep.sum()),int(ids.numel())

    def action(self,x,**kw):
        y,b,k,e=self.action_chart(x[self.order],**kw)
        out=torch.empty_like(y);out[self.order]=y
        return out,b,k,e


@torch.no_grad()
def fit_group(rows,cols,weights,n,group="c3xc3",order=None):
    groups={"c2":2,"c3":3,"c8":8,"c9":9,"c3xc3":9}
    if group not in groups or n<1 or rows.dtype!=torch.long or cols.dtype!=torch.long:
        raise ValueError("group/source")
    if rows.ndim!=1 or rows.shape!=cols.shape or rows.shape!=weights.shape or rows.device!=cols.device or rows.device!=weights.device:
        raise ValueError("aligned source edges")
    _words(weights)
    if not torch.isfinite(weights).all() or not ((rows>=0)&(rows<n)&(cols>=0)&(cols<n)).all() or torch.unique(rows*n+cols).numel()!=rows.numel():
        raise ValueError("finite simple directed carrier required")
    q=groups[group]; blocks=(n+q-1)//q
    if order is None:order=torch.arange(n,device=rows.device)
    if order.shape!=(n,) or order.dtype!=torch.long or order.device!=rows.device or not torch.equal(order.sort().values,torch.arange(n,device=rows.device)):
        raise ValueError("chart permutation")
    inv=torch.empty_like(order);inv[order]=torch.arange(n,device=rows.device)
    r=inv[rows];c=inv[cols]
    key=_key(r,c,n,group,q)
    idx=torch.argsort(key,stable=True)
    keys,count=torch.unique_consecutive(key[idx],return_counts=True)
    starts=count.cumsum(0)-count
    full=count==q
    # Use first weight per complete orbit: source word stable, no averaging.
    coeff=weights[idx[starts[full]]].clone()
    empty=rows.new_empty(0); ew=weights.new_empty(0)
    codec=GroupCodec(n,group,q,order.clone(),r,c,keys[full],coeff,empty,ew,ew,empty,empty,ew.double())
    base=codec.base_weights()
    ids=torch.nonzero(_words(base)!=_words(weights),as_tuple=False).flatten()
    rb=base[ids].clone();rw=weights[ids].clone()
    if not torch.isfinite(rw-rb).all():
        raise ValueError("unrepresentable floating residual action")
    pair=(r[ids]//q)*blocks+c[ids]//q
    pairs,fi=torch.unique(pair,sorted=True,return_inverse=True)
    mass=torch.zeros(pairs.shape,device=weights.device,dtype=torch.float64)
    mass.index_add_(0,fi,(rw.double()-rb.double()).abs())
    codec.residual_ids=ids;codec.residual_words=rw;codec.residual_base=rb
    codec.fibre_keys=pairs;codec.fibre_index=fi;codec.fibre_mass=mass
    return codec


def choose_chart(rows,cols,w,n,group="c3xc3",snapshots=None):
    """Compare identity and graph chart using weight storage only, not test tasks."""
    best=None; metrics=[]
    for label,order in [("identity",None),("graph",graph_order(rows,cols,w,n,snapshots))]:
        c=fit_group(rows,cols,w,n,group,order)
        score=(c.tensor_bytes(),float(c.fibre_mass.sum()))
        metrics.append(dict(chart=label,tensor_bytes=score[0],residual_mass=score[1],orbits=c.keys.numel()))
        if best is None or score<best[0]:best=(score,label,c)
    return best[2],best[1],metrics


@torch.no_grad()
def rollout(codec,drive,*,steps,alpha,budget=0.,all_residual=False,e8_scale=None,chunk=16384,readout=None,callback=None,source_norm=None):
    """Full-dimensional group-spectral recurrent executor.

    Real-space pointwise tanh is an exact local decode of nonlinear coupling,
    not a truncated polynomial. E8 projection is a separate optional control.
    Reports analytical omission-bound recurrence (excluding FP errors).
    readout receives source-order state; no teacher weights used in executor.
    """
    if steps<1 or not 0<alpha<=1 or drive.ndim!=2 or drive.shape[0]!=codec.n:
        raise ValueError("source dynamics")
    if source_norm is not None and (source_norm<0 or not math.isfinite(source_norm)):
        raise ValueError("source norm")
    if e8_scale is not None and codec.q!=8:
        raise ValueError("E8 control requires 8-coordinate chart")
    x=torch.zeros_like(drive);d=drive[codec.order]; receipts=[]; outs=[]; bound=0.
    for t in range(steps):
        a,omitted,nf,ne=codec.action_chart(x,budget=budget,all_residual=all_residual,chunk=chunk)
        x=(1-alpha)*x+alpha*torch.tanh(a+d)
        quant=0.
        if e8_scale is not None:
            pad=(-codec.n)%8
            z=e8_round(torch.cat((x,x.new_zeros((pad,x.shape[1]))),0),e8_scale)[:codec.n]
            quant=float((z-x).abs().max());x=z
        if source_norm is not None:bound=((1-alpha)+alpha*source_norm)*bound+alpha*omitted+quant
        s=torch.empty_like(x);s[codec.order]=x
        if readout is not None:outs.append(readout(s))
        receipt=dict(step=t+1,omitted_action_bound=omitted,opened_fibres=nf,opened_edges=ne,
                     e8_defect=quant,analytic_state_bound=bound if source_norm is not None else None)
        receipts.append(receipt)
        if callback is not None:callback(receipt)
    return s,outs,receipts
