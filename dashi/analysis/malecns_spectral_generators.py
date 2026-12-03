"""Source-masked trainable group generators, not dense spectral pair caches.

Johl Brown: rotational memory proposal. DASHI: this directed residual codec
and learning implementation. Classical Fourier characters and circulant
algebra retain their prior-art attribution. See sibling P0 roadmap.
"""
import math
import os
from pathlib import Path
import torch
from .malecns_consumer_contraction import GROUPS, plan, positions, sites
from .malecns_persistent_spectral import _transform, file_sha
from .malecns_rotational_codec import _words
from .malecns_group_spectral import _shift


class GeneratorMemory:
    """Exact source-word initialisation; train generator + replacement words.

    Complete translation orbit with at least two identical source words
    admits a shared generator. Exceptional source words replace it, never
    create an anatomical edge. No dense q-by-q pair kernels are retained.
    Frozen source checkpoint is independent historical authority after learning.
    """
    @torch.no_grad()
    def __init__(self,rows,cols,w,n,ports,envelope,*,steps,readout_steps,alpha,group="c3xc3",budget=0.,identity=None):
        if group not in GROUPS or n<1 or rows.dtype!=torch.long or cols.dtype!=torch.long or rows.ndim!=1 or rows.shape!=cols.shape or rows.shape!=w.shape or w.shape!=envelope.shape:
            raise ValueError("source shape")
        if w.dtype not in (torch.float32,torch.float64) or envelope.dtype!=w.dtype or ports.dtype!=w.dtype or ports.ndim!=2 or ports.shape[1]!=n or any(t.device!=w.device for t in (rows,cols,ports,envelope)):
            raise ValueError("source device/dtype")
        if not torch.isfinite(w).all() or not torch.isfinite(envelope).all() or not torch.isfinite(ports).all() or not (envelope>=w.abs()).all() or not ((rows>=0)&(rows<n)&(cols>=0)&(cols<n)).all() or torch.unique(rows*n+cols).numel()!=rows.numel():
            raise ValueError("source/envelope")
        self.identity=identity;self.n=n;self.group=group;self.q=GROUPS[group]
        self.steps=steps;self.readout_steps=readout_steps;self.alpha=alpha;self.budget=budget;self.version=0
        self.rows=rows.clone();self.cols=cols.clone();self.ports=ports.clone()
        q=self.q;nb=(n+q-1)//q;self.nb=nb
        s=plan(rows,cols,envelope,n,ports.double().abs().sum(0),steps=steps,readout_steps=readout_steps,alpha=alpha,group=group,budget=budget)
        self.blocks=s.blocks;self.debt=s.debt
        pairs=(rows//q)*nb+cols//q
        unique,pid=torch.unique(pairs,sorted=True,return_inverse=True)
        active=torch.zeros_like(unique,dtype=torch.bool);prev=rows.new_empty(0)
        for cur in self.blocks:
            _,dk=positions(cur,unique//nb);_,sk=positions(prev,unique%nb)
            active|=dk&sk;prev=cur
        active_edge=active[pid]
        self.cold_ids=torch.nonzero(~active_edge,as_tuple=False).flatten();self.cold=w[self.cold_ids].clone()
        ae=torch.nonzero(active_edge,as_tuple=False).flatten()
        keys=pairs[ae]*q+_shift(rows[ae]%q,cols[ae]%q,group,q)
        # Choose the most frequent bitwise source word in each complete orbit.
        # Stable sorting by word then key provides deterministic tie ordering.
        words=_words(w[ae]);idx=torch.argsort(words,stable=True)
        idx=idx[torch.argsort(keys[idx],stable=True)]
        sk=keys[idx];sw=words[idx]
        starts=torch.ones_like(sk,dtype=torch.bool)
        if sk.numel()>1:starts[1:]=(sk[1:]!=sk[:-1])|(sw[1:]!=sw[:-1])
        first=torch.nonzero(starts,as_tuple=False).flatten()
        lengths=torch.diff(torch.cat((first,first.new_tensor([sk.numel()]))))
        uk,counts=torch.unique_consecutive(sk,return_counts=True)
        runkeys=sk[first]
        if uk.numel():
            rp=torch.searchsorted(uk,runkeys)
            maxcount=torch.zeros_like(uk).scatter_reduce_(0,rp,lengths,reduce="amax",include_self=True)
            eligible=(lengths==maxcount[rp])&(counts[rp]==q)&(lengths>=2)
            candidate=torch.nonzero(eligible,as_tuple=False).flatten()
            # First maximum run per orbit (ties have deterministic word order).
            ck=runkeys[candidate]
            keep=torch.ones_like(ck,dtype=torch.bool)
            if ck.numel()>1:keep[1:]=ck[1:]!=ck[:-1]
            chosen=candidate[keep]
        else:chosen=first
        self.gkeys=runkeys[chosen]
        self.gen=w[ae[idx[first[chosen]]]].clone()
        gi,has=positions(self.gkeys,keys)
        tied=torch.zeros_like(has)
        if self.gen.numel():tied[has]=_words(w[ae[has]])==_words(self.gen[gi[has]])
        self.tied_ids=ae[tied];self.tied_gen=gi[tied]
        self.res_ids=ae[~tied];self.res=w[self.res_ids].clone()
        self.res_gen=torch.full_like(self.res_ids,-1)
        self.res_gen[has[~tied]]=gi[~tied][has[~tied]]
        self.gen_limit=w.new_full(self.gen.shape,float("inf"))
        if self.gen.numel():self.gen_limit.scatter_reduce_(0,self.tied_gen,envelope[self.tied_ids],reduce="amin",include_self=True)
        self.res_limit=envelope[self.res_ids].clone()
        self.gpairs,self.gpair=torch.unique(self.gkeys//q,sorted=True,return_inverse=True)
        k=torch.arange(q,device=w.device)
        if group=="c3xc3":
            angle=((k[:,None]//3)*(k[None,:]//3)+(k[:,None]%3)*(k[None,:]%3)).to(w.dtype)*(-2*math.pi/3)
        else:angle=(k[:,None]*k[None,:]).to(w.dtype)*(-2*math.pi/q)
        self.phase=torch.polar(torch.ones_like(angle),angle)
        self.diag=self._diagonal(self.gen)
        if not torch.isfinite(self.diag).all():raise ValueError("overflow initial spectrum")
        exc=self.res_gen>=0
        if exc.any() and not torch.isfinite(self.res[exc]-self.gen[self.res_gen[exc]]).all():raise ValueError("overflow initial residual")
        self.transitions=[];prev=rows.new_empty(0)
        for cur in self.blocks:
            dst,dk=positions(cur,self.gpairs//nb);src,sk=positions(prev,self.gpairs%nb)
            p=torch.nonzero(dk&sk,as_tuple=False).flatten()
            dr,okd=positions(sites(cur,q),rows[self.res_ids])
            cr,oks=positions(sites(prev,q),cols[self.res_ids])
            ri=torch.nonzero(okd&oks,as_tuple=False).flatten()
            old,valid=positions(sites(prev,q),sites(cur,q))
            self.transitions.append((p,dst[p],src[p],ri,dr[ri],cr[ri],old,valid))
            prev=cur

    def _diagonal(self,g):
        d=self.phase.new_zeros((self.gpairs.numel(),self.q))
        return d.index_add(0,self.gpair,g[:,None]*self.phase[self.gkeys%self.q])

    def weights(self):
        """Reconstruct current source words in original order (not history)."""
        w=self.gen.new_empty(self.rows.shape)
        w[self.cold_ids]=self.cold;w[self.tied_ids]=self.gen[self.tied_gen];w[self.res_ids]=self.res
        return w

    def run(self,drive,*,gen=None,res=None,chunk=16384,return_key=False,callback=None):
        if drive.ndim!=2 or drive.shape[0]!=self.n or drive.dtype!=self.gen.dtype or drive.device!=self.gen.device or chunk<1:
            raise ValueError("drive")
        g=self.gen if gen is None else gen;r=self.res if res is None else res
        diagonal=self.diag if gen is None else self._diagonal(g)
        q=self.q;x=drive.new_zeros((0,q,drive.shape[1]));out=drive.new_zeros((self.ports.shape[0],drive.shape[1]))
        for t,(cur,tr) in enumerate(zip(self.blocks,self.transitions)):
            p,dst,src,ri,dr,cr,old,valid=tr
            ids=sites(cur,q);real=ids<self.n
            oldx=drive.new_zeros((ids.numel(),drive.shape[1]))
            xf=x.reshape(-1,drive.shape[1])
            if valid.any():oldx[valid]=xf[old[valid]]
            if p.numel():
                f=_transform(x,self.group,q)
                y=diagonal.new_zeros((cur.numel(),q,drive.shape[1]))
                for j in range(0,p.numel(),chunk):
                    s=slice(j,j+chunk)
                    y=y.index_add(0,dst[s],diagonal[p[s],:,None]*f[src[s]])
                act=_transform(y,self.group,q,True).real.reshape(-1,drive.shape[1])
            else:act=oldx.new_zeros(oldx.shape)
            for j in range(0,ri.numel(),chunk):
                s=slice(j,j+chunk);ix=ri[s];rg=self.res_gen[ix]
                v=r[ix]
                if g.numel():v=v-torch.where(rg>=0,g[rg.clamp_min(0)],torch.zeros_like(v))
                act=act.index_add(0,dr[s],v[:,None]*xf[cr[s]])
            d=drive.new_zeros(oldx.shape);d[real]=drive[ids[real]]
            z=((1-self.alpha)*oldx+self.alpha*torch.tanh(act+d))*real[:,None]
            x=z.reshape(-1,q,drive.shape[1])
            if t>=self.steps-self.readout_steps:out=out+self.ports[:,ids[real]]@z[real]/self.readout_steps
            if callback is not None:callback(dict(step=t+1,active_nodes=int(real.sum()),spectral_pairs=p.numel(),residual_edges=ri.numel(),step_debt=self.debt[t]))
        if return_key:return out,ids[real],z[real].T.contiguous()
        return out

    @torch.no_grad()
    def patch(self,gi,gv,ri,rv,*,expected_version):
        """Admit compact parameter replacements, update only affected spectra."""
        if expected_version!=self.version:raise ValueError("stale revision")
        for ids,v,old,limit in ((gi,gv,self.gen,self.gen_limit),(ri,rv,self.res,self.res_limit)):
            if ids.ndim!=1 or ids.dtype!=torch.long or ids.shape!=v.shape or ids.device!=old.device or v.device!=old.device or v.dtype!=old.dtype or torch.unique(ids).numel()!=ids.numel() or not ((ids>=0)&(ids<old.numel())).all() or not torch.isfinite(v).all() or not (v.abs()<=limit[ids]).all():
                raise ValueError("parameter patch exceeds envelope or shape")
        gc=_words(self.gen[gi])!=_words(gv);rc=_words(self.res[ri])!=_words(rv)
        gi=gi[gc];gv=gv[gc];ri=ri[rc];rv=rv[rc]
        gp=torch.unique(self.gpair[gi],sorted=True)
        # At most q generators per changed pair. Recompute from source
        # coefficient words, not cumulative floating delta drift.
        offsets=torch.arange(self.q,device=gi.device)
        keys=(self.gpairs[gp,None]*self.q+offsets).flatten()
        j,ok=positions(self.gkeys,keys)
        v=self.gen.new_zeros(keys.shape)
        if ok.any():
            v[ok]=self.gen[j[ok]]
            sorted_ids,perm=gi.sort();p,hit=positions(sorted_ids,j[ok])
            vv=v[ok];vv[hit]=gv[perm[p[hit]]];v[ok]=vv
        new=v.reshape(-1,self.q).to(self.phase.dtype)@self.phase
        # Exceptional replacements depend on generator for subtraction only.
        # Check all affected exception deltas before admission; otherwise a
        # finite source could overflow in its floating factorized evaluation.
        if self.res.numel():
            candidate_r=self.res[ri]
            candidate_g=self.gen
            if gi.numel():candidate_g=self.gen.index_copy(0,gi,gv)
            if ri.numel():candidate_r=rv
            mask=self.res_gen[ri]>=0
            if mask.any() and not torch.isfinite(candidate_r[mask]-candidate_g[self.res_gen[ri[mask]]]).all():raise ValueError("overflow residual")
            if gi.numel():
                affected=torch.isin(self.res_gen,gi)
                r=self.res[affected]
                rid=torch.nonzero(affected,as_tuple=False).flatten()
                ss,pp=ri.sort();at,hit=positions(ss,rid)
                if hit.any():r[hit]=rv[pp[at[hit]]]
                if not torch.isfinite(r-candidate_g[self.res_gen[affected]]).all():raise ValueError("overflow residual")
        if not torch.isfinite(new).all():raise ValueError("overflow spectrum")
        self.gen[gi]=gv;self.res[ri]=rv;self.diag[gp]=new;self.version+=1
        return dict(version=self.version,changed_generators=gi.numel(),changed_residuals=ri.numel(),rebuilt_spectral_pairs=gp.numel(),retained_spectral_pairs=self.gpairs.numel()-gp.numel())

    def learn(self,drive,target,lr,*,expected_version,loss_fn=None,learn_residual=True):
        """Learn generator coordinates themselves; no dense weight gradient."""
        if expected_version!=self.version or not math.isfinite(lr) or lr<=0:raise ValueError("learning policy")
        if not self.gen.numel() and not (learn_residual and self.res.numel()):raise ValueError("no trainable parameters")
        g=self.gen.detach().clone().requires_grad_(True)
        r=self.res.detach().clone().requires_grad_(learn_residual)
        y=self.run(drive,gen=g,res=r)
        loss=(y-target).square().mean() if loss_fn is None else loss_fn(y,target)
        if loss.ndim or not torch.isfinite(loss):raise ValueError("scalar finite loss")
        inputs=[g,r] if learn_residual else [g]
        grads=torch.autograd.grad(loss,inputs,allow_unused=True)
        gv=g.detach() if grads[0] is None else (g-lr*grads[0]).detach()
        rv=r.detach() if not learn_residual or grads[1] is None else (r-lr*grads[1]).detach()
        gi=torch.arange(g.numel(),device=g.device);ri=torch.arange(r.numel(),device=r.device)
        receipt=self.patch(gi,gv,ri,rv,expected_version=expected_version)
        return dict(loss=float(loss.detach()),**receipt)

    def tensor_bytes(self):
        def count(v):
            if isinstance(v,torch.Tensor):return v.numel()*v.element_size()
            if isinstance(v,(list,tuple)):return sum(map(count,v))
            return 0
        return sum(map(count,vars(self).values()))

    def save(self,path):
        p=Path(path);tmp=p.with_name(p.name+".tmp."+str(os.getpid()))
        p.parent.mkdir(parents=True,exist_ok=True)
        try:
            torch.save(dict(schema="malecns.generator.memory.v1",state=vars(self)),tmp)
            with tmp.open("rb") as f:os.fsync(f.fileno())
            os.link(tmp,p)
        finally:tmp.unlink(missing_ok=True)
        return file_sha(p)

    @classmethod
    def load(cls,path,sha,*,identity,device):
        if file_sha(path)!=sha:raise ValueError("checkpoint bytes")
        d=torch.load(path,map_location=device,weights_only=True)
        if d["schema"]!="malecns.generator.memory.v1" or d["state"]["identity"]!=identity:raise ValueError("identity")
        c=cls.__new__(cls);c.__dict__.update(d["state"]);return c
