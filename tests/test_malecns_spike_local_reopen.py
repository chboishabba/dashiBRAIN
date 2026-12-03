"""Regression of restart-free source recovery, not actual anatomy."""
import numpy as np
import torch
from scipy.sparse import csr_matrix
from dashi.analysis.malecns_spike_equitable import refine
from dashi.analysis.malecns_spike_defect_cut import pack_rows,SharedSpikeSource,CurrentDefectCut
from dashi.analysis.malecns_spike_source import SpikeSource
from dashi.analysis.malecns_spike_local_reopen import PaidHistory,promote
import pytest

def test_paid_word_local_promotion():
    rng=np.random.default_rng(369)
    kw=dict(dt=.001,tau_m=.02,tau_s=.005,threshold=1.5,delay_ticks=2,refractory_ticks=2,chunk=7)
    promotions=0
    for trial in range(24):
        k=4;m=3;n=k*m;pop=np.repeat(np.arange(k),m)
        A=np.zeros((n,n))
        for b in range(k):
            for c in range(k):
                for j in range(c*m,(c+1)*m):A[b*m+rng.integers(m),j]=rng.integers(-4,5)/8
        a=csr_matrix(A);ports=[[] for _ in pop]
        def packet(q,prefix):
            return pack_rows(*(torch.from_numpy(q[prefix+key]) for key in ("ptr","dst","weights")))
        def engine(q):
            e=SharedSpikeSource(packet(q,""),"cpu",**kw)
            return CurrentDefectCut(e,SharedSpikeSource(packet(q,"defect_"),"cpu",**kw))
        q=refine(a.indptr,a.indices,a.data,ports,pop,cut_depth=0)
        f=SpikeSource(torch.tensor(a.indptr,dtype=torch.long),torch.tensor(a.indices,dtype=torch.long),torch.tensor(a.data),**kw)
        c=engine(q);x=f.reset();y=c.reset();h=PaidHistory(c.center.n)
        fine=refine(a.indptr,a.indices,a.data,ports,np.arange(n),cut_depth=0)
        # Test both a requested early promotion and naturally refused cuts.
        for tick in range(90):
            u=torch.from_numpy(rng.uniform(10,45,k))[pop]
            nxt,gi,_=c.step(y,u[q["representatives"]],history=h)
            if (nxt is None or tick==24) and len(q["multiplicity"])<n:
                if nxt is not None:
                    fi,_=f.step(x,u);y=nxt
                # No source step was taken at a refused boundary.
                z,hh,rec=promote(c.center,y,h,q,fine,a.indptr,a.indices,a.data)
                assert z["tick"]==x["tick"]==hh.tick
                for key in ("v","g","ring","refractory"):
                    torch.testing.assert_close(z[key],x[key][...,fine["representatives"]],atol=2e-11,rtol=0)
                assert not z["v_radius"].any() and not z["g_radius"].any()
                q,c,y,h=fine,engine(fine),z,hh;promotions+=1
                if nxt is not None:continue
                nxt,gi,_=c.step(y,u[q["representatives"]],history=h)
            assert nxt is not None
            fi,_=f.step(x,u);y=nxt
            fired=torch.zeros(n,dtype=torch.bool);fired[fi]=True
            small=torch.zeros(c.center.n,dtype=torch.bool);small[gi]=True
            assert torch.equal(fired,small[q["colour"]])
            assert h.tick==x["tick"]==y["tick"]
    assert promotions==24

def test_history_budget_refuses_before_append():
    h=PaidHistory(9,budget=4);z=torch.zeros(9,dtype=torch.bool)
    h.append(z,z);assert h.bytes==4
    with pytest.raises(MemoryError):h.append(z,z)
    assert h.tick==1
