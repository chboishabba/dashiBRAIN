import pytest
import torch
from dashi.analysis.malecns_persistent_spectral import PersistentSpectral
from dashi.analysis.malecns_rotational_codec import source_action

def case(group):
    n=28;g=torch.Generator().manual_seed(19)
    r,c=torch.nonzero(torch.rand(n,n,generator=g)<.08,as_tuple=True)
    w=torch.randn(len(r),generator=g,dtype=torch.float64)*.1
    d=torch.randn(n,2,generator=g,dtype=w.dtype)
    p=torch.zeros(2,n,dtype=w.dtype);p[0,0]=1;p[1,1]=-.5
    env=w.abs()+.3
    cache=PersistentSpectral(r,c,w,n,p,env,steps=4,readout_steps=2,alpha=.3,group=group,identity="fixture")
    return cache,d

def reference(c,d):
    x=torch.zeros_like(d);y=torch.zeros(c.ports.shape[0],d.shape[1],dtype=d.dtype)
    for t in range(c.steps):
        x=(1-c.alpha)*x+c.alpha*torch.tanh(source_action(c.rows,c.cols,c.w,x)+d)
        if t>=c.steps-c.readout_steps:y+=c.ports@x/c.readout_steps
    return y

@pytest.mark.parametrize("group",["c2","c3","c8","c9","c3xc3"])
def test_cache_update_persist(group,tmp_path):
    c,d=case(group)
    torch.testing.assert_close(c.run(d),reference(c,d),atol=1e-12,rtol=1e-12)
    before=c.operators.clone()
    ids=c.active_ids[:1];v=c.w[ids]+.02
    receipt=c.update(ids,v,expected_version=0)
    assert receipt["rebuilt_pairs"]==1
    keep=torch.arange(c.keys.numel())!=c.edge_slot[ids[0]]
    assert torch.equal(c.operators[keep],before[keep])
    torch.testing.assert_close(c.run(d),reference(c,d),atol=1e-12,rtol=1e-12)
    with pytest.raises(ValueError):c.update(ids,v,expected_version=0)
    with pytest.raises(ValueError):c.update(ids,c.envelope[ids]+1,expected_version=1)
    path=tmp_path/"cache.pt";sha=c.save(path)
    z=PersistentSpectral.load(path,sha,identity="fixture",device="cpu")
    torch.testing.assert_close(z.run(d),c.run(d))
    assert z.version==1
    with pytest.raises(ValueError):PersistentSpectral.load(path,sha,identity="wrong",device="cpu")

def test_learning():
    c,d=case("c3xc3")
    target=c.run(d).detach()+.03
    old=c.w.clone();loss=(c.run(d)-target).square().mean()
    rec=c.learning_step(d,target,.1,expected_version=0)
    assert rec["changed_edges"]>0
    assert (c.run(d)-target).square().mean()<loss
    assert torch.equal(old[c.edge_slot<0],c.w[c.edge_slot<0])
    torch.testing.assert_close(c.run(d),reference(c,d),atol=1e-12,rtol=1e-12)
