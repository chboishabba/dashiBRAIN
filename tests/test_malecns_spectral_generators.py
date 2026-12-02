import pytest
import torch
from dashi.analysis.malecns_spectral_generators import GeneratorMemory
from dashi.analysis.malecns_rotational_codec import source_action,_words

def case(group,q):
    n=3*q+1
    rows=torch.tensor(list(range(q))+[0,q,2*q,3*q])
    cols=torch.tensor([q+i for i in range(q)]+[0,2*q,2*q,3*q])
    w=torch.tensor([.125]*(q-1)+[.25]+[-.125,.2,.1,-0.],dtype=torch.float64)
    # q=2 needs both words equal to admit a generator.
    if q==2:w[1]=w[0]
    p=torch.zeros(1,n,dtype=w.dtype);p[0,:q]=1/q
    c=GeneratorMemory(rows,cols,w,n,p,w.abs()+.5,steps=4,readout_steps=2,alpha=.3,group=group,identity="fixture")
    d=torch.arange(n*2,dtype=w.dtype).reshape(n,2)/n
    return c,d,w

def ref(c,d):
    x=torch.zeros_like(d);out=torch.zeros(1,d.shape[1],dtype=d.dtype)
    for t in range(c.steps):
        x=(1-c.alpha)*x+c.alpha*torch.tanh(source_action(c.rows,c.cols,c.weights(),x)+d)
        if t>=c.steps-c.readout_steps:out+=c.ports@x/c.readout_steps
    return out

@pytest.mark.parametrize("group,q",[("c2",2),("c3",3),("c8",8),("c9",9),("c3xc3",9)])
def test_generator_parity(group,q,tmp_path):
    c,d,w=case(group,q)
    assert c.gen.numel()==1
    assert torch.equal(_words(c.weights()),_words(w))
    torch.testing.assert_close(c.run(d),ref(c,d),atol=1e-12,rtol=1e-12)
    empty=torch.empty(0,dtype=torch.long)
    receipt=c.patch(torch.tensor([0]),c.gen+.01,empty,c.res[:0],expected_version=0)
    assert receipt["rebuilt_spectral_pairs"]==1
    torch.testing.assert_close(c.run(d),ref(c,d),atol=1e-12,rtol=1e-12)
    with pytest.raises(ValueError):c.patch(torch.tensor([0]),c.gen_limit+1,empty,c.res[:0],expected_version=1)
    with pytest.raises(ValueError):c.patch(torch.tensor([0]),c.gen,empty,c.res[:0],expected_version=0)
    path=tmp_path/"memory.pt";sha=c.save(path)
    z=GeneratorMemory.load(path,sha,identity="fixture",device="cpu")
    torch.testing.assert_close(z.run(d),c.run(d))
    assert z.version==1

def test_learning_and_exception():
    c,d,_=case("c3xc3",9)
    target=c.run(d).detach()+.04
    old_res=c.res.clone();old_gen=c.gen.clone()
    receipt=c.learn(d,target,.1,expected_version=0,learn_residual=False)
    assert receipt["changed_generators"]==1
    assert torch.equal(old_res,c.res)
    assert not torch.equal(old_gen,c.gen)
    assert (c.run(d)-target).square().mean()<receipt["loss"]
    torch.testing.assert_close(c.run(d),ref(c,d),atol=1e-12,rtol=1e-12)

def test_no_orbit():
    w=torch.tensor([.3],dtype=torch.float64);r=torch.tensor([0]);s=torch.tensor([1])
    p=torch.tensor([[1.,0.,0.]],dtype=w.dtype)
    c=GeneratorMemory(r,s,w,3,p,w.abs()+1,steps=3,readout_steps=1,alpha=.2)
    assert c.gen.numel()==0
    d=torch.ones(3,1,dtype=w.dtype)
    torch.testing.assert_close(c.run(d),ref(c,d))
    c.learn(d,c.run(d).detach()+.02,.1,expected_version=0)
    torch.testing.assert_close(c.run(d),ref(c,d))
