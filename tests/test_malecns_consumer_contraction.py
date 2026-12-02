import pytest
import torch
from dashi.analysis.malecns_consumer_contraction import contract
from dashi.analysis.malecns_rotational_codec import source_action

@pytest.mark.parametrize("group,q",[("c2",2),("c3",3),("c8",8),("c9",9),("c3xc3",9)])
def test_sparse_causal_cone(group,q):
    n=3*q+1
    r=torch.tensor([0,1,q,2*q,3*q])
    c=torch.tensor([1,q,q,2*q,3*q])
    w=torch.tensor([.2,-.3,.1,.5,.2],dtype=torch.float64)
    d=torch.arange(n*2,dtype=w.dtype).reshape(n,2)/n
    ports=torch.zeros(2,n,dtype=w.dtype);ports[0,0]=1;ports[1,1]=-.2
    x=torch.zeros_like(d);y=torch.zeros(2,2,dtype=w.dtype)
    for t in range(6):
        x=.7*x+.3*torch.tanh(source_action(r,c,w,x)+d)
        if t>=4:y+=ports@x/2
    for budget in (0.,.05,.5,3.):
        z,b,rec=contract(r,c,w,n,d,ports,steps=6,readout_steps=2,alpha=.3,group=group,budget=budget)
        assert b<=budget+1e-12
        assert float((z-y).abs().sum(0).max())<=b+1e-12
        if budget==0:
            torch.testing.assert_close(z,y,atol=1e-12,rtol=1e-12)
            assert any(s["active_nodes"]<n for s in rec)
