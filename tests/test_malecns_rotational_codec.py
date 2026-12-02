import pytest
import torch
from dashi.analysis.malecns_rotational_codec import fit_rotational_codec,source_action,_words


@pytest.mark.parametrize("q",[2,3,8,9])
@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
def test_directed_orbit_and_irregular_reopen(q,dtype):
    n=2*q+1
    rows=torch.tensor(list(range(q))+[q,2*q,0])
    cols=torch.tensor([q+(i-1)%q for i in range(q)]+[0,q,0])
    w=torch.tensor([2.]*(q-1)+[3.,-1.,-0.,.125],dtype=dtype)
    c=fit_rotational_codec(rows,cols,w,n,q)
    assert c.orbit_keys.numel()==1
    assert torch.equal(_words(c.reopen()),_words(w))
    x=torch.arange(n*3,dtype=dtype).reshape(n,3)/8
    torch.testing.assert_close(c.action(x),source_action(rows,cols,w,x),atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(c.action(x,reopen=False),source_action(rows,cols,c.base_weights(),x),atol=1e-5,rtol=1e-5)
    assert c.tensor_bytes()>0


def test_duplicate_rejected():
    with pytest.raises(ValueError):
        fit_rotational_codec(torch.tensor([0,0]),torch.tensor([1,1]),torch.ones(2),2,2)


def test_no_complete_orbit_and_empty():
    for rows,cols,w in [(torch.tensor([0]),torch.tensor([1]),torch.tensor([-2.])),
                         (torch.empty(0,dtype=torch.long),torch.empty(0,dtype=torch.long),torch.empty(0))]:
        c=fit_rotational_codec(rows,cols,w,3,8)
        x=torch.ones((3,2))
        assert torch.equal(_words(c.reopen()),_words(w))
        torch.testing.assert_close(c.action(x),source_action(rows,cols,w,x))
