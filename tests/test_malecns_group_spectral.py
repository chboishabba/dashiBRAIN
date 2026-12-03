import pytest
import torch
from dashi.analysis.malecns_group_spectral import fit_group,choose_chart,rollout
from dashi.analysis.malecns_rotational_codec import source_action,_words


def fixture():
    # C3xC3 shift (1,2), not cyclic C9 shift. Arbitrarily relabel nodes.
    q=9;n=19
    order=torch.randperm(n,generator=torch.Generator().manual_seed(31))
    r=torch.tensor(list(range(q))+[0,18,9])
    c=torch.tensor([9+((i//3-1)%3)*3+(i%3-2)%3 for i in range(q)]+[0,0,18])
    w=torch.tensor([.125]*8+[.375,-.25,-0.,.5],dtype=torch.float64)
    return order[r],order[c],w,n,order


@pytest.mark.parametrize("group",["c2","c3","c8","c9","c3xc3"])
def test_group_parity(group):
    r,c,w,n,o=fixture()
    z=fit_group(r,c,w,n,group,o)
    rr,cc,ww=z.reopen()
    assert torch.equal(r,rr) and torch.equal(c,cc) and torch.equal(_words(w),_words(ww))
    x=torch.randn(n,4,dtype=w.dtype,generator=torch.Generator().manual_seed(9))
    y,b,_,_=z.action(x,all_residual=True)
    expected=source_action(r,c,w,x)
    torch.testing.assert_close(y,expected,atol=1e-12,rtol=1e-12)
    assert b==0
    for budget in (0.,.1,1.,100.):
        a,b,_,_=z.action(x,budget=budget)
        assert b<=budget+1e-12
        assert float((a-expected).abs().max())<=b+1e-12


def test_true_two_dimensional_orbit_and_recurrence():
    r,c,w,n,o=fixture()
    z=fit_group(r,c,w,n,"c3xc3",o)
    cyc=fit_group(r,c,w,n,"c9",o)
    assert z.keys.numel()==1 and cyc.keys.numel()==0
    d=torch.randn(n,2,dtype=w.dtype,generator=torch.Generator().manual_seed(7))
    x=torch.zeros_like(d)
    norm=torch.zeros(n,dtype=w.dtype).index_add_(0,r,w.abs()).max().item()
    for _ in range(12):x=.7*x+.3*torch.tanh(source_action(r,c,w,x)+d)
    s,_,_=rollout(z,d,steps=12,alpha=.3,all_residual=True,source_norm=norm)
    torch.testing.assert_close(x,s,atol=1e-12,rtol=1e-12)
    s,_,rec=rollout(z,d,steps=12,alpha=.3,budget=.25,source_norm=norm)
    assert float((s-x).abs().max())<=rec[-1]["analytic_state_bound"]+1e-12


def test_chart_choice_and_empty():
    r,c,w,n,_=fixture()
    z,label,m=choose_chart(r,c,w,n)
    assert label in ("identity","graph") and len(m)==2
    assert torch.equal(_words(z.reopen()[2]),_words(w))
    empty=torch.empty(0,dtype=torch.long)
    z=fit_group(empty,empty,torch.empty(0),2)
    y,b,_,_=z.action(torch.ones(2,1))
    assert not y.any() and b==0
