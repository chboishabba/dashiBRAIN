import pytest
import torch
from dashi.analysis.malecns_sampled_writeback import solve_row,merge_targets

def test_bounded_source_row():
    q=torch.eye(3,dtype=torch.float64);old=torch.tensor([1.,-1.,0.],dtype=torch.float64)
    good=torch.tensor([1.25,-.75,0.],dtype=torch.float64)
    w,r=solve_row(q,old,good,max_delta=.5,tolerance=1e-10,iterations=256)
    assert r["accepted"];torch.testing.assert_close(w,good,atol=1e-10,rtol=0)
    for bad in (torch.tensor([-1.,-.75,0.]),torch.tensor([1.,-1.,.25]),torch.tensor([2.,-1.,0.])):
        w,r=solve_row(q,old,bad,max_delta=.5,tolerance=1e-10,iterations=256)
        assert not r["accepted"] and w[0]>=0 and w[1]<=0 and w[2]==0
        assert bool(((w-old).abs()<=.5).all())

def test_overlapping_sample_and_sensor_targets():
    C=torch.tensor([[1.,0.],[2.,0.]])
    D=torch.tensor([[2.,0.]])
    assert len(merge_targets([1,2],[2],C,D,0.))==2
    with pytest.raises(ValueError):merge_targets([1,2],[2],C,D+1,0.)
