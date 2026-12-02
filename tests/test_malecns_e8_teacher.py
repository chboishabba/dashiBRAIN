import unittest
import torch
from dashi.analysis.malecns_e8_teacher import e8_round,fit_chart,rollout

class TeacherE8Test(unittest.TestCase):
    def test_cosets_and_idempotence(self):
        g=torch.Generator().manual_seed(369)
        x=torch.randn(16,32,generator=g,dtype=torch.float64)
        y=e8_round(x,1.)
        z=y.T.reshape(-1,8)
        self.assertTrue(bool(((z==z.round()).all(-1)|((z-.5)==(z-.5).round()).all(-1)).all()))
        self.assertTrue(bool((z.sum(-1).remainder(2)==0).all()))
        self.assertTrue(torch.equal(e8_round(y,1.),y))
    def test_full_rank_exact_real_control(self):
        g=torch.Generator().manual_seed(3)
        n=8
        x=torch.randn(n,24,generator=g)
        phi=torch.randn(n,24,generator=g)
        a=torch.randn(n,n,generator=g)*.1
        rows=torch.arange(n).repeat_interleave(n);cols=torch.arange(n).repeat(n)
        inp=torch.tensor([[0],[1]]);out=torch.tensor([[2],[3]])
        c=fit_chart(x,phi,rows,cols,a.flatten(),inp,out,rank=8,amplitude=1.,scale=.01)
        e=torch.tensor([[.1,.2],[.3,.4]])
        y,z=rollout(c,e,steps=5,readout_steps=2,alpha=.5,temperature=.1)
        h=torch.zeros(n,2);drive=h.clone();drive[inp.flatten()]=e.T
        ys=[]
        for t in range(5):
            h=.5*h+.5*torch.tanh(a@h+drive)
            if t>=3:ys.append(h[out.flatten()].T)
        torch.testing.assert_close(y,torch.stack(ys).mean(0)/.1,atol=2e-5,rtol=2e-5)
        torch.testing.assert_close(c["Q"]@z,h,atol=2e-5,rtol=2e-5)
