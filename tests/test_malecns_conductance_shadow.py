"""Independent reference for current-to-conductance refinement.
Finite synthetic graphs only, no physiological or native GPU promotion.
"""
import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp
from dashi.analysis.malecns_spike_source import SpikeSource
from dashi.analysis.malecns_conductance_shadow import ConductanceShadow, ConductanceReference

@pytest.mark.parametrize('fine',[False,True])
def test_conductance_shadow_against_independent_reference(fine):
    rng=np.random.default_rng(369)
    accepted=refused=0
    for case in range(8):
        n=8;dt=.001;tm=.02;ts=.005;delay=1+case%4;ref=1+case%3
        A=rng.normal(0,2,(n,n))*(rng.random((n,n))<.2);A[0]=0
        p=[0];dst=[];w=[]
        for row in A:
            z=np.flatnonzero(row);dst.extend(z);w.extend(row[z]);p.append(len(dst))
        e=SpikeSource(torch.tensor(p),torch.tensor(dst,dtype=torch.long),torch.tensor(w,dtype=torch.float64),
            dt=dt,tau_m=tm,tau_s=ts,threshold=7,delay_ticks=delay,refractory_ticks=ref,chunk=5)
        sh=(ConductanceReference(e,reversals=(65.,-15.),guard_mv=1e-11,dt=dt,tau_m=tm,tau_s=ts,substeps=16)
            if fine else ConductanceShadow(e,reversals=(65.,-15.),guard_mv=1e-11))
        s=sh.reset();v=np.zeros(n);g=np.zeros(n);q=np.zeros(n);r=np.zeros(n,dtype=int);queue={}
        Wq=np.where(A>=0,A/65.,A/-15.)
        for _ in range(120):
            t=s["tick"];u=rng.normal(13,12,n);arrival=queue.get(t,np.zeros(n,dtype=bool))
            g0=g+arrival.astype(float)@A;q0=q+arrival.astype(float)@Wq
            free=r==0
            end=solve_ivp(lambda t,v: (-(1+q0*np.exp(-t/ts))*v+g0*np.exp(-t/ts)+u)/tm,
                [0,dt],v,rtol=2.3e-13,atol=1e-14).y[:,-1]
            end[~free]=0;f=free&(end>=7)
            before={k:x.clone() if torch.is_tensor(x) else x for k,x in s.items()}
            nxt,out,rec=sh.step(s,torch.from_numpy(u))
            assert all(torch.equal(x,s[k]) if torch.is_tensor(x) else x==s[k] for k,x in before.items())
            if nxt is None:
                refused+=1;assert len(out)>0 and rec["ambiguous"]==len(out)
                # Start a new independent trajectory, never erase uncertainty
                # inside the preceding refused trajectory.
                s=sh.reset();v[:]=0;g[:]=0;q[:]=0;r[:]=0;queue={};continue
            accepted+=1;np.testing.assert_array_equal(out.numpy(),np.flatnonzero(f))
            v=np.where(f,0,end);g=np.exp(-dt/ts)*g0;q=np.exp(-dt/ts)*q0
            r=np.where(f,ref,np.maximum(0,r-1));queue[t+1+delay]=f
            assert np.all(np.abs(v-nxt["v"].numpy())<=nxt["error"].numpy()+3e-12)
            np.testing.assert_array_equal(nxt["refractory"].numpy(),r)
            np.testing.assert_allclose(g,nxt["g"].numpy(),rtol=0,atol=3e-12)
            np.testing.assert_allclose(q,nxt["q"].numpy(),rtol=0,atol=3e-12)
            ep,en=sh.channel_coordinates(nxt)
            assert bool((ep>=-1e-12).all() and (en>=-1e-12).all())
            torch.testing.assert_close(ep*65-en*15,nxt["g"],atol=1e-12,rtol=0)
            s=nxt
    assert accepted>0 and refused>0

def test_balanced_current_is_not_inactive():
    e=SpikeSource(torch.tensor([0,1,2,2]),torch.tensor([2,2]),torch.tensor([15.,-15.],dtype=torch.float64),
        dt=.001,tau_m=.02,tau_s=.005,threshold=7,delay_ticks=1,refractory_ticks=1)
    g,_,q=e.action(torch.tensor([0,1]),reversals=(15.,-15.))
    assert g[2]==0 and q[2]==2
    old,_=e.action(torch.tensor([0,1]))
    assert torch.equal(old,g)
