import numpy as np
import torch
from dashi.analysis.malecns_spike_equitable import refine,dyadic
from dashi.analysis.malecns_spike_source import SpikeSource
from dashi.analysis.malecns_conductance_shadow import ConductanceShadow

def test_signed_equitable_trajectory():
    rng=np.random.default_rng(369)
    for t in range(8):
        k=3+t%5;m=2+t%4;n=k*m
        A=np.zeros((n,n),dtype=np.float64)
        for b in range(k):
            for c in range(k):
                w=rng.integers(-6,7)/8
                if w:
                    for j in range(c*m,(c+1)*m):A[b*m+rng.integers(m),j]=w
        if t%2==0:
            for j in range(m):
                A[0,j]=.5;A[1,j]=-.5;A[2:m,j]=0
        p=[0];d=[];w=[]
        for a in A:
            ii=np.flatnonzero(a);d.extend(ii);w.extend(a[ii]);p.append(len(d))
        pop=np.repeat(np.arange(k),m);q=refine(p,d,w,[[] for _ in pop],pop)
        c=q['colour'];K=len(q['representatives']);assert K==k
        P=np.eye(K)[c];Qp=np.zeros((K,K));Qm=Qp.copy()
        for i in range(K):
            for j,v in zip(q['dst'][q['ptr'][i]:q['ptr'][i+1]],q['weights'][q['ptr'][i]:q['ptr'][i+1]]):
                Qp[i,j]+=max(v,0);Qm[i,j]+=max(-v,0)
        np.testing.assert_array_equal(np.maximum(A,0).T@P,P@Qp.T)
        np.testing.assert_array_equal(np.maximum(-A,0).T@P,P@Qm.T)
        kw=dict(dt=.001,tau_m=.02,tau_s=.005,threshold=1.5,delay_ticks=2,refractory_ticks=2,chunk=7)
        a=SpikeSource(torch.tensor(p),torch.tensor(d,dtype=torch.long),torch.tensor(w,dtype=torch.double),**kw)
        b=SpikeSource(torch.from_numpy(q['ptr']),torch.from_numpy(q['dst']),torch.from_numpy(q['weights']),**kw)
        for shadow in (False,True):
            f=ConductanceShadow(a,reversals=(65.,-15.)) if shadow else a
            g=ConductanceShadow(b,reversals=(65.,-15.)) if shadow else b
            x=f.reset();y=g.reset()
            for h in range(80):
                u=torch.from_numpy(rng.uniform(15,40,K));v=u[c]
                if shadow:
                    xx,fi,_=f.step(x,v);yy,gi,_=g.step(y,u)
                    assert (xx is None)==(yy is None)
                    if xx is None:break
                    x,y=xx,yy
                else:fi,_=f.step(x,v);gi,_=g.step(y,u)
                fired=torch.zeros(n,dtype=torch.bool);fired[fi]=True
                small=torch.zeros(K,dtype=torch.bool);small[gi]=True
                assert torch.equal(fired,small[c])
                for key in ('v','g','refractory','ring','q','error'):
                    if key in x:torch.testing.assert_close(x[key],y[key][...,c],rtol=0,atol=1e-10)

def test_cancellation_and_port_defects():
    q=refine([0,1,2,2,2],[2,2],[1.,-1.],[[],[],[],[]],[0,0,1,1])
    assert q['colour'][2]!=q['colour'][3]
    q=refine([0,0,0],[],[],[[(0,'0x1p+0')],[]],[0,0])
    assert len(q['multiplicity'])==2
