"""Independent dense source-defect oracle and native CPU reference replay."""
import numpy as np
import torch
from scipy.sparse import csr_matrix
from dashi.analysis.malecns_spike_source import SpikeSource
from dashi.analysis.malecns_spike_equitable import refine
from dashi.analysis.malecns_spike_defect_cut import pack_rows,SharedSpikeSource,CurrentDefectCut

def test_source_defect_cut():
    rng=np.random.default_rng(369)
    kw=dict(dt=.001,tau_m=.02,tau_s=.005,threshold=1.5,delay_ticks=2,refractory_ticks=2,chunk=7)
    refused=admitted=0
    for t in range(32):
        k=3+t%5;m=2+t%4;n=k*m
        A=np.zeros((n,n),dtype=np.float64)
        for b in range(k):
            for c in range(k):
                w=rng.integers(-6,7)/8
                if w:
                    for j in range(c*m,(c+1)*m):A[b*m+rng.integers(m),j]=w
        for _ in range(2+t%6):
            i,j=rng.integers(0,n,2);A[i,j]+=rng.choice([-1,1])/32
        a=csr_matrix(A);pop=np.repeat(np.arange(k),m);ports=[[] for _ in pop]
        f=SpikeSource(torch.tensor(a.indptr,dtype=torch.long),torch.tensor(a.indices,dtype=torch.long),torch.tensor(a.data),**kw)
        for depth in (0,1,2):
            q=refine(a.indptr,a.indices,a.data,ports,pop,cut_depth=depth)
            c=q['colour'];K=len(q['multiplicity']);P=np.eye(K)[c]
            rep=q['representatives'];plus=np.maximum(A,0).T@P;minus=np.maximum(-A,0).T@P
            expected=np.zeros((K,K))
            for j in range(K):
                expected[j]=np.max(np.abs(plus[c==j]-plus[rep[j]]),axis=0)+np.max(np.abs(minus[c==j]-minus[rep[j]]),axis=0)
            D=csr_matrix((q['defect_weights'],q['defect_dst'],q['defect_ptr']),shape=(K,K)).toarray().T
            np.testing.assert_array_equal(D,expected)
            for _ in range(4):
                mask=rng.integers(0,2,K);actual=(A.T@P-(plus[rep]-minus[rep])[c])@mask
                assert np.all(np.abs(actual)<= (D@mask)[c]+1e-14)
            def pack(prefix):
                return pack_rows(torch.from_numpy(q[prefix+'ptr']),torch.from_numpy(q[prefix+'dst']),torch.from_numpy(q[prefix+'weights']))
            center=SharedSpikeSource(pack(''),'cpu',**kw);defect=SharedSpikeSource(pack('defect_'),'cpu',**kw)
            cut=CurrentDefectCut(center,defect,1e-12);x=f.reset();y=cut.reset()
            for _ in range(70):
                u=torch.from_numpy(rng.uniform(10,45,K));v=u[c]
                old={key:z.clone() if torch.is_tensor(z) else z for key,z in y.items()}
                yy,gi,rec=cut.step(y,u)
                if yy is None:
                    refused+=1
                    assert all(torch.equal(y[key],z) if torch.is_tensor(z) else y[key]==z for key,z in old.items())
                    break
                fi,_=f.step(x,v);y=yy;admitted+=1
                fine=torch.zeros(n,dtype=torch.bool);fine[fi]=True
                small=torch.zeros(K,dtype=torch.bool);small[gi]=True
                assert torch.equal(fine,small[c])
                for key,radius in [('v','v_radius'),('g','g_radius')]:
                    assert bool(((x[key]-y[key][c]).abs()<=y[radius][c]+1e-11).all())
                for key in ['refractory','ring']:
                    assert torch.equal(x[key],y[key][...,c])
    assert admitted>0 and refused>0

def test_shared_event_rows():
    kw=dict(dt=.001,tau_m=.02,tau_s=.005,threshold=1.5,delay_ticks=2,refractory_ticks=2,chunk=7)
    n=32;ptr=torch.arange(n+1)*4;dst=torch.tensor([0,1,1,2]).repeat(n)
    w=torch.tensor([.5,1.,-1.,.25],dtype=torch.float64).repeat(n)
    p=pack_rows(ptr,dst,w);assert p['groups'] is not None and p['bytes_after']<p['bytes_before']
    s=SharedSpikeSource(p,'cpu',**kw);f=SpikeSource(ptr,dst,w,**kw);rng=np.random.default_rng(369)
    for _ in range(128):
        active=torch.from_numpy(np.flatnonzero(rng.random(n)<.5))
        a,_,q=f.action(active,reversals=(2.,-2.));b,_,r=s.action(active,reversals=(2.,-2.))
        assert torch.equal(a,b) and torch.equal(q,r)
    p2=pack_rows(torch.arange(n+1),torch.arange(n),torch.ones(n,dtype=torch.float64))
    assert p2['groups'] is None
