import numpy as np
import torch
from scipy.linalg import expm
from dashi.analysis.malecns_spike_source import SpikeSource

def test_native_event_action_and_delayed_reference():
    rng=np.random.default_rng(369)
    for i in range(8):
        n=8+i%9;dt=.001;tm=.02;ts=.02 if i%4==0 else .005;d=1+i%5;refr=1+i%3
        A=rng.normal(0,6,(n,n))*(rng.random((n,n))<.35);A[i%n]=0
        p=[0];dst=[];w=[]
        for row in A:
            z=np.flatnonzero(row);dst.extend(z);w.extend(row[z]);p.append(len(dst))
        e=SpikeSource(torch.tensor(p),torch.tensor(dst,dtype=torch.long),torch.tensor(w,dtype=torch.float64),
            dt=dt,tau_m=tm,tau_s=ts,threshold=7,delay_ticks=d,refractory_ticks=refr,chunk=3+i%6)
        s=e.reset();v=np.zeros(n);g=np.zeros(n);ref=np.zeros(n,dtype=int);queue={}
        M=expm(dt*np.array([[-1/tm,1/tm,1/tm],[0,-1/ts,0],[0,0,0]]))
        for t in range(100):
            u=rng.normal(8,9,n);a=queue.pop(t,np.zeros(n,dtype=bool));g+=a.astype(float)@A
            free=ref==0;nv=M[0,0]*v+M[0,1]*g+M[0,2]*u;nv[~free]=0
            fired=free&(nv>=7);v=np.where(fired,0,nv);g=M[1,1]*g
            ref=np.where(fired,refr,np.maximum(0,ref-1));queue[t+1+d]=fired
            j,work=e.step(s,torch.from_numpy(u))
            np.testing.assert_array_equal(j.numpy(),np.flatnonzero(fired))
            np.testing.assert_array_equal(s["refractory"].numpy(),ref)
            assert work==int(np.count_nonzero(A[a]))
            np.testing.assert_allclose(s["v"].numpy(),v,atol=1e-11,rtol=0)
            np.testing.assert_allclose(s["g"].numpy(),g,atol=1e-11,rtol=0)
            if t in (13,52):
                def clone():return {k:z.clone() if isinstance(z,torch.Tensor) else z for k,z in s.items()}
                c1,c2=clone(),clone();j1,w1=e.step(c1,torch.from_numpy(u));j2,w2=e.step(c2,torch.from_numpy(u))
                assert torch.equal(j1,j2) and w1==w2
                assert all(torch.equal(c1[k],c2[k]) for k in ("v","g","refractory","ring"))
