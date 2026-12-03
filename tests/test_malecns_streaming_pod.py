import pytest
import torch
from dashi.analysis.malecns_streaming_pod import gram_interval,gram_join,basis_interval,finish_basis
from dashi.analysis.malecns_embodied_reduced_chart import sampled_edge_slab,finish_chart

@pytest.mark.parametrize("rank",[24,48,96])
def test_streamed_basis(rank):
    n=3*rank+7;s=rank+5;g=torch.Generator().manual_seed(rank)
    x=torch.randn(n,s,generator=g);p=torch.randn(n,s,generator=g)
    edges=list(range(0,n,37))+[n]
    parts=[(a,b,*gram_interval(x,p,a,b,"cpu",row_chunk=13)) for a,b in zip(edges,edges[1:])]
    for z,y in [(sum(a[2] for a in parts),x),(sum(a[3] for a in parts),p)]:
        torch.testing.assert_close(z,y.double().T@y.double(),atol=1e-10,rtol=1e-12)
    c=gram_join(parts,n,s,rank,"cpu")
    rows=[(a,b,*basis_interval(x,p,c,a,b,"cpu",row_chunk=13)) for a,b in zip(edges,edges[1:])]
    f=finish_basis(rows,n,rank,"cpu",row_chunk=17);q=f["Q"];u=torch.cat([v[3] for v in rows])
    for v,src in [(q,x),(u,p)]:
        ref=torch.linalg.svd(src.double(),full_matrices=False)[0][:,:rank]
        torch.testing.assert_close(v.double()@v.double().T,ref@ref.T,atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(f["M"].double()@u[f["sites"]].double(),q.double().T@u.double(),atol=1e-6,rtol=1e-6)
    with pytest.raises(ValueError):gram_join(parts[1:],n,s,rank,"cpu")

def test_source_sensory_slab_overlap():
    g=torch.Generator().manual_seed(17);n=48;r=24
    q=torch.linalg.qr(torch.randn(n,r,generator=g)).Q
    w=torch.randn(n,n,generator=g)
    rows=torch.arange(n).repeat_interleave(n);cols=torch.arange(n).repeat(n)
    basis=dict(Q=q,M=torch.eye(r),sites=torch.arange(r))
    sensors=[1,27,31];motors=[[i] for i in range(6)];readback=[3,4]
    intervals=[(a,min(a+311,n*n)) for a in range(0,n*n,311)]
    slabs=[(a,b,sampled_edge_slab(rows,cols,w.flatten(),basis,a,b,
                                  device="cpu",edge_chunk=97,sensors=sensors)) for a,b in intervals]
    c=finish_chart(basis,slabs,n*n,sensors,motors,readback,device="cpu",sensor_correction=True)
    torch.testing.assert_close(c["C"],(w@q)[:r],atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(c["D"],(w@q)[sensors],atol=1e-5,rtol=1e-5)
    assert torch.equal(c["P"],q[sensors].T) and not torch.count_nonzero(c["B"])
