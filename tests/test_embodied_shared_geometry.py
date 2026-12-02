import pytest
import torch
from dashi.analysis.embodied_shared_geometry import fit,encode,reopen,heldout
from dashi.analysis.malecns_rotational_codec import _words

def test_train_alignment_and_residual():
    g=torch.Generator().manual_seed(23)
    z=torch.randn(12,3,generator=g,dtype=torch.float64)
    f=z@torch.randn(3,7,generator=g,dtype=z.dtype)
    l=z@torch.randn(3,5,generator=g,dtype=z.dtype)
    c=fit(f[:8],l[:8],list(range(8)),["train"]*8,rank=3)
    p=heldout(c,f[8:],l[8:],list(range(8,12)),["heldout"]*4)
    assert p["alignment_mse"]<1e-20
    assert torch.equal(_words(reopen(c,p["fly"])),_words(f[8:]))
    assert torch.equal(_words(reopen(c,p["lila"])),_words(l[8:]))
    with pytest.raises(ValueError):heldout(c,f[8:],l[8:],list(range(8,12)),["train"]*4)
