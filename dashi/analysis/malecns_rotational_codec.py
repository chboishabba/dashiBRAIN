"""Directed cyclic-orbit codec; source author provenance in sibling roadmap.

Johl Brown: rotational/Fourier weight representation proposal.
DASHI: directed mask, reversible residual, native tensor execution.
Established DFT/circulant algebra is not a DASHI theorem.
"""
from dataclasses import dataclass
import torch


def _words(x):
    if x.dtype == torch.float32:
        return x.contiguous().view(torch.int32)
    if x.dtype == torch.float64:
        return x.contiguous().view(torch.int64)
    raise TypeError("float32/float64 only")


def _key(rows, cols, n, q):
    blocks = (n + q - 1) // q
    return ((rows // q) * blocks + cols // q) * q + (rows - cols) % q


@dataclass
class RotationalCodec:
    n: int
    q: int
    rows: torch.Tensor
    cols: torch.Tensor
    orbit_keys: torch.Tensor
    coefficients: torch.Tensor
    residual_indices: torch.Tensor
    residual_words: torch.Tensor

    def base_weights(self):
        k = _key(self.rows, self.cols, self.n, self.q)
        out = self.coefficients.new_zeros(k.shape)
        if self.orbit_keys.numel():
            i = torch.searchsorted(self.orbit_keys, k)
            safe = i.clamp(max=self.orbit_keys.numel()-1)
            valid = (i < self.orbit_keys.numel()) & (self.orbit_keys[safe] == k)
            out[valid] = self.coefficients[safe[valid]]
        return out

    def reopen(self):
        w = self.base_weights()
        # Replacement rather than rounded additive subtraction: source words
        # including negative zero are reconstructed exactly.
        w[self.residual_indices] = self.residual_words
        return w

    def tensor_bytes(self):
        return sum(t.numel()*t.element_size() for t in (
            self.rows,self.cols,self.orbit_keys,self.coefficients,
            self.residual_indices,self.residual_words))

    def action(self, x, *, reopen=True, chunk=65536):
        """Execute complete cyclic orbits spectrally, irregular edges separately.

        Floating FFT and addition order differ from the source sparse action;
        numerical parity must be measured, not inferred from bitwise reopening.
        x has shape (n,batch). No dense n-by-n or block-pair matrix.
        """
        if x.ndim != 2 or x.shape[0] != self.n or x.dtype != self.coefficients.dtype or x.device != self.rows.device or chunk < 1:
            raise ValueError("state shape/device/dtype/chunk")
        q = self.q
        blocks = (self.n+q-1)//q
        pad = blocks*q-self.n
        xb = torch.cat((x,x.new_zeros((pad,x.shape[1]))),0).reshape(blocks,q,-1)
        xf = torch.fft.rfft(xb,dim=1)
        yf = torch.zeros_like(xf)
        k = torch.arange(q//2+1,device=x.device,dtype=x.dtype)
        for start in range(0,self.orbit_keys.numel(),chunk):
            keys = self.orbit_keys[start:start+chunk]
            dst = keys//q//blocks
            src = keys//q%blocks
            shift = keys%q
            phase = torch.exp((-2j*torch.pi/q)*shift[:,None]*k[None,:])
            contribution = self.coefficients[start:start+chunk,None,None]*phase[:,:,None]*xf[src]
            yf.index_add_(0,dst,contribution)
        y = torch.fft.irfft(yf,n=q,dim=1).reshape(blocks*q,-1)[:self.n]
        if reopen:
            base = self.base_weights()
            for start in range(0,self.residual_indices.numel(),chunk):
                ids = self.residual_indices[start:start+chunk]
                delta = self.residual_words[start:start+chunk]-base[ids]
                y.index_add_(0,self.rows[ids],delta[:,None]*x[self.cols[ids]])
        return y


def fit_rotational_codec(rows, cols, weights, n, q=8):
    """Only complete directed cyclic orbits are eligible for spectral action.

    This preserves the anatomical mask even with arbitrary sparse incidence.
    Group coefficient = first source edge (stable source order); irregular
    orbits and all unequal source words go into the cold replacement ledger.
    Fit is deterministic for fixed source ordering; no test trajectories used.
    """
    if n < 1 or q not in (2,3,8,9) or rows.dtype != torch.int64 or cols.dtype != torch.int64:
        raise ValueError("carrier")
    if rows.ndim != 1 or rows.shape != cols.shape or rows.shape != weights.shape or rows.device != cols.device or rows.device != weights.device:
        raise ValueError("edge arrays")
    _words(weights)
    if not torch.isfinite(weights).all() or not ((rows>=0)&(rows<n)&(cols>=0)&(cols<n)).all():
        raise ValueError("invalid source")
    if torch.unique(rows*n+cols).numel() != rows.numel():
        raise ValueError("duplicate directed edge")
    key = _key(rows,cols,n,q)
    order = torch.argsort(key,stable=True)
    unique, counts = torch.unique_consecutive(key[order],return_counts=True)
    starts = counts.cumsum(0)-counts
    complete = counts==q
    keys = unique[complete]
    coeff = weights[order[starts[complete]]].clone()
    empty = rows.new_empty(0)
    c = RotationalCodec(n,q,rows.clone(),cols.clone(),keys,coeff,empty,weights.new_empty(0))
    base = c.base_weights()
    ids = torch.nonzero(_words(base)!=_words(weights),as_tuple=False).flatten()
    c.residual_indices=ids
    c.residual_words=weights[ids].clone()
    return c


def source_action(rows,cols,weights,x,chunk=65536):
    y=torch.zeros_like(x)
    for i in range(0,rows.numel(),chunk):
        y.index_add_(0,rows[i:i+chunk],weights[i:i+chunk,None]*x[cols[i:i+chunk]])
    return y
