"""Independent NumPy comparator, not execution of the torch implementation.

Classical character algebra; DASHI application to Johl Brown's rotational
memory code proposal. See docs/malecns_group_spectral_p0_20261202.md.
Local run 2026-12-02: 250 fixtures, 3000 recurrence steps; max spectral
defect 1.1379786002407855e-15, max block bound violation 0, max recurrence
bound excess 2.220446049250313e-16 (floating roundoff; tolerance 1e-12).
No actual MaleCNS checkpoint, GPU or Agda acceptance.
"""
import numpy as np

rng=np.random.default_rng(19)
count=0; worst=0.; bw=0.; rec=0.
for shape in [(2,), (3,), (8,), (9,), (3,3)]:
    q=np.prod(shape); coords=np.array(list(np.ndindex(shape))); D=3*q
    for t in range(50):
        a=np.zeros((D,D)); coeff=rng.normal(size=(3,3,q))*.08
        for i in range(3):
            for j in range(3):
                for k,shift in enumerate(coords):
                    for r,rc in enumerate(coords):
                        c=np.ravel_multi_index(tuple((rc-shift)%shape),shape)
                        a[i*q+r,j*q+c]+=coeff[i,j,k]
        phase=np.exp(-2j*np.pi*((coords[:,None,:]*coords[None,:,:])/np.array(shape)).sum(-1))
        spec=coeff@phase
        def action(x):
            f=np.fft.fftn(x.reshape((3,)+shape+(-1,)),axes=tuple(range(1,len(shape)+1))).reshape(3,q,-1)
            y=np.einsum('ijk,jkb->ikb',spec,f)
            return np.fft.ifftn(y.reshape((3,)+shape+(-1,)),axes=tuple(range(1,len(shape)+1))).real.reshape(D,-1)
        x=rng.normal(size=(D,2))
        e=np.max(np.abs(action(x)-a@x)); worst=max(worst,e); assert e<1e-12
        r=rng.normal(size=(D,D))*.01; r[rng.random(r.shape)<.9]=0
        blocks=r.reshape(3,q,3,q).transpose(0,2,1,3)
        mass=np.abs(blocks).sum((2,3)); peak=np.abs(x.reshape(3,q,-1)).max((1,2))
        b=mass*peak[None,:]; mask=b<np.median(b)
        omitted=np.repeat(np.repeat(mask,q,0),q,1)*r
        bound=b[mask].sum(); err=np.max(np.abs(omitted@x))
        assert err<=bound+1e-12; bw=max(bw,err-bound)
        w=a+r; z=np.zeros_like(x); h=z.copy(); d=x; alpha=.3; bound=0
        L=(1-alpha)+alpha*np.linalg.norm(w,np.inf)
        for k in range(12):
            z=(1-alpha)*z+alpha*np.tanh(w@z+d); old=h.copy()
            h=(1-alpha)*h+alpha*np.tanh(action(h)+(r-omitted)@h+d)
            bound=L*bound+alpha*np.max(np.abs(omitted@old))
            err=np.max(np.abs(z-h)); assert err<=bound+1e-12
            rec=max(rec,err-bound)
        count+=1
print(dict(fixtures=count,max_spectral_error=float(worst),max_bound_violation=float(bw),
           max_recurrent_bound_violation=float(rec),recurrence_steps=count*12))
