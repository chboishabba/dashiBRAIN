"""Independent local reference, not a test of committed Torch runtime.
Executed 2026-12-02: 180 recurrent cases, 120 updates, maximum action
error 4.440892098500626e-16, bound excess 6.661338147750939e-16.
Classical Fourier/adjoint algebra; DASHI application to Johl Brown's
rotational memory proposal. See persistent spectral roadmap.
"""
import numpy as np
rng=np.random.default_rng(22)
maxerr=0.; maxex=0.; cases=0; updates=0
for shape in [(2,), (3,), (8,), (9,), (3,3)]:
 q=int(np.prod(shape)); B=4; n=q*B
 for k in range(12):
  W=rng.normal(0,.12,(n,n))*(rng.random((n,n))<.2); U=np.abs(W)+.04
  R=rng.normal(size=(2,n))*(rng.random((2,n))<.12); d=rng.normal(size=(n,2)); a=.3; T=5; read=2
  D=(1-a)*np.eye(n)+a*U; lam=np.zeros(n); schedule=[]; debts=[]
  for t in range(T,0,-1):
   if t>T-read:lam+=np.abs(R).sum(0)/read
   m=lam.reshape(B,q).sum(1); order=np.argsort(m); drop=order[np.cumsum(m[order])<=.1/T]; keep=np.ones(B,bool);keep[drop]=False;schedule.append(keep);debts.append(m[drop].sum());lam=D.T@lam
  schedule=schedule[::-1]
  def spec(W):
   A=W.reshape(B,q,B,q).transpose(0,2,1,3).reshape((B,B)+shape+shape); axes1=tuple(range(2,2+len(shape)));axes2=tuple(range(2+len(shape),2+2*len(shape))); return np.fft.ifftn(np.fft.fftn(A,axes=axes1),axes=axes2).reshape(B,B,q,q)
  K=spec(W)
  for epoch in range(3):
   if epoch:
    i,j=rng.integers(n,size=2); W[i,j]=rng.uniform(-U[i,j],U[i,j]); new=spec(W); mask=np.ones((B,B),bool); mask[i//q,j//q]=False; assert np.array_equal(K[mask],new[mask]);K[i//q,j//q]=new[i//q,j//q];updates+=1
   x=np.zeros_like(d); z=x.copy(); y=np.zeros((2,2)); out=y.copy()
   for t,keep in enumerate(schedule):
    x=(1-a)*x+a*np.tanh(W@x+d)
    f=np.fft.fftn(z.reshape((B,)+shape+(2,)),axes=tuple(range(1,1+len(shape)))).reshape(B,q,2)
    g=np.einsum('ijpq,jqb->ipb',K,f)
    v=np.fft.ifftn(g.reshape((B,)+shape+(2,)),axes=tuple(range(1,1+len(shape)))).real.reshape(n,2)
    maxerr=max(maxerr,float(np.max(np.abs(v-W@z)))); z=((1-a)*z+a*np.tanh(v+d))*np.repeat(keep,q)[:,None]
    if t>=T-read: y+=R@x/read;out+=R@z/read
   ex=float(np.abs(y-out).sum(0).max()-sum(debts));maxex=max(maxex,ex); assert ex<=1e-12;cases+=1
print(dict(cases=cases,updates=updates,max_action_error=maxerr,max_bound_excess=maxex))
