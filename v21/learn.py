"""Fit nuisance directions from synthetic studio perturbations. Input is unlabelled embedding differences only."""
from pathlib import Path
from hashlib import sha256
import argparse,os
import numpy as np
from scipy.linalg import eigh

K=24
def gram_gpu(x):
    global cuda
    from numba import cuda
    # Use the CUDA kernel defined once per process, without disk compilation caches.
    if not hasattr(gram_gpu,'kernel'):
        @cuda.jit
        def dot_rows(a,out):
            i,j=cuda.grid(2)
            if i<a.shape[0] and j<=i:
                value=0.
                for k in range(a.shape[1]):
                    value+=a[i,k]*a[j,k]
                out[i,j]=value
                out[j,i]=value
        gram_gpu.kernel=dot_rows
    n=len(x)
    a=cuda.to_device(x)
    out=cuda.device_array((n,n),dtype=np.float64)
    m=(n+15)//16
    gram_gpu.kernel[(m,m),(16,16)](a,out)
    return out.copy_to_host()


def basis(x,device='cpu'):
    x=np.ascontiguousarray(x,dtype=np.float64)
    if x.ndim!=2 or min(x.shape)<=K or not np.isfinite(x).all():
        raise ValueError('Incomplete differences')
    g=gram_gpu(x) if device=='cuda' else x @ x.T
    np.testing.assert_allclose(g[:5,:],x[:5] @ x.T,rtol=1e-7,atol=1e-9)
    vals,u=eigh(g,subset_by_index=(len(g)-K,len(g)-1))
    if vals[0]<1e-10: raise ValueError('Insufficient rank')
    v=(u.T @ x)/np.sqrt(vals)[:,None]
    np.testing.assert_allclose(v @ v.T,np.eye(K),atol=1e-7)
    return v.astype('float32'),vals.sum()/np.trace(g)


def fit(data,device):
    # Final fold 5 is the all-studio refit for deployment diagnostics only.
    dirs,ratios=[],[]
    for held in range(6):
        vectors,frac=[],[]
        for r in range(7):
            a=data[:,r]
            train=np.isfinite(a).all((1,2)) & (np.arange(len(a))%5!=held)
            if train.sum()<45: raise ValueError('Missing training folds')
            v,e=basis(a[train].reshape(-1,a.shape[-1]),device)
            vectors.append(v)
            frac.append(e)
        print('Finished fit',held,flush=True)
        dirs.append(vectors)
        ratios.append(frac)
    return np.array(dirs),np.array(ratios)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('source',type=Path)
    cli.add_argument('dest',type=Path)
    cli.add_argument('--cuda',action='store_true')
    args=cli.parse_args()
    os.umask(0o077)
    device='cuda' if args.cuda else 'cpu'
    if args.cuda:
        from numba import cuda
        print(cuda.get_current_device().name,flush=True)
    data=np.load(args.source,allow_pickle=False)
    assert data.shape==(106,7,5,1024)
    vectors,fraction=fit(data,device)
    tmp=args.dest.with_suffix('.tmp.npz')
    np.savez(tmp,bases=vectors,energy=fraction,device=device,
             digest=sha256(args.source.read_bytes()).hexdigest())
    tmp.replace(args.dest)


if __name__=='__main__': main()
