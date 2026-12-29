"""Matrix-free, symmetric positive definite diffusion discretization."""
from pathlib import Path
import ctypes as ct
import numpy as np
from scipy.sparse import coo_matrix

_ARRAY = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
def _library():
    path = Path(__file__).with_name("libstencil.so")
    if not path.exists():
        raise RuntimeError("Native library missing: run make build in repository")
    lib = ct.CDLL(str(path))
    lib.stencil_apply.argtypes = [ct.c_int, _ARRAY, _ARRAY, _ARRAY, _ARRAY, ct.c_int]
    lib.stencil_apply.restype = None
    lib.stencil_solve.argtypes = [ct.c_int,_ARRAY,_ARRAY,_ARRAY,_ARRAY,ct.c_double,ct.c_int,ct.c_int,ct.c_int,ct.c_int,_ARRAY]
    lib.stencil_solve.restype = ct.c_int
    return lib

def faces(n, contrast=1.0):
    """Positive smooth coefficient k=contrast**q where q varies spatially."""
    if not isinstance(n,int) or n<2 or not np.isfinite(contrast) or contrast<1:
        raise ValueError("require n>=2 and finite contrast>=1")
    h=1/(n+1)
    interior=np.arange(1,n+1)*h
    face=(np.arange(n+1)+0.5)*h
    def coefficient(x,y):
        return contrast**(0.5+0.5*np.sin(2*np.pi*x)*np.cos(2*np.pi*y))/h**2
    fx=np.ascontiguousarray(coefficient(face[None,:],interior[:,None]))
    fy=np.ascontiguousarray(coefficient(interior[None,:],face[:,None]))
    return fx,fy

def _inputs(fx,fy,u,threads):
    fx=np.ascontiguousarray(fx,dtype=np.float64)
    fy=np.ascontiguousarray(fy,dtype=np.float64)
    if fx.ndim!=2 or fy.ndim!=2:
        raise ValueError("face arrays must be two-dimensional")
    n=fx.shape[0]
    if n>=46340:
        raise ValueError("grid exceeds native integer indexing limit")
    u=np.ascontiguousarray(u,dtype=np.float64)
    if fx.shape!=(n,n+1) or fy.shape!=(n+1,n) or u.size!=n*n or n<2:
        raise ValueError("incompatible grid shapes")
    if any(np.any(~np.isfinite(a)) for a in (fx,fy,u)) or np.any(fx<=0) or np.any(fy<=0):
        raise ValueError("finite input and positive face weights required")
    if not isinstance(threads,int) or threads<1:
        raise ValueError("threads must be positive integer")
    return n,fx,fy,u.reshape(-1)

def apply(fx,fy,u,threads=1):
    n,fx,fy,u=_inputs(fx,fy,u,threads)
    out=np.empty_like(u)
    _library().stencil_apply(n,fx,fy,u,out,threads)
    return out

def solve(fx,fy,b,*,rtol=1e-9,maxiter=10000,threads=1,jacobi=True,replacement=0):
    n,fx,fy,b=_inputs(fx,fy,b,threads)
    if not 0<rtol<1 or not isinstance(maxiter,int) or maxiter<1 or not isinstance(replacement,int) or replacement<0:
        raise ValueError("invalid solver controls")
    x=np.empty_like(b); hist=np.empty(maxiter+1)
    status=_library().stencil_solve(n,fx,fy,b,x,rtol,maxiter,threads,int(jacobi),replacement,hist)
    if status<0:
        raise RuntimeError(f"PCG failed: status={status}")
    return x,hist[:status+1]

def assemble(fx,fy):
    """Independent CSR assembly using one rank-one contribution per interior face."""
    n=fx.shape[0]; ids=np.arange(n*n).reshape(n,n)
    row=[]; col=[]; val=[]
    def emit(i,j,w):
        row.append(np.ravel(i)); col.append(np.ravel(j)); val.append(np.ravel(w))
    for a,b,w in [(ids[:,:-1],ids[:,1:],fx[:,1:-1]),(ids[:-1,:],ids[1:,:],fy[1:-1,:])]:
        emit(a,a,w); emit(b,b,w); emit(a,b,-w); emit(b,a,-w)
    for a,w in [(ids[:,0],fx[:,0]),(ids[:,-1],fx[:,-1]),(ids[0,:],fy[0,:]),(ids[-1,:],fy[-1,:])]:
        emit(a,a,w)
    return coo_matrix((np.concatenate(val),(np.concatenate(row),np.concatenate(col))),shape=(n*n,n*n)).tocsr()

def manufactured(n):
    q=np.arange(1,n+1)/(n+1)
    u=np.sin(np.pi*q[:,None])*np.sin(2*np.pi*q[None,:])
    return u.ravel(),(5*np.pi**2*u).ravel()
