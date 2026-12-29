import unittest
import numpy as np
from numpy.testing import assert_allclose
from scipy.sparse.linalg import spsolve
from stencillab import faces, apply, solve, assemble, manufactured

class SolverTests(unittest.TestCase):
    def test_spd(self):
        f=faces(8,20); A=assemble(*f).toarray()
        assert_allclose(A,A.T)
        self.assertGreater(np.linalg.eigvalsh(A).min(),0)
    def test_stencil(self):
        f=faces(19,100); u=np.random.default_rng(42).normal(size=19**2)
        assert_allclose(apply(*f,u,threads=2),assemble(*f)@u,rtol=1e-12,atol=1e-9)
    def test_nonuniform_reference(self):
        f=faces(24,100); a=assemble(*f); b=np.random.default_rng(43).normal(size=24**2)
        x,h=solve(*f,b,rtol=1e-10)
        assert_allclose(x,spsolve(a,b),rtol=1e-7,atol=1e-11)
        self.assertLess(np.linalg.norm(a@x-b)/np.linalg.norm(b),1e-10)
    def test_convergence(self):
        errors=[]
        for n in (15,31,63):
            u,b=manufactured(n); x,_=solve(*faces(n),b)
            errors.append(np.linalg.norm(x-u)/np.linalg.norm(u))
        self.assertTrue(all(3.9 < a/b < 4.2 for a,b in zip(errors,errors[1:])))
    def test_zero(self):
        x,h=solve(*faces(8),np.zeros(64))
        assert_allclose(x,0); self.assertEqual(len(h),1)
    def test_threads(self):
        f=faces(32,10); b=np.random.default_rng(4).normal(size=1024)
        x1,_=solve(*f,b,threads=1); x2,_=solve(*f,b,threads=2)
        assert_allclose(x1,x2,rtol=1e-7,atol=1e-11)
    def test_replacement(self):
        f=faces(24,30); b=np.random.default_rng(5).normal(size=576)
        x,h=solve(*f,b,replacement=25,rtol=1e-9)
        self.assertLess(np.linalg.norm(assemble(*f)@x-b)/np.linalg.norm(b),1e-9)
    def test_invalid(self):
        f=faces(4)
        with self.assertRaises(ValueError): solve(*f,np.zeros(4))
        with self.assertRaises(ValueError): solve(-f[0],f[1],np.zeros(16))
    def test_nonconvergence(self):
        with self.assertRaises(RuntimeError):
            solve(*faces(8,30),np.ones(64),maxiter=1)
    def test_boundary(self):
        fx,fy=faces(5)
        a=apply(fx,fy,np.ones(25)).reshape(5,5)
        assert_allclose(a[1:-1,1:-1],0,atol=1e-12)
        self.assertGreater(a[0,0],a[0,1])

if __name__=="__main__": unittest.main()
