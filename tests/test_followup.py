"""Check the optimized Gibbs kernel and moment-model target."""
import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.optimize import approx_fprime
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from followup_models import fast_gibbs,build
from reference_uncertainty import gibbs
from lognormal_deconvolution import target,prior_parameters,sample_profiles,moment_model

class FollowupChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_gibbs_collapsed_zero_genes(self):
        # With disjoint profiles, the allocations are effectively deterministic.
        phi=np.full((7,5),1e-8)
        phi[:5,:]+=np.eye(5)
        phi/=phi.sum(0)
        y=np.array([30,20,10,5,15,0,0])
        s,_=fast_gibbs(y,phi,1e7,4762,1000,6000)
        a=y[:5]+1
        np.testing.assert_allclose(s.mean(0),a/a.sum(),atol=.002)
        np.testing.assert_allclose(s.var(0),a*(a.sum()-a)/(a.sum()**2*(a.sum()+1)),rtol=.06)
    
    def test_gibbs_matches_python_with_uncertainty(self):
        rng=np.random.default_rng(912)
        phi=rng.dirichlet(np.ones(20),size=5).T
        y=rng.multinomial(200,phi@np.ones(5)/5)
        y[0]=0
        a,info=fast_gibbs(y,phi,100,472,2000,12000)
        b,diag=gibbs(y,phi,100,rng,warmup=2000,draws=12000)
        b=b.reshape(-1,5)
        np.testing.assert_allclose(a.mean(0),b.mean(0),atol=.007)
        np.testing.assert_allclose(np.quantile(a,[.05,.95],axis=0),np.quantile(b,[.05,.95],axis=0),atol=.015)
    
    def test_moment_target_gradient(self):
        rng=np.random.default_rng(17)
        x=rng.normal(size=(8,5))
        gram=x.T@x
        linear=rng.normal(size=5)
        z=rng.normal(size=4)
        np.testing.assert_allclose(target(z,gram,linear)[1],approx_fprime(z,lambda v:target(v,gram,linear)[0],1e-6),atol=1e-5)

    def test_lognormal_profile_normalization(self):
        rng=np.random.default_rng(2)
        profiles=np.stack([rng.dirichlet(np.ones(12),size=5).T for _ in range(23)])
        center,var=prior_parameters(profiles)
        s=sample_profiles(center,var,rng,100)
        np.testing.assert_allclose(s.sum(axis=1),1)
        self.assertTrue((s>0).all())
        m,c=moment_model(center,var,rng,2048)
        np.testing.assert_allclose(m.sum(0),1)
        self.assertTrue((np.linalg.eigvalsh(c)>0).all())

if __name__=='__main__':unittest.main()
