"""Scientific checks: gradients, simplex recovery, and an exactly known posterior."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
from scipy.optimize import approx_fprime
from scipy.stats import beta
from models import simplex, posterior, constrained_ls, laplace, metropolis, variational
from reference_uncertainty import gibbs
from uncertain_vi import cavi, dirichlet_kl


class ScientificChecks(unittest.TestCase):
    def test_multinomial_rejects_fractional_expression(self):
        with self.assertRaises(ValueError):
            gibbs(np.array([-1,2]),np.ones((2,2))/2,100,np.random.default_rng(95))
        with self.assertRaises(ValueError):
            gibbs(np.array([.3,.7]),np.ones((2,2))/2,100,np.random.default_rng(95))
    def test_total_variance_allocation_identity(self):
        phi=np.array([[.9,.1],[.1,.9]])
        y=np.array([30,70]);a=y.sum()+2
        chains,info=gibbs(y,phi,100,np.random.default_rng(94),warmup=1000,draws=5000,monitor_allocations=True)
        mu=info['allocation_mean']
        conditional=(np.diag(mu)-np.outer(mu,mu))/(a+1)
        explained=a/(a+1)*info['allocation_mean_covariance']
        np.testing.assert_allclose(np.cov(chains.reshape(-1,2),rowvar=False),conditional+explained,rtol=.08,atol=1e-4)
    def test_integrated_reference_predictive_covariance(self):
        rng=np.random.default_rng(93)
        center=np.array([[.8,.1],[.1,.7],[.1,.2]])
        theta=np.array([.3,.7]);kappa=20.;depth=100
        first=rng.dirichlet(kappa*center[:,0],size=60000)
        second=rng.dirichlet(kappa*center[:,1],size=60000)
        probabilities=theta[0]*first+theta[1]*second
        observed=rng.multinomial(depth,probabilities)/depth
        p=center@theta
        v=sum(theta[j]**2/(kappa+1)*(np.diag(center[:,j])-np.outer(center[:,j],center[:,j])) for j in range(2))
        expected=(np.diag(p)-np.outer(p,p))/depth+(1-1/depth)*v
        np.testing.assert_allclose(np.cov(observed,rowvar=False),expected,rtol=.04,atol=1e-4)
    def test_cavi_prior_and_elbo(self):
        phi=np.ones((10,5))/10
        samples,info=cavi(np.zeros(10),phi,1000,np.random.default_rng(91))
        np.testing.assert_allclose(info['alpha'],np.ones(5))
        self.assertAlmostEqual(info['elbo'],0.,places=8)
        self.assertTrue(info['converged'])
        self.assertAlmostEqual(float(dirichlet_kl(np.array([1.,2.]),np.array([1.,2.]))),0.)

    def test_cavi_fixed_reference_limit(self):
        phi=np.array([[.9,.1],[.1,.9]])
        samples,info=cavi(np.array([30,70]),phi,1e9,np.random.default_rng(92),draws=10000)
        self.assertLess(abs(samples[:,0].mean()-(31/102-.1)/.8),.02)
        self.assertGreaterEqual(info['elbo_min_increment'],-1e-6)
    def test_analytic_gradient_and_jacobian(self):
        rng = np.random.default_rng(22)
        phi = rng.dirichlet(np.ones(20), size=5).T
        y = rng.multinomial(1000, phi @ rng.dirichlet(np.ones(5)))
        z = rng.normal(size=4)
        analytic = posterior(z, y, phi)[1]
        numeric = approx_fprime(z, lambda x: posterior(x, y, phi)[0], 1e-6)
        np.testing.assert_allclose(analytic, numeric, atol=2e-4)
        no_data = posterior(z, np.zeros(20), phi)[0]
        self.assertAlmostEqual(no_data, np.log(simplex(z)).sum())

    def test_simplex_ls_recovers_exact_mixture(self):
        rng = np.random.default_rng(10)
        phi = rng.dirichlet(np.ones(50), size=5).T
        truth = np.array([.05, .1, .2, .3, .35])
        got = constrained_ls(phi @ truth * 100000, phi)
        np.testing.assert_allclose(got, truth, atol=1e-5)
        self.assertAlmostEqual(got.sum(), 1.)
        self.assertGreaterEqual(got.min(), 0)

    def test_mcmc_against_exact_beta_posterior(self):
        # Identity reference: y=(30,70), theta_1 | y ~ Beta(31,71).
        y, phi = np.array([30., 70.]), np.eye(2)
        rng = np.random.default_rng(13)
        _, mode, cov, _ = laplace(y, phi, rng)
        chains, info = metropolis(y, phi, mode, cov, rng)
        samples = chains[:, :, 0].ravel()
        self.assertLess(abs(samples.mean() - 31 / 102), .006)
        np.testing.assert_allclose(np.quantile(samples, [.05, .95]), beta.ppf([.05, .95], 31, 71), atol=.008)
        self.assertLess(info['max_rhat'], 1.05)
        self.assertGreater(info['min_chain_ess'], 100)

    def test_gaussian_vi_on_conjugate_case(self):
        y, phi = np.array([30., 70.]), np.eye(2)
        rng = np.random.default_rng(14)
        _, mode, cov, _ = laplace(y, phi, rng)
        for full in [False, True]:
            samples, info = variational(y, phi, mode, cov, rng, full=full, draws=20000)
            self.assertTrue(info['success'])
            self.assertLess(abs(samples[:, 0].mean() - 31 / 102), .005)
            np.testing.assert_allclose(np.quantile(samples[:, 0], [.05, .95]), beta.ppf([.05, .95], 31, 71), atol=.008)

    def test_batch_posterior_matches_scalar(self):
        rng = np.random.default_rng(20)
        phi = rng.dirichlet(np.ones(10), size=4).T
        y = rng.multinomial(100, phi @ np.ones(4) / 4)
        z = rng.normal(size=(8, 3))
        values, grads = posterior(z, y, phi)
        for j, row in enumerate(z):
            v, g = posterior(row, y, phi)
            self.assertAlmostEqual(v, values[j])
            np.testing.assert_allclose(g, grads[j])

    def test_uncertain_reference_prior_without_data(self):
        phi = np.ones((10, 5)) / 10
        chains, _ = gibbs(np.zeros(10), phi, 1000, np.random.default_rng(16), warmup=20, draws=2000)
        samples = chains.reshape(-1, 5)
        np.testing.assert_allclose(samples.mean(axis=0), np.full(5, .2), atol=.01)
        np.testing.assert_allclose(samples.sum(axis=1), 1.)

    def test_uncertain_reference_fixed_profile_limit(self):
        # As kappa grows, the model approaches the fixed-reference posterior.
        phi = np.array([[.9, .1], [.1, .9]])
        chains, info = gibbs(np.array([30, 70]), phi, 1e9, np.random.default_rng(17), warmup=1000, draws=4000)
        samples = chains[:, :, 0].ravel()
        expected = (beta.ppf([.05, .95], 31, 71) - .1) / .8
        np.testing.assert_allclose(np.quantile(samples, [.05, .95]), expected, atol=.012)
        self.assertLess(info['max_rhat'], 1.05)


if __name__ == '__main__':
    unittest.main()
