"""Conjugate mean-field VI for the uncertain-reference model (one LDA document).

q(theta)=Dir(a), q(phi_k)=Dir(b_k), q(assignments)=product Categorical(r_g).
This factorization omits theta-profile dependence even though Dir(theta) itself
has simplex covariance. The exact ELBO below omits only the count likelihood's
multinomial coefficient, which is constant for a given observation.
"""
import numpy as np
from scipy.special import digamma, gammaln, logsumexp, polygamma


def log_gamma_difference(a,b):
    """Stable logGamma(a)-logGamma(b) for nearby very large parameters."""
    a,b=np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float))
    delta=a-b
    near=(b>1e5)&(np.abs(delta)/b<.001)
    result=gammaln(a)-gammaln(b)
    if np.any(near):
        x=b[near];d=delta[near]
        result=np.array(result,copy=True)
        result[near]=d*digamma(x)+d*d/2*polygamma(1,x)+d**3/6*polygamma(2,x)+d**4/24*polygamma(3,x)
    return result


def dirichlet_kl(a, b, axis=0):
    a0, b0 = a.sum(axis=axis), b.sum(axis=axis)
    result=(log_gamma_difference(a0,b0) - np.sum(log_gamma_difference(a,b),axis=axis)
            + np.sum((a-b) * (digamma(a)-np.expand_dims(digamma(a0), axis)), axis=axis))
    delta=a-b;delta0=delta.sum(axis=axis)
    near=np.all((b>1e5)&(np.abs(delta)/b<.001),axis=axis)
    # KL is a Bregman divergence of log B. Expanding the divergence itself
    # avoids cancellation of O(delta*log(b)) terms when its value is tiny.
    safe_b=np.maximum(b,1e5)
    stable=np.zeros_like(result)
    for power,coefficient in [(2,.5),(3,1/3),(4,1/8)]:
        stable+=coefficient*((delta**power*polygamma(power-1,safe_b)).sum(axis=axis)-delta0**power*polygamma(power-1,b0))
    return np.where(near,stable,result)


def cavi(y, phibar, kappa, rng, draws=5000, maxiter=2000, tol=1e-8):
    y = np.asarray(y, float)
    prior = kappa * phibar
    k = phibar.shape[1]
    a = 1 + y.sum() / k * np.ones(k)
    b = prior.copy()
    previous = -np.inf
    history = []
    for iteration in range(maxiter):
        elogphi = digamma(b) - digamma(b.sum(axis=0))
        elogtheta = digamma(a) - digamma(a.sum())
        lr = elogphi + elogtheta
        r = np.exp(lr-logsumexp(lr, axis=1, keepdims=True))
        n = y[:, None] * r
        a = 1 + n.sum(axis=0)
        b = prior + n
        elogphi = digamma(b) - digamma(b.sum(axis=0))
        elogtheta = digamma(a) - digamma(a.sum())
        elbo = (n * (elogphi+elogtheta-np.log(np.maximum(r, 1e-300)))).sum()
        elbo -= dirichlet_kl(a, np.ones(k)) + dirichlet_kl(b, prior).sum()
        history.append(float(elbo))
        if np.isfinite(previous) and elbo < previous - 1e-6:
            raise RuntimeError('CAVI ELBO decreased')
        if np.isfinite(previous) and abs(elbo-previous) < tol * (1+abs(previous)):
            break
        previous = elbo
    samples = rng.dirichlet(a, size=draws)
    return samples, {'iterations': iteration+1, 'converged': iteration+1 < maxiter,
                     'elbo': float(elbo), 'elbo_min_increment': float(np.min(np.diff(history))) if len(history)>1 else 0.,
                     'variational_alpha_sum': float(a.sum()), 'alpha': a, 'profile_alpha': b}
