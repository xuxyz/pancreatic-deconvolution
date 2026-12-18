"""Gene-specific logistic-normal donor prior and a moment-matched mixture fit.

The method integrates reference variability via Monte Carlo moments. The
multinomial frequency likelihood is approximated by a Gaussian, whose
covariance is frozen at a preliminary fixed-reference estimate. Inference
in this approximate likelihood uses importance sampling on the simplex.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize, root
from scipy.special import logsumexp, gammaln
from models import simplex

def prior_parameters(profiles):
    """Smoothed, normalized donor-by-gene-by-type profiles.
    Estimate per-gene variation on the centered log-ratio scale. Shrink
    towards a type-specific median gene variance (equivalent to 5 donors).
    The center is the arithmetic reference; the lognormal shift corrects
    component means before closure. Closing changes exact mean slightly.
    """
    n=len(profiles)
    center=profiles.mean(0)
    logp=np.log(profiles)
    clr=logp-logp.mean(axis=1,keepdims=True)
    var=clr.var(0,ddof=1)
    pooled=np.median(var,axis=0)
    variance=((n-1)*var+5*pooled)/(n+4)
    variance=np.maximum(variance,1e-6)
    return center, variance

def sample_profiles(center,variance,rng,n):
    logp=np.log(center)[None,:,:] - .5*variance[None,:,:]
    z=logp+rng.normal(size=(n,*center.shape))*np.sqrt(variance)[None,:,:]
    return np.exp(z-logsumexp(z,axis=1,keepdims=True))

def moment_model(center,variance,rng,n=4096):
    draws=sample_profiles(center,variance,rng,n)
    mean=draws.mean(0)
    # Remove last gene: the other frequencies determine it.
    cov=np.stack([np.cov(draws[:,:-1,j],rowvar=False) for j in range(center.shape[1])])
    return mean,cov

def quadratic(y,mean,cov,pilot):
    """Law of total variance, evaluated at pilot for all subsequent theta."""
    depth=y.sum()
    p=(mean@pilot)[:-1]
    v=np.einsum('k,kij->ij',pilot**2,cov)
    s=(np.diag(p)-np.outer(p,p))/depth+(1-1/depth)*v
    # Numerically tiny diagonal regularizer relative to mean diagonal.
    s[np.diag_indices_from(s)] += 1e-9*np.mean(np.diag(s))
    factor=cho_factor(s,check_finite=True)
    a=mean[:-1,:]
    q=y[:-1]/depth
    solved=cho_solve(factor,np.column_stack([a,q]))
    return a.T@solved[:,:a.shape[1]],a.T@solved[:,-1]

def target(z,gram,linear):
    theta=simplex(z)
    logits=np.concatenate([z,np.zeros(z.shape[:-1]+(1,))],axis=-1)
    logtheta=logits-logsumexp(logits,axis=-1,keepdims=True)
    v=-.5*np.sum((theta@gram)*theta,axis=-1)+theta@linear+logtheta.sum(axis=-1)
    score=linear-theta@gram
    grad=(theta*(score-np.sum(theta*score,axis=-1,keepdims=True))+1-theta.shape[-1]*theta)[...,:-1]
    return v,grad

def proposal(z,loc,cov,rng,n):
    d=len(loc);df=5
    chol=np.linalg.cholesky(cov)
    # Proposal is a mixture of two multivariate Student t distributions.
    scale=np.where(rng.uniform(size=n)<.8,1.,2.)
    eps=rng.normal(size=(n,d))*scale[:,None]/np.sqrt(rng.chisquare(df,n)[:,None]/df)
    draws=loc+eps@chol.T
    u=np.linalg.solve(chol,(draws-loc).T).T
    dist=(u*u).sum(1)
    constant=gammaln((df+d)/2)-gammaln(df/2)-d/2*np.log(df*np.pi)-np.log(np.diag(chol)).sum()
    logq=constant+np.logaddexp(np.log(.8)-(df+d)/2*np.log1p(dist/df),
                  np.log(.2)-d*np.log(2)-(df+d)/2*np.log1p(dist/(4*df)))
    return draws,logq

def fit_moments(y,mean,cov,pilot,rng):
    gram,linear=quadratic(y,mean,cov,pilot)
    start=np.log(np.maximum(pilot[:-1],1e-5)/max(pilot[-1],1e-5))
    def objective(z):
        val,grad=target(z,gram,linear)
        return -val,-grad
    opt=minimize(objective,start,method='BFGS',jac=True,options={'gtol':1e-6,'maxiter':300})
    z=opt.x
    # The quadratic can have a large additive constant, leading BFGS to
    # terminate due to floating-point cancellation. Refine the score directly.
    if np.max(abs(opt.jac))>1e-3:
        refined=root(lambda v:objective(v)[1],z,tol=1e-10)
        if np.max(abs(refined.fun)) < np.max(abs(opt.jac)):
            z=refined.x
    gradient=float(np.max(abs(objective(z)[1])))
    if gradient>1e-2:
        raise ArithmeticError(f'posterior mode gradient {gradient}')
    d=len(z)
    h=np.column_stack([(objective(z+np.eye(d)[j]*1e-4)[1]-objective(z-np.eye(d)[j]*1e-4)[1])/2e-4 for j in range(d)])
    eig,vec=np.linalg.eigh((h+h.T)/2)
    cov_z=(vec/np.maximum(eig,1e-4))@vec.T
    for n in [8192,32768,131072]:
        s,logq=proposal(z,z,cov_z,rng,n)
        w=target(s,gram,linear)[0]-logq
        w=np.exp(w-logsumexp(w))
        ess=1/(w@w)
        if ess>=1000:break
    # Resample deterministic stratified quantiles of the importance CDF.
    indices=np.searchsorted(np.cumsum(w), (np.arange(12000)+rng.random(12000))/12000)
    draws=simplex(s[np.minimum(indices,n-1)])
    return draws,dict(ess=float(ess),proposals=n,passed=bool(ess>=1000),
                      gradient=gradient)
