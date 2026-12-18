"""Prototype of the proposal's uncertain-reference model, using conjugate Gibbs sampling.

phi_k ~ Dirichlet(kappa * phibar_k), theta ~ Dirichlet(1),
y ~ Multinomial(L, phi @ theta).

Augment each observed gene count with its unobserved cell-type allocation.
This samples the actual proposed model rather than widening fixed-model intervals.
"""
import numpy as np
from models import rhat_ess


def gibbs(y, phibar, kappa, rng, warmup=3000, draws=8000, chains=4, monitor_allocations=False):
    if not (kappa > 0 and np.all(phibar > 0) and np.allclose(phibar.sum(axis=0), 1)):
        raise ValueError('Need positive normalized reference profiles and positive concentration')
    observed=np.asarray(y)
    if observed.ndim!=1 or len(observed)!=phibar.shape[0] or not np.isfinite(observed).all() or (observed<0).any() or not np.equal(observed,np.floor(observed)).all():
        raise ValueError('Multinomial observations must be finite nonnegative integer counts matching the gene dimension')
    y = observed.astype(np.int64)
    g, k = phibar.shape
    phi = np.broadcast_to(phibar, (chains, g, k)).copy()
    theta = rng.dirichlet(np.ones(k), size=chains)
    saved = np.empty((chains, draws, k))
    allocation_means=np.empty((chains,draws,k)) if monitor_allocations else None
    for iteration in range(warmup + draws):
        weights = phi * theta[:, None, :]
        remaining_weight = weights.sum(axis=2)
        remaining_count = np.broadcast_to(y, (chains, g)).copy()
        allocation = np.empty((chains, g, k), dtype=np.int64)
        # Sequential binomials exactly sample each gene's multinomial allocation.
        for j in range(k - 1):
            probability = np.divide(weights[:, :, j], remaining_weight,
                                    out=np.zeros_like(remaining_weight), where=remaining_weight > 0)
            probability = np.clip(probability, 0, 1)
            allocation[:, :, j] = rng.binomial(remaining_count, probability)
            remaining_count -= allocation[:, :, j]
            remaining_weight = np.maximum(remaining_weight - weights[:, :, j], 0)
        allocation[:, :, -1] = remaining_count
        theta_gamma = rng.gamma(1 + allocation.sum(axis=1))
        theta = theta_gamma / theta_gamma.sum(axis=1, keepdims=True)
        phi_gamma = rng.gamma(kappa * phibar + allocation)
        phi = phi_gamma / phi_gamma.sum(axis=1, keepdims=True)
        if iteration >= warmup:
            saved[:, iteration - warmup] = theta
            if monitor_allocations:
                allocation_means[:,iteration-warmup]=(1+allocation.sum(axis=1))/(y.sum()+k)
    rhat, ess = rhat_ess(saved)
    info={'max_rhat': float(rhat.max()), 'min_chain_ess': float(ess.min()),
          'kappa': float(kappa), 'warmup_per_chain': warmup, 'draws_per_chain': draws}
    if monitor_allocations:
        flat=allocation_means.reshape(-1,k)
        info['allocation_mean']=flat.mean(axis=0)
        info['allocation_mean_covariance']=np.cov(flat,rowvar=False)
    return saved,info
