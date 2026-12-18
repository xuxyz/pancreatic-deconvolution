"""Fixed-reference multinomial deconvolution. All Gaussian approximations use K-1 ALR coordinates.

The last cell type is the reference category: z_j = log(theta_j/theta_K).
The transformed Dirichlet(1) prior includes the Jacobian sum(log(theta)).
These implementations are small scientific baselines, not BayesPrism.
"""
import numpy as np
from scipy.optimize import minimize, approx_fprime
from scipy.special import logsumexp, ndtri
from scipy.stats import qmc, norm


def simplex(z):
    z = np.asarray(z)
    logits = np.concatenate([z, np.zeros(z.shape[:-1] + (1,))], axis=-1)
    return np.exp(logits - logsumexp(logits, axis=-1, keepdims=True))


def posterior(z, y, phi):
    """Return log posterior and analytic gradient; accept a batch of z rows."""
    theta = simplex(z)
    p = np.maximum(theta @ phi.T, 1e-300)
    value = np.sum(y * np.log(p), axis=-1) + np.log(theta).sum(axis=-1)
    score = (y / p) @ phi
    gradient = (theta * (score - y.sum()) + 1 - phi.shape[1] * theta)[..., :-1]
    return value, gradient


def constrained_ls(y, phi):
    """Solve nonnegative least squares WITH a simplex constraint (not post-normalization)."""
    target = y / y.sum()
    scale = 1 / np.maximum(np.sum(phi * phi), 1e-12)
    def fun(t):
        r = phi @ t - target
        return scale * np.dot(r, r) / 2, scale * phi.T @ r
    fit = minimize(fun, np.ones(phi.shape[1]) / phi.shape[1], jac=True,
                   method='SLSQP', bounds=[(0, 1)] * phi.shape[1],
                   constraints={'type': 'eq', 'fun': lambda t: t.sum() - 1,
                                'jac': lambda t: np.ones_like(t)},
                   options={'ftol': 1e-14, 'maxiter': 500})
    if not fit.success:
        raise RuntimeError('Simplex LS failed: ' + fit.message)
    return fit.x


def laplace(y, phi, rng, draws=3000):
    start = np.maximum(constrained_ls(y, phi), 1e-4)
    z0 = np.log(start[:-1] / start[-1])
    def fun(z):
        v, g = posterior(z, y, phi)
        return -v, -g
    fit = minimize(fun, z0, jac=True, method='BFGS',
                   options={'gtol': 1e-5, 'maxiter': 400})
    grad_norm = np.max(np.abs(fun(fit.x)[1]))
    if not fit.success and grad_norm > 1e-3:
        raise RuntimeError(f'Posterior mode failed: {fit.message}, gradient={grad_norm}')
    h = np.atleast_2d(approx_fprime(fit.x, lambda z: fun(z)[1], epsilon=1e-4))
    h = (h + h.T) / 2
    eig, vec = np.linalg.eigh(h)
    if eig.min() <= 0:
        raise RuntimeError('Posterior Hessian is not positive definite')
    cov = (vec / eig) @ vec.T
    samples = simplex(rng.multivariate_normal(fit.x, cov, size=draws))
    return samples, fit.x, cov, float(grad_norm)


def variational(y, phi, mode, cov, rng, full=False, draws=5000):
    """Reparameterized Gaussian VI using fixed scrambled Sobol normal quadrature.

    Two independently scrambled fits are checked by the caller. The reported ELBO
    is an approximation with constants omitted and is not a model evidence.
    """
    d = len(mode)
    eps = ndtri(np.clip(qmc.Sobol(d, scramble=True, seed=int(rng.integers(2**31))).random_base2(9), 1e-9, 1 - 1e-9))
    rows, cols = np.tril_indices(d)
    diagonal = rows == cols
    if full:
        c = np.linalg.cholesky(cov)
        init = c[rows, cols].copy()
        init[diagonal] = np.log(init[diagonal])
    else:
        # Reverse-KL optimum for a Gaussian target has variance 1/precision_jj.
        init = -.5 * np.log(np.diag(np.linalg.inv(cov)))
    x0 = np.r_[mode, init]

    def unpack(x):
        if full:
            c = np.zeros((d, d))
            c[rows, cols] = x[d:]
            c[np.diag_indices(d)] = np.exp(x[d:][diagonal])
        else:
            c = np.diag(np.exp(x[d:]))
        return c

    def objective(x):
        c = unpack(x)
        val, g = posterior(x[:d] + eps @ c.T, y, phi)
        elbo = val.mean() + np.log(np.diag(c)).sum()
        gm = g.mean(axis=0)
        gc = g.T @ eps / len(eps)
        if full:
            grad = gc[rows, cols].copy()
            grad[diagonal] = grad[diagonal] * np.diag(c) + 1
        else:
            grad = np.diag(gc) * np.diag(c) + 1
        return -elbo, -np.r_[gm, grad]

    bounds = [(None, None)] * d + ([(-9, 3) if b else (None, None) for b in diagonal] if full else [(-9, 3)] * d)
    fit = minimize(objective, x0, jac=True, method='L-BFGS-B', bounds=bounds,
                   options={'maxiter': 300, 'ftol': 1e-12, 'gtol': 1e-5})
    c = unpack(fit.x)
    samples = simplex(fit.x[:d] + rng.normal(size=(draws, d)) @ c.T)
    return samples, {'success': bool(fit.success), 'gradient_max': float(np.max(np.abs(fit.jac))),
                     'approx_elbo': float(-fit.fun), 'iterations': fit.nit}


def rhat_ess(chains):
    """Rank-normalized folded split R-hat and conservative per-chain ESS.

    ESS uses Geyer's initial-positive/monotone autocorrelation-pair sequence;
    minimum over chains is reported. This is not a replacement for trace plots.
    """
    from scipy.stats import rankdata
    m, n, k = chains.shape
    half = n // 2
    split = np.concatenate([chains[:, :half], chains[:, -half:]], axis=0)
    def basic(x):
        within = np.var(x, axis=1, ddof=1).mean(axis=0)
        between = half * np.var(x.mean(axis=1), axis=0, ddof=1)
        return np.sqrt(((half - 1) / half * within + between / half) / within)
    def ranks(x):
        flat = x.reshape(-1, k)
        r = np.stack([rankdata(flat[:, j]) for j in range(k)], axis=1)
        return norm.ppf((r - .375) / (len(flat) + .25)).reshape(x.shape)
    rhat = np.maximum(basic(ranks(split)), basic(ranks(np.abs(split - np.median(split, axis=(0, 1))))))
    ess = []
    for j in range(k):
        chain_ess = []
        for c in chains[:, :, j]:
            c = c - c.mean()
            f = np.fft.rfft(c, n=2*n)
            ac = np.fft.irfft(f * f.conjugate())[:n]
            ac = ac / ac[0]
            pairs = ac[:n // 2 * 2].reshape(-1, 2).sum(axis=1)
            stop = np.flatnonzero(pairs <= 0)
            pairs = pairs[:stop[0]] if len(stop) else pairs
            tau = max(1., -1 + 2 * np.minimum.accumulate(pairs).sum())
            chain_ess.append(n / tau)
        ess.append(min(chain_ess))
    return rhat, np.asarray(ess)


def metropolis(y, phi, mode, cov, rng, warmup=3000, draws=8000):
    """Four independent random-walk Metropolis chains, scaled in Laplace coordinates.

    Proposal scales adapt during warmup ONLY; retained chains use fixed proposals.
    """
    d = len(mode)
    c = np.linalg.cholesky(cov)
    z = mode + rng.normal(size=(4, d)) @ c.T * 2
    lp = posterior(z, y, phi)[0]
    logscale = np.full(4, np.log(2.38 / np.sqrt(d)))
    chains = np.empty((4, draws, d + 1))
    accepted = np.zeros(4)
    for i in range(warmup + draws):
        proposal = z + (rng.normal(size=(4, d)) * np.exp(logscale)[:, None]) @ c.T
        pp = posterior(proposal, y, phi)[0]
        accept = np.log(rng.uniform(size=4)) < pp - lp
        z[accept], lp[accept] = proposal[accept], pp[accept]
        if i < warmup:
            logscale += (i + 10) ** (-.6) * (accept - .234)
        else:
            chains[:, i - warmup] = simplex(z)
            accepted += accept
    rhat, ess = rhat_ess(chains)
    return chains, {'max_rhat': float(rhat.max()), 'min_chain_ess': float(ess.min()),
                    'acceptance_min': float((accepted / draws).min()),
                    'acceptance_max': float((accepted / draws).max()),
                    'warmup_per_chain': warmup, 'draws_per_chain': draws}
