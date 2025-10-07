"""
Author and programmer: 
Mr. Arnut Sutha
Center of Excellence in Applied Mechanics and Structures, Department of Civil 
Engineering, Chulalongkorn University, 10330 Bangkok, Thailand
e-mail:       mynut2009@gmail.com
Researchgate: https://www.researchgate.net/profile/Arnut_Sutha
"""

import numpy as np
import scipy as sp
np.seterr(all='ignore')

from aCS import aCS
from ERADist import ERADist
from ERANataf import ERANataf
from scipy.stats import norm

# ===== (A) หากมีโมดูล EMGM แยกอยู่แล้ว ให้ใช้บรรทัดนี้ =====
# from EMGM import EMGM

# ===== (B) ถ้ายังไม่มี EMGM.py ใช้เวอร์ชันย่อที่นี่ (ปลดคอมเมนต์) =====
# --- BEGIN MINIMAL EMGM (optional) ---
def _loggausspdf_matrix(X, mu, Sigma):
    """X:(d,N), mu:(d,), Sigma:(d,d) -> (N,)"""
    X = np.asarray(X, float)
    d, N = X.shape
    mu = np.asarray(mu, float).reshape(d)
    L  = np.linalg.cholesky(Sigma)
    Xm = X - mu[:, None]
    Y  = np.linalg.solve(L, Xm)
    q  = np.sum(Y * Y, axis=0)
    c  = d * np.log(2.0*np.pi) + 2.0*np.sum(np.log(np.diag(L)))
    return -0.5*(c + q)

def EMGM(X, W, nGM, tol=1e-5, maxiter=500, eps_reg=1e-6, random_state=None):
    """
    X: (d,N), W: (N,), nGM=k -> returns mu(d,k), Sigma(d,d,k), pi(k,)
    """
    rng = np.random.default_rng(random_state)
    X = np.asarray(X, float); d, N = X.shape
    W = np.asarray(W, float).reshape(-1)
    if W.size != N: raise ValueError("W length must equal X.shape[1]")
    if np.sum(W) <= 0: W = np.ones(N)
    W = W / np.sum(W)
    k  = int(nGM)
    # init responsibilities without empty comps
    for _ in range(50):
        labels = rng.integers(0, k, size=N)
        R = np.zeros((N, k)); R[np.arange(N), labels] = 1
        if np.all(R.sum(0) > 0): break
    llh_old = -np.inf
    for _ in range(maxiter):
        # M-step
        Nk = (W[:, None]*R).sum(0) + 1e-12
        pi = Nk / Nk.sum()
        mu = (X @ (W[:, None]*R)) / Nk[None, :]
        Sigma = np.zeros((d, d, k))
        for j in range(k):
            Xc  = X - mu[:, j:j+1]
            Xcw = Xc * np.sqrt((W[:, None]*R[:, j:j+1]).T)
            S   = (Xcw @ Xcw.T) / Nk[j]
            Sigma[:, :, j] = S + eps_reg*np.eye(d)
        # E-step
        logpdf = np.column_stack([_loggausspdf_matrix(X, mu[:, j], Sigma[:, :, j])
                                  for j in range(k)]) + np.log(pi + 1e-300)
        m = np.max(logpdf, axis=1, keepdims=True)
        exp_ = np.exp(logpdf - m)
        llh  = (W * (m.squeeze() + np.log(exp_.sum(1)))).sum()
        R    = exp_
        R    = (R * W[:, None]) / ((R * W[:, None]).sum(0, keepdims=True) + 1e-300)
        if abs(llh - llh_old) < tol * (abs(llh) + 1.0): break
        llh_old = llh
    return mu, Sigma, pi
# --- END MINIMAL EMGM (optional) ---

# ---------- GMM helpers (fit / sample / logpdf) using EMGM ----------
def gmm_fit_em(seeds, k=3, weights=None, random_state=None):
    """
    seeds: (n_dim, n_samples)
    returns dict {'mu','Sigma','pi'} with shapes (d,k),(d,d,k),(k,)
    """
    X = np.asarray(seeds, float)
    d, N = X.shape
    if weights is None:
        W = np.ones(N)/N
    else:
        W = np.asarray(weights, float).reshape(-1)
        if W.size != N: raise ValueError("weights length != number of samples")
        s = W.sum(); W = W/s if s > 0 else np.ones(N)/N
    mu, Sigma, pi = EMGM(X, W, nGM=k, random_state=random_state)
    return {'mu': mu, 'Sigma': Sigma, 'pi': pi}

def gmm_sample(gmm_params, size=1, random_state=None):
    """
    returns samples: (size, d)
    """
    rng = np.random.default_rng(random_state)
    mu, Sigma, pi = gmm_params['mu'], gmm_params['Sigma'], gmm_params['pi']
    d, k = mu.shape[0], mu.shape[1]
    comps = rng.choice(k, size=size, p=pi)
    out = np.zeros((size, d))
    for i, j in enumerate(comps):
        out[i, :] = rng.multivariate_normal(mean=mu[:, j], cov=Sigma[:, :, j])
    return out

def gmm_logpdf(x, gmm_params):
    """
    x: (d,) or (N,d) -> returns log pdf (scalar or (N,))
    """
    x = np.asarray(x, float)
    mu, Sigma, pi = gmm_params['mu'], gmm_params['Sigma'], gmm_params['pi']
    d, k = mu.shape[0], mu.shape[1]
    if x.ndim == 1:
        x = x.reshape(1, -1)
    N = x.shape[0]
    vals = np.zeros((N, k))
    for j in range(k):
        vals[:, j] = _loggausspdf_matrix(x.T, mu[:, j], Sigma[:, :, j])
    vals += np.log(pi.reshape(1, -1) + 1e-300)
    m = np.max(vals, axis=1, keepdims=True)
    return (m + np.log(np.exp(vals - m).sum(axis=1, keepdims=True))).squeeze()

# ---------------- MAS_GMM using our EMGM GMM ----------------
def pi_prop_gmm(gmm_params):
    return gmm_sample(gmm_params, size=1).flatten()

def MAS_GMM(theta_i, gmm_params, g, b, mma, gval_old, random_state=None):
    """
    theta_i: (n,)
    gmm_params: {'mu','Sigma','pi'}
    g: limit-state in u-space (returns scalar)
    b: intermediate threshold (h[j])
    mma: 0 only (independent proposal from GMM)
    """
    if mma == 1:
        raise NotImplementedError("GMM proposal currently supports only mma = 0")

    # propose
    hat_xi  = pi_prop_gmm(gmm_params)
    log_num = gmm_logpdf(hat_xi, gmm_params)
    log_den = gmm_logpdf(theta_i, gmm_params)
    r       = log_num - log_den

    if np.log(np.random.rand()) <= r:
        xi = hat_xi
        accept = 1
    else:
        xi = theta_i
        accept = 0

    # accept if passes subset threshold
    if accept == 1:
        gval = g(xi)
        if gval >= b:
            return xi, gval
        else:
            return theta_i, gval_old
    else:
        return theta_i, gval_old


# ---------------- Main BUS–SuS (with MAS–GMM or aCS) ----------------
def BSuS_MAS_GM(N, p0, c, log_likelihood, distr, alg='mas_gmm', verbose=True,
                     k_gmm=3, random_state=None, max_levels=5):
    """
    Replaces sklearn GaussianMixture by EMGM-based GMM.
    Early-stop if subset level index i > max_levels (default 5).
    """
    rng = np.random.default_rng(random_state)

    # --- sanity check
    if (N * p0 != np.fix(N * p0)) or (1 / p0 != np.fix(1 / p0)):
        raise RuntimeError('N*p0 and 1/p0 must be positive integers. Adjust N and p0 accordingly.')

    # --- distribution transform
    if isinstance(distr, ERANataf):
        n = len(distr.Marginals) + 1
        u2x = lambda u: distr.U2X(u)
    elif isinstance(distr[0], ERADist):
        n = len(distr) + 1
        u2x = lambda u: distr[0].icdf(sp.stats.norm.cdf(u))
    else:
        raise RuntimeError('Incorrect distribution. Please create an ERADist or ERANataf object.')

    # --- BUS LSF in u-space
    ell = np.log(1 / c)
    def h_LSF(u_vec):
        u = np.asarray(u_vec, float).reshape(-1)
        return np.log(sp.stats.norm.cdf(u[-1])) + ell - log_likelihood(u2x(u[0:n-1]).flatten())

    # --- init containers
    j = 0
    lam = 0.6
    max_it = 50
    samplesU = {'seeds': [], 'total': []}
    samplesX = []
    gsort = np.empty((max_it, N))
    h     = np.empty(max_it + 1)  # +1 for h[0] ... h[m]
    prob  = np.empty(max_it)

    # --- Initial MCS in augmented space
    u_j   = rng.standard_normal(size=(n, N))
    geval = np.array([h_LSF(u_j[:, i]) for i in range(N)])

    h[0] = np.inf
    terminated_early = False

    # run until h[j] <= 0 (enter failure) OR reach max_it OR exceed max_levels
    while h[j] > 0 and j < max_it:
        j += 1

        # early-stop guard: if subset level index > max_levels => stop
        if j > max_levels:
            if verbose:
                print(f"Early stop: subset level {j} exceeded max_levels={max_levels}.")
            terminated_early = True
            j -= 1  # step back to last completed level
            break

        idx = np.argsort(geval)
        gsort[j-1, :] = geval[idx]              # keep level-sorted g values
        u_j_sort = u_j[:, idx]
        samplesU['total'].append(u_j_sort.T)

        # intermediate threshold h[j]
        h[j] = np.percentile(geval, p0 * 100, method='midpoint')
        nF   = int(np.sum(geval <= max(h[j], 0)))

        if h[j] <= 0:
            h[j]      = 0
            prob[j-1] = nF / N
        else:
            prob[j-1] = p0

        if verbose:
            print(f"Subset level {j}: h[{j}] = {h[j]:.6g}, nF = {nF}")

        # seeds (fail or near-fail set)
        seeds     = u_j_sort[:, :nF]
        idx_rnd   = rng.permutation(nF)
        rnd_seeds = seeds[:, idx_rnd]
        samplesU['seeds'].append(seeds.T)

        # ===== sampling to form next level =====
        if alg.lower() == 'acs':
            u_j, geval, lam, sigma, accrate = aCS(N, lam, h[j], rnd_seeds, h_LSF)

        elif alg.lower() == 'mas_gmm':
            # --- fit GMM on seeds using EMGM (equal weights)
            weights = np.ones(rnd_seeds.shape[1]) / max(1, rnd_seeds.shape[1])
            # ensure random_state is an int seed for EM initialization
            em_seed = int(rng.integers(0, 2**32 - 1))
            gmm_params = gmm_fit_em(rnd_seeds, k=k_gmm, weights=weights, random_state=em_seed)

            n_dim = rnd_seeds.shape[0]
            u_next  = np.zeros((n_dim, N))
            g_next  = np.zeros(N)

            mma = 0
            for i in range(N):
                theta_old = rnd_seeds[:, i % rnd_seeds.shape[1]]
                gval_old  = h_LSF(theta_old)
                theta_new, gval = MAS_GMM(theta_old, gmm_params, h_LSF, h[j], mma, gval_old)
                u_next[:, i] = theta_new
                g_next[i]    = gval

            u_j   = u_next
            geval = g_next
            sigma = lam = accrate = None

        else:
            raise ValueError(f"Invalid sampling algorithm: {alg}")

    # m = number of completed levels
    m = j
    samplesU['total'].append(u_j.T)

    # --- Trim arrays
    if m < max_it:
        gsort = gsort[:m, :]
        prob  = prob[:m]
        h     = h[:m + 1]

    # --- log-evidence
    log_p_acc = np.sum(np.log(prob)) if prob.size > 0 else -np.inf
    logcE     = log_p_acc - np.log(c)

    # --- back-transform to X (original) + append auxiliary U_d ~ N(0,1) -> Phi(U_d)
    for i in range(m + 1):
        Ui  = samplesU['total'][i]
        pp  = sp.stats.norm.cdf(Ui[:, -1])
        Xi  = np.concatenate((u2x(Ui[:, :-1]), pp.reshape(-1, 1)), axis=1)
        samplesX.append(Xi)

    return h, samplesU, samplesX, logcE, {'terminated_early': terminated_early, 'levels': m}
