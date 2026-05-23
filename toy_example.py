"""
DDIM 2-D toy examples with a multi-mode Gaussian-mixture prior p(x0).

Generates figures:
  - fig1_prior_density.png
  - fig2_global_map.png
  - fig3_ddim_mean_end.png
  - fig4_ddim_localmap_end.png
  - fig5_ddim_localsampling_end.png
  - fig6_diffusion_paths.png   (optional, set SHOW_PATHS=True)

Key per-step predictors for x0*(t, x_t):
  1) posterior_mean(xt, a)      -- E[x0 | xt]
  2) posterior_local_map(xt, a) -- argmax_x0 p(x0 | xt) (component mode)
  3) posterior_sample(xt, a)    -- sample x0 ~ p(x0 | xt)

Notes
-----
- Reverse update is DDIM with variance control 'ETA' (η >= 0). ETA=0 => deterministic DDIM.
- p(x0) is a K-component Gaussian mixture; p(x0|xt) is a K-component Gaussian mixture.
- Analytic posteriors (no grids) => fast and faithful behavior even with many modes.
"""

from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import os
plt.rcParams.update({
    "axes.titlesize": 22,     # title font size
    "axes.labelsize": 20,     # x/y label font size
    "xtick.labelsize": 20,    # tick label size
    "ytick.labelsize": 20,
    "legend.fontsize": 20
})


# ============================ Config =========================================

SEED       = 2025
T_STEPS    = 150            # diffusion steps
N_SAMPLES  = 200            # number of trajectories (end-step samples)
SHOW_PATHS = False          # make fig6 (forward & reverse paths)
N_PATHS    = 8

# ----- NEW: configure how many modes & how to place them -----
K_MODES        = 5          # increase/decrease number of modes here
MODE_SCHEME    = "ring"     # "ring" or "grid"
RING_RADIUS    = 3.2        # distance of ring modes from origin (for "ring")
GRID_SHAPE     = (2, 3)     # rows, cols for "grid" (K will be rows*cols if MODE_SCHEME="grid")
VAR_SCALE      = 0.3       # base variance scale (smaller => tighter modes)
COV_SKEW       = 0.25       # off-diagonal skew magnitude for covariances (|rho| approx)
WEIGHT_SCHEME  = "uniform"  # "uniform" or "custom"

# If you prefer explicit mixture parameters, set USE_EXPLICIT_MIX=True and fill MUS/COVS/WEIGHTS.
USE_EXPLICIT_MIX = False

IMG_DIR="exps/toy_example"

# Example explicit 2-mode mixture (ignored unless USE_EXPLICIT_MIX=True):
MUS_EXPL = [
    np.array([-2.6, -1.1]),
    np.array([ 1.7,  1.3]),
]
COVS_EXPL = [
    np.array([[0.45,  0.18],
              [0.18,  0.70]]),
    np.array([[0.90, -0.25],
              [-0.25, 0.60]]),
]
WEIGHTS_EXPL = [0.62, 0.38]

# DDIM variance knob (η > 0 adds stochasticity; η=0 recovers deterministic DDIM)
ETA = 0

# Plot extents & background resolution
XLIM    = (-6.5, 6.5)
YLIM    = (-6.5, 6.5)
BG_GRID = 241


# ======================= Utilities & Schedule ================================

rng = np.random.default_rng(SEED)

def linear_beta_schedule(T: int, beta_start=1e-6, beta_end=0.02):
    betas = np.linspace(beta_start, beta_end, T, dtype=np.float64)
    alphas = 1.0 - betas
    a_bar = np.cumprod(alphas)
    return betas, alphas, a_bar


# =================== Mixture builders (multi-mode) ===========================

def build_ring_modes(k: int, radius: float, var_scale: float, cov_skew: float):
    mus, covs = [], []
    angles = np.linspace(0, 2*np.pi, k, endpoint=False)
    for th in angles:
        mu = np.array([radius*np.cos(th), radius*np.sin(th)])
        # base diagonal
        s1 = var_scale
        s2 = var_scale * (0.8 + 0.4*np.cos(2*th))  # vary slightly with angle
        # skewed covariance in the rotated frame
        R = np.array([[np.cos(th), -np.sin(th)],
                      [np.sin(th),  np.cos(th)]])
        D = np.array([[s1, 0.0],
                      [0.0, s2]])
        # add an off-diagonal in the local frame, then rotate back
        S_local = D.copy()
        S_local[0,1] = S_local[1,0] = cov_skew * np.sqrt(s1*s2)
        C = R @ S_local @ R.T
        mus.append(mu)
        covs.append(C)
    return mus, covs

def build_grid_modes(shape: tuple[int,int], spacing: float, var_scale: float, cov_skew: float):
    r, c = shape
    xs = (np.arange(c) - (c-1)/2.0) * spacing
    ys = (np.arange(r) - (r-1)/2.0) * spacing
    mus, covs = [], []
    for yi, y in enumerate(ys):
        for xi, x in enumerate(xs):
            mu = np.array([x, y])
            s1 = var_scale
            s2 = var_scale * (0.85 + 0.3*((xi+yi) % 2))
            # orientation alternates
            phi = (xi + 2*yi) * (np.pi/8.0)
            R = np.array([[np.cos(phi), -np.sin(phi)],
                          [np.sin(phi),  np.cos(phi)]])
            D = np.array([[s1, 0.0],
                          [0.0, s2]])
            S_local = D.copy()
            S_local[0,1] = S_local[1,0] = cov_skew * np.sqrt(s1*s2)
            C = R @ S_local @ R.T
            mus.append(mu)
            covs.append(C)
    return mus, covs


# ============ Gaussian Mixture with eigen decomposition (arbitrary K) =========

class GMM2D_Eig:
    """Gaussian mixture prior p(x0) with 2x2 covariances using eigen decomposition."""
    def __init__(self, mus, covs, weights):
        self.K = len(weights)
        self.mus = [np.asarray(m, dtype=float).reshape(2) for m in mus]
        self.weights = np.asarray(weights, dtype=float) / np.sum(weights)

        self.Qs = []   # eigenvectors (2x2)
        self.lams = [] # eigenvalues  (2,)
        for C in covs:
            lam, Q = np.linalg.eigh(C)
            self.Qs.append(Q)
            self.lams.append(lam)

    def global_map(self) -> np.ndarray:
        # Peak height at mu_k: w_k * N(mu_k; mu_k, Σ_k)
        peaks = []
        for k in range(self.K):
            det = float(self.lams[k][0] * self.lams[k][1])
            peaks.append(self.weights[k] / np.sqrt((2*np.pi)**2 * det))
        return self.mus[int(np.argmax(peaks))]

    # Prior PDF at arbitrary points (for background contours)
    def pdf(self, P: np.ndarray) -> np.ndarray:
        # P: (n,2)
        total = np.zeros(P.shape[0])
        for k in range(self.K):
            mu = self.mus[k]; Q = self.Qs[k]; lam = self.lams[k]
            Z = (Q.T @ (P - mu).T).T  # rotate
            comp = np.exp(-0.5*(Z[:,0]**2/lam[0] + Z[:,1]**2/lam[1])) \
                   / np.sqrt((2*np.pi)**2 * (lam[0]*lam[1]))
            total += self.weights[k] * comp
        return total


# ========== Analytic p(x0|xt) components (works for arbitrary K) ==============

def _posterior_components(xt: np.ndarray, a: float, prior: GMM2D_Eig):
    """
    For each component k:
      xt | k ~ N( sqrt(a) mu_k,  a Σ_k + (1-a) I )
    Responsibilities:
      r_k ∝ w_k N(xt; sqrt(a) mu_k, a Σ_k + (1-a) I)
    Posterior per component:
      S_k = ( Σ_k^{-1} + (a/(1-a)) I )^{-1}
      m_k = S_k ( Σ_k^{-1} mu_k + (sqrt(a)/(1-a)) xt )

    Returns:
      r:  (K,)          responsibilities
      mks: list[(2,)]   posterior means per component
      Sks_eigs: list[(2,)] eigenvalues of S_k (for peak height)
    """
    logs = []
    mks = []
    Sks_eigs = []

    for k in range(prior.K):
        mu = prior.mus[k]
        Q  = prior.Qs[k]
        lam = prior.lams[k]  # eigenvalues of Σ_k

        # xt|k covariance eigenvalues: a*lam + (1-a)
        lam_xt = a*lam + (1.0 - a)
        z = Q.T @ (xt - np.sqrt(a)*mu)
        logN = -0.5*(2*np.log(2*np.pi) + np.log(lam_xt[0]*lam_xt[1]) +
                     (z[0]**2/lam_xt[0] + z[1]**2/lam_xt[1]))
        logs.append(np.log(prior.weights[k]) + logN)

        # Posterior
        lam_inv = 1.0/lam
        lam_Sk  = 1.0 / (lam_inv + a / (1.0 - a + 1e-12))
        Sks_eigs.append(lam_Sk)

        t   = (np.sqrt(a)/(1.0 - a + 1e-12)) * xt + (Q @ (lam_inv * (Q.T @ mu)))
        m_k = Q @ (lam_Sk * (Q.T @ t))
        mks.append(m_k)

    logs = np.array(logs)
    r = np.exp(logs - np.max(logs))
    r = r / (r.sum() + 1e-12)
    return r, mks, Sks_eigs


def posterior_mean(xt: np.ndarray, a: float, prior: GMM2D_Eig) -> np.ndarray:
    r, mks, _ = _posterior_components(xt, a, prior)
    out = np.zeros(2)
    for k in range(prior.K):
        out += r[k] * mks[k]
    return out


def posterior_local_map(xt: np.ndarray, a: float, prior: GMM2D_Eig) -> np.ndarray:
    r, mks, Sks = _posterior_components(xt, a, prior)
    # Choose component with largest posterior peak height:
    #   argmax_k r_k * N(m_k; m_k, S_k) = r_k / sqrt((2π)^2 det S_k)
    peaks = []
    for k in range(prior.K):
        det_Sk = float(Sks[k][0] * Sks[k][1])
        peaks.append(r[k] / np.sqrt((2*np.pi)**2 * det_Sk))
    k_star = int(np.argmax(peaks))
    return mks[k_star]


def posterior_sample(xt: np.ndarray, a: float, prior: GMM2D_Eig) -> np.ndarray:
    r, mks, Sks = _posterior_components(xt, a, prior)
    k = rng.choice(prior.K, p=r)
    Q = prior.Qs[k]; lam_Sk = Sks[k]
    z = rng.normal(size=2) * np.sqrt(lam_Sk)
    return mks[k] + Q @ z


# =========================== DDIM with η (>=0) ===============================

def ddim_step(xt, x0_pred, a_t, a_tm1, eta=0.0, rng=None):
    """
    DDIM step with variance control (eta >= 0).
    - xt:       x_t
    - x0_pred:  \hat{x}_0(t, x_t)
    - a_t:      \bar{alpha}_t
    - a_tm1:    \bar{alpha}_{t-1}
    - eta:      variance knob (eta=0 -> deterministic DDIM)
    """
    eps_pred = (xt - np.sqrt(a_t) * x0_pred) / max(np.sqrt(1.0 - a_t), 1e-12)
    frac = (1.0 - a_tm1) / max(1.0 - a_t, 1e-12)
    sigma_t = eta * np.sqrt( max(frac * (1.0 - a_t / max(a_tm1, 1e-12)), 0.0) )
    c0 = np.sqrt(a_tm1)
    c_eps = np.sqrt(max(1.0 - a_tm1 - sigma_t**2, 0.0))
    xtm1 = c0 * x0_pred + c_eps * eps_pred
    if sigma_t > 0.0:
        z = rng.normal(0.0, 1.0, size=xt.shape) if rng is not None else np.random.normal(size=xt.shape)
        xtm1 = xtm1 + sigma_t * z
    return xtm1


def run_ddim(prior, a_bar, predictor, n=N_SAMPLES, eta=ETA, rng=rng):
    outs = np.zeros((n, 2))
    for i in range(n):
        xt = rng.normal(0.0, 1.0, size=2)  # x_T ~ N(0, I)
        for t in reversed(range(1, len(a_bar))):
            a_t = a_bar[t]; a_tm1 = a_bar[t-1]
            x0_pred = predictor(xt, a_t, prior)
            xt = ddim_step(xt, x0_pred, a_t, a_tm1, eta=eta, rng=rng)
        outs[i] = predictor(xt, a_bar[0], prior)
    return outs


# ================================ Plotting ===================================

def background_density(prior: GMM2D_Eig, grid=BG_GRID):
    gx = np.linspace(XLIM[0], XLIM[1], grid)
    gy = np.linspace(YLIM[0], YLIM[1], grid)
    Gx, Gy = np.meshgrid(gx, gy)
    P = np.stack([Gx.ravel(), Gy.ravel()]).T
    Z = prior.pdf(P).reshape(Gx.shape)
    return Gx, Gy, Z

def plot_points_over_density(points, title, filename, prior, gmap=None):
    Gx, Gy, Z = background_density(prior)
    plt.figure(figsize=(7.0, 6.4))
    plt.contourf(Gx, Gy, Z, levels=36)
    if points is not None:
        plt.scatter(points[:,0], points[:,1], s=10, alpha=0.75, c='orange', label=title)
    if gmap is not None:
        plt.scatter([gmap[0]],[gmap[1]], marker='*', s=180,
                    edgecolors='k', c='red', linewidths=1.0, label="Global MAP")
    plt.title(title)
    # plt.xlabel("x"); plt.ylabel("y")
    if points is not None or gmap is not None:
        plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()

def plot_diffusion_paths(prior: GMM2D_Eig, a_bar: np.ndarray, filename: str,
                         n_paths=N_PATHS):
    Gx, Gy, Z = background_density(prior)
    plt.figure(figsize=(7.2, 6.8))
    plt.contourf(Gx, Gy, Z, levels=36)

    # Forward paths
    for _ in range(n_paths):
        # sample component by weights
        k = rng.choice(prior.K, p=prior.weights)
        mu = prior.mus[k]; Q = prior.Qs[k]; lam = prior.lams[k]
        z0 = rng.normal(size=2) * np.sqrt(lam)
        x0 = mu + Q @ z0
        traj = [x0.copy()]
        for t in range(1, len(a_bar)):
            eps = rng.normal(0.0, 1.0, size=2)
            xt = np.sqrt(a_bar[t]) * x0 + np.sqrt(1.0 - a_bar[t]) * eps
            traj.append(xt.copy())
        P = np.array(traj)
        plt.plot(P[:,0], P[:,1], linewidth=1.0, alpha=0.7)

    # Reverse paths (local MAP)
    for _ in range(n_paths):
        xt = rng.normal(0.0, 1.0, size=2)
        traj = [xt.copy()]
        for t in reversed(range(1, len(a_bar))):
            a_t = a_bar[t]; a_tm1 = a_bar[t-1]
            x0_pred = posterior_local_map(xt, a_t, prior)
            xt = ddim_step(xt, x0_pred, a_t, a_tm1, eta=ETA, rng=rng)
            traj.append(xt.copy())
        P = np.array(traj)
        plt.plot(P[:,0], P[:,1], linewidth=1.2, alpha=0.95, linestyle='--')

    plt.title("Diffusion: forward (solid) & DDIM reverse with local MAP (dashed)")
    plt.xlabel("x"); plt.ylabel("y")
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()


# =============================== Main ========================================

def make_mixture():
    if USE_EXPLICIT_MIX:
        mus = MUS_EXPL
        covs = COVS_EXPL
        weights = WEIGHTS_EXPL
    else:
        if MODE_SCHEME == "ring":
            mus, covs = build_ring_modes(K_MODES, RING_RADIUS, VAR_SCALE, COV_SKEW)
            weights = np.ones(len(mus)) / len(mus) if WEIGHT_SCHEME == "uniform" else np.ones(len(mus)) / len(mus)
        elif MODE_SCHEME == "grid":
            r, c = GRID_SHAPE
            mus, covs = build_grid_modes((r, c), spacing=2.8, var_scale=VAR_SCALE, cov_skew=COV_SKEW)
            weights = np.ones(len(mus)) / len(mus) if WEIGHT_SCHEME == "uniform" else np.ones(len(mus)) / len(mus)
        else:
            raise ValueError("MODE_SCHEME must be 'ring' or 'grid'")
    return mus, covs, weights

def main():
    
    
    mus, covs, weights = make_mixture()
    prior = GMM2D_Eig(mus, covs, weights)
    _, _, a_bar = linear_beta_schedule(T_STEPS)
    gmap = prior.global_map()
    os.makedirs(IMG_DIR, exist_ok=True)
    # (1) prior density
    plot_points_over_density(points=None,
                             title="Posterior density: p(x₀|y)",
                             filename=f"{IMG_DIR}/fig1_prior_density.png",
                             prior=prior)

    # (2) global MAP
    plot_points_over_density(points=None,
                             title="Global MAP of p(x₀) (star)",
                             filename=f"{IMG_DIR}/fig2_global_map.png",
                             prior=prior,
                             gmap=np.array(gmap))

    # (3) DDIM with posterior mean per step
    out_mean = run_ddim(prior, a_bar, posterior_mean, n=N_SAMPLES, eta=ETA, rng=rng)
    plot_points_over_density(out_mean,
                             "DPS",
                             f"{IMG_DIR}/fig3_ddim_mean_end.png",
                             prior,
                             gmap=np.array(gmap))

    # (4) DDIM with local MAP per step
    out_map = run_ddim(prior, a_bar, posterior_local_map, n=N_SAMPLES, eta=ETA, rng=rng)
    plot_points_over_density(out_map,
                             "LMAPS",
                             f"{IMG_DIR}/fig4_ddim_localmap_end.png",
                             prior,
                             gmap=np.array(gmap))

    # (5) DDIM with local sampling per step
    out_samp = run_ddim(prior, a_bar, posterior_sample, n=N_SAMPLES, eta=ETA, rng=rng)
    plot_points_over_density(out_samp,
                             "DAPS",
                             f"{IMG_DIR}/fig5_ddim_localsampling_end.png",
                             prior,
                             gmap=np.array(gmap))

    # (6) optional diffusion path overlay
    if SHOW_PATHS:
        plot_diffusion_paths(prior, a_bar, filename="fig6_diffusion_paths.png", n_paths=N_PATHS)

    print("Done. Figures written to current directory:")
    print(f"{IMG_DIR}/fig1_prior_density.png")
    print(f"{IMG_DIR}/fig2_global_map.png")
    print(f"{IMG_DIR}/fig3_ddim_mean_end.png")
    print(f"{IMG_DIR}/fig4_ddim_localmap_end.png")
    print(f"{IMG_DIR}/fig5_ddim_localsampling_end.png")
    if SHOW_PATHS:
        print("  fig6_diffusion_paths.png")

if __name__ == "__main__":
    main()
