import jax
import jax.numpy as jnp
from jax.scipy.linalg import cholesky

from .functions import *


def toeplitz_matrix(n_features, rho):
    idx = jnp.arange(n_features)
    return rho ** jnp.abs(idx[:, None] - idx[None, :])


def hard_FW_log_reg_jax(
    key,
    n_samples,
    n_features,
    radius=1.0,
    domain="l1",        # "l2", "l1", "linf", "simplex"
    k_sparse=5,
    rho=0.95,
    col_scale=10.0,
    flip_y=0.0,
    margin=0.5,
    class_bias=0.0,
    x0_mode="center",
    noise=0.01
):
    """
    Generate a synthetic logistic regression problem suitable for testing 
    Frank–Wolfe–type algorithms in constrained domains.

    The function constructs a correlated Gaussian design matrix, a ground-truth 
    parameter vector constrained to a specified domain (L1, L2, L∞, or simplex), 
    and noisy binary labels. It also returns smoothness parameters and an initial 
    point for optimization.

    Parameters
    ----------
    key : jax.random.PRNGKey
        Random number generator key.
    n_samples : int
        Number of training samples.
    n_features : int
        Number of features.
    radius : float, default=1.0
        Radius of the feasible domain (norm constraint).
    domain : {"l1", "l2", "linf", "simplex"}, default="l1"
        Type of feasible domain:
        - "l1": L1-ball with sparsity pattern,
        - "l2": L2-ball,
        - "linf": L∞-ball,
        - "simplex": probability simplex.
    k_sparse : int, default=5
        Number of nonzero entries in the true parameter vector (for "l1" or "simplex" domains).
    rho : float, default=0.95
        Correlation parameter for the Toeplitz covariance matrix of features.
    col_scale : float, default=10.0
        Exponential scaling factor applied to feature columns. 
        If 1.0, no scaling is applied.
    flip_y : float, default=0.0
        Fraction of labels to flip at random (label noise).
    margin : float, default=0.5
        Scaling factor applied to the linear logits. Controls the separation 
        between classes: larger values make classification easier, smaller values 
        make the problem harder.
    class_bias : float, default=0.0
        Additive bias term in the logits.
    x0_mode : {"center", "vertex"}, default="center"
        Initialization mode for the starting point:
        - "center": the zero vector,
        - "vertex": a random extreme point of the feasible domain.
    noise : float, default=0.01
        Standard deviation of Gaussian noise added to logits before thresholding.

    Returns
    -------
    f : LogisticRegression
        Logistic regression loss function object (data-fitted).
    h : SquaredL2Norm
        Squared L2 regularization function object.
    L : float
        Smoothness parameter with respect to the L2 norm.
    L0 : float
        Baseline smoothness constant (small positive value).
    L1 : float
        Smoothness parameter with respect to the L1 norm.
    x0 : jax.numpy.ndarray, shape (n_features,)
        Initial point for optimization.
    X : jax.numpy.ndarray, shape (n_samples, n_features)
        Design matrix with correlated Gaussian features.
    y : jax.numpy.ndarray, shape (n_samples,)
        Generated binary labels in {-1, +1}.
    """

    key, key_X, key_true, key_noise, key_flip = jax.random.split(key, 5)

    # --- Toeplitz covariance ---
    Sigma = toeplitz_matrix(n_features, rho)
    chol_Sigma = cholesky(Sigma, lower=True)

    Z = jax.random.normal(key_X, shape=(n_samples, n_features))
    X = Z @ chol_Sigma.T

    scales = col_scale ** jnp.linspace(0, 1, n_features)
    X = X * scales[None, :]

    # --- Generate true_omega ---
    if domain in ("l1", "simplex"):
        true_omega = jnp.zeros(n_features)
        supp = jax.random.choice(key_true, n_features, shape=(min(k_sparse, n_features),), replace=False)
        vals = jax.random.uniform(key_true, shape=(supp.shape[0],), minval=0.5, maxval=1.0)
        vals = vals / jnp.sum(jnp.abs(vals)) * radius
        true_omega = true_omega.at[supp].set(vals)

        if domain == "simplex":
            true_omega = jnp.abs(true_omega)
            true_omega = true_omega / jnp.sum(true_omega) * radius

    elif domain == "linf":
        signs = jax.random.choice(key_true, jnp.array([-1.0, 1.0]), shape=(n_features,))
        true_omega = signs * radius

    else:  # l2
        v = jax.random.normal(key_true, shape=(n_features,))
        v = v / (jnp.linalg.norm(v, 2) + 1e-12)
        true_omega = radius * v

    # --- Labels ---
    logits = margin * (X @ true_omega) + class_bias
    y = jnp.sign(logits + noise * jax.random.normal(key_noise, shape=(n_samples,)))

    if flip_y > 0:
        flip_mask = jax.random.uniform(key_flip, shape=(n_samples,)) < flip_y
        y = jnp.where(flip_mask, -y, y)

    y = jnp.where(y == 0, 1, y)

    if domain in ("l1", "simplex"):
        if x0_mode == "center":
            x0 = jnp.zeros(n_features)
        else:
            v = jnp.zeros(n_features)
            idx_vertex = jax.random.randint(key_true, (), 0, n_features)
            v = v.at[idx_vertex].set(radius)
            if domain == "simplex":
                v = v / jnp.sum(v) * radius
            x0 = v
    elif domain == "linf":
        x0 = jnp.zeros(n_features)
    else:  # l2
        x0 = jnp.zeros(n_features)

    row_norms = jnp.linalg.norm(X, axis=1)
    L = jnp.max(row_norms) ** 2
    L1 = jnp.max(row_norms)
    L0 = 1e-12

    f = LogisticRegression(X, y)
    h = SquaredL2Norm()

    return f, h, L, L0, L1, x0, X, y
