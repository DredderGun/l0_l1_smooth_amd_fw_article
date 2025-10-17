import numpy as np
import time
import math


def FW_alg_div_step(
    f, h, L, x0, maxitrs, gamma, lmo,
    epsilon=1e-14, linesearch=True, ls_ratio=2,
    verbose=True, verbskip=1
):
    if ls_ratio < 1:
        raise ValueError("ls_ratio must be >= 1")
    if L <= 0:
        raise ValueError("Initial L must be positive")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")

    if verbose:
        print("\nFW adaptive algorithm")
        print("     k      F(x)         Lk       time")

    start_time = time.time()
    F, Ls, T = [], [], []
    delta = 1e-6

    x = np.copy(x0)

    for k in range(maxitrs):
        fx, g = f.func_grad(x)
        F.append(fx + h.extra_Psi(x))
        T.append(time.time() - start_time)

        s_k = lmo(g)
        d_k = s_k - x
        div = h.divergence(s_k, x)
        if div == 0:
            div = delta

        grad_d_prod = np.dot(g.ravel(), d_k.ravel())
        if 0 < grad_d_prod <= delta:
            grad_d_prod = 0.0

        if grad_d_prod > 0:
            raise ValueError("grad_d_prod must be non-positive")

        if linesearch:
            L = L / ls_ratio

        while True:
            alpha_k = min(
                (-grad_d_prod / (2 * L * div)) ** (1 / (gamma - 1)),
                1.0
            )
            x1 = x + alpha_k * d_k

            if not linesearch:
                break

            assert not math.isinf(L), "L is infinite"

            if f.func_grad(x1, flag=0) <= fx + alpha_k * grad_d_prod + alpha_k ** gamma * L * div:
                break

            L = L * ls_ratio

        x = x1
        Ls.append(L)

        if verbose and k % verbskip == 0:
            print(f"{k:6d}  {F[k]:10.3e}  {L:10.3e}  {T[k]:6.1f}")

        if k > 0 and abs(F[k] - F[k - 1]) < epsilon:
            break

    return x, np.array(F), np.array(Ls), np.array(T)


def FW_alg_L0_L1_shortest_step(
    f, h, L0, L1, x0, maxitrs, gamma, lmo, epsilon=1e-14,
    linesearch=True, ls_ratio=2, verbose=True, verbskip=1
):
    r"""
    Frank-Wolfe algorithm for (L0, L1)-smooth functions with shortest-step rule.

    This routine minimizes a composite objective of the form

        F(x) = f(x) + h.extra_Psi(x),

    where `f` is (L0, L1)-smooth. The step-size (this is quite similar to the classic shortest-step rule):

        alpha_k = min( [ -<∇f(x), d> / (a_k * D(s, x) * e) ]^(1 / (γ - 1)), 1 ),

    where `d = s - x`, `s` is returned by the Linear Minimization Oracle (LMO),
    `D(s, x)` is a divergence measure provided by `h`, `a_k = L0 + L1 * ||∇f(x)||`,
    and `γ > 1` is a curvature parameter.

    Parameters
    ----------
    f : object
        Target function.
    h : object with a convex penalty term.
    L0 : float
        Initial zero-order smoothness parameter (must be nonnegative).
    L1 : float
        Initial first-order smoothness parameter (must be nonnegative).
    x0 : ndarray
        Initial feasible point.
    maxitrs : int
        Maximum number of iterations.
    gamma : float
        Exponent in the shortest-step rule, must satisfy `γ > 1`.
    lmo : callable
        Linear Minimization Oracle (LMO).
    epsilon : float, optional (default=1e-14)
        Stopping tolerance on successive objective values.
    linesearch : bool, optional (default=True)
        Whether to use line search or not.
    ls_ratio : float, optional (default=2)
        Factor by which `(L0, L1)` are scaled during line search. Must be >= 1.
    verbose : bool, optional (default=True)
        If True, prints progress information.
    verbskip : int, optional (default=1)
        Frequency (in iterations) of verbose output.

    Returns
    -------
    x : ndarray
        Final iterate.
    F : ndarray
        Array of objective values across iterations.
    Ls : ndarray
        Sequence of smoothness constants `a_k = L0 + L1 * ||∇f(x)||`.
    T : ndarray
        Cumulative runtime (in seconds) at each iteration.
    """
    if ls_ratio < 1:
        raise ValueError("ls_ratio must be >= 1")
    if L0 < 0 or L1 < 0:
        raise ValueError("Initial L must be positive")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")

    if verbose:
        print("\nFW (L0,L1)-smooth algorithm with shortest-step rule")
        print("     k        F(x)          a_k           L0            L1        alpha        time")


    start_time = time.time()
    F, Ls, T = [], [], []
    delta = 1e-8

    x = np.copy(x0)
    toggle = 0

    for k in range(maxitrs):
        fx, g = f.func_grad(x)
        F.append(fx + h.extra_Psi(x))
        T.append(time.time() - start_time)
        s_k = lmo(g)
        d_k = s_k - x
        div = h.divergence(s_k, x)
        if div == 0:
            div = delta

        grad_d_prod = np.dot(g.ravel(), d_k.ravel())
        if 0 < grad_d_prod <= delta:
            grad_d_prod = 0
        if grad_d_prod > 0:
            raise ValueError("⟨∇f(x), d⟩ must be nonpositive (LMO issue).")

        g_norm = np.linalg.norm(g)
        a_k = L0 + L1 * g_norm
        
        if linesearch:
            L0 /= ls_ratio + L0 / a_k
            L1 /= ls_ratio + (L1 * g_norm) / a_k

        while True:
            a_k = L0 + L1 * g_norm
            # attention: in case of euklidian divergence, we have div = 0.5 ||s-x||^2
            # so we already have 2 power in the denominator
            alpha_k = min((-grad_d_prod / (a_k * div * np.e)) ** (1 / (gamma - 1)), 1) 
            x1 = x + alpha_k * d_k

            if not linesearch:
                break
                
            if f.func_grad(x1, flag=0) <= fx + alpha_k * grad_d_prod + alpha_k ** gamma * (a_k / 2) * np.e * div:
                break

            if toggle == 0:
                L0 *= ls_ratio - L0 / a_k
                toggle = 1
            else:
                L1 *= ls_ratio - (L1 * g_norm) / a_k
                toggle = 0

        x = x1

        Ls.append(a_k)
        if verbose and k % verbskip == 0:
            print(f"{k:6d}   {F[k]:10.3e}   {Ls[k]:10.3e}   {L0:10.3e}   {L1:10.3e}   {alpha_k:10.3e}   {T[k]:6.1f}")

        if k > 0 and abs(F[k] - F[k - 1]) < epsilon:
            break

    return x, np.array(F), np.array(Ls), np.array(T)

