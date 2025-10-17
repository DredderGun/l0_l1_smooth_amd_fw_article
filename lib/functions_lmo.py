import numpy as np


def lmo_l2_ball(radius, center=None):
    r"""
    The Frank-Wolfe lmo function for the l2 ball:
    x \in {x : ||x - center||_2 <= radius}
    
    Parameters:
    -----------
    radius : float
        Radius of the l2 ball
    center : array-like or None
        Center of the ball. If None, center is set to zero vector
        
    Returns:
    --------
    function
        Linear minimization oracle that projects onto the l2 ball
    """

    def f(g):
        if center is None:
            center_p = np.zeros_like(g)
        else:
            center_p = np.broadcast_to(center, g.shape)
            
        g_norm = np.linalg.norm(g)
        if g_norm < 1e-10:
            return center_p
            
        s = center_p - radius * g/g_norm
        
        assert abs(np.linalg.norm(s - center_p) - radius) <= 1e-10, \
            "Solution does not lie on ball boundary"
            
        return s

    return lambda g: f(g)


def lmo_linf_ball(radius, center=None):
    """
    The Frank-Wolfe linear minimization oracle (LMO) for the l_∞ ball:
    x ∈ {x : ||x - center||_∞ <= radius}
    
    Parameters:
    -----------
    radius : float
        Radius of the l_∞ ball
    center : array-like or None
        Center of the ball. If None, center is set to zero vector
        
    Returns:
    --------
    function
        Linear minimization oracle that returns a vertex of the l_∞ ball
    """
    def f(g):
        if center is None:
            center_p = np.zeros_like(g)
        else:
            center_p = np.array(center)
            
        # For l_∞ ball, the solution is a vertex where we move radius units 
        # in the opposite direction of the gradient's sign
        s = center_p - radius * np.sign(g)
        return s

    return lambda g: f(g)


def lmo_simplex(radius=1):
    """
    The Frank-Wolfe Linear Minimization Oracle (LMO) for the simplex constraint.

    Parameters:
    -----------
    radius : float, optional
        The radius of the simplex. Default is 1.

    Returns:
    --------
    function
        A function that takes a gradient vector `g` and returns the vertex of the simplex
        that minimizes the linear approximation of the objective function.
    """

    def f(g):
        s = np.zeros(g.shape)
        s += 1e-15
        min_indices = np.where(g == np.min(g))[0]
        s[min_indices[0]] = radius
        return s

    return f

