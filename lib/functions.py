import numpy as np
import jax
import jax.numpy as jnp


class RSmoothFunction:
    """
    Relatively-Smooth Function, can query f(x) and gradient
    """
    def __call__(self, x):
        assert 0, "RSmoothFunction: __call__(x) is not defined"
        
    def gradient(self, x):
        assert 0, "RSmoothFunction: gradient(x) is not defined"
 
    def func_grad(self, x, flag):
        """
        flag=0: function, flag=1: gradient, flag=2: function & gradient 
        """
        assert 0, "RSmoothFunction: func_grad(x, flag) is not defined"


class LegendreFunction:
    """
    Function of Legendre type, used as the kernel of Bregman divergence for
    composite optimization 
         minimize_{x in C} f(x) + Psi(x) 
    where f is L-smooth relative to a Legendre function h(x),
          Psi(x) is an additional simple convex function.
    """
    def __call__(self, x):
        assert 0, "LegendreFunction: __call__(x) is not defined."
        
    def extra_Psi(self, x):
        return 0
        
    def gradient(self, x):
        assert 0, "LegendreFunction: gradient(x) is not defined."

    def divergence(self, x, y):
        """
        Return D(x,y) = h(x) - h(y) - <h'(y), x-y>
        """
        assert 0, "LegendreFunction: divergence(x,y) is not defined."

    def prox_map(self, g, L):
        """
        Return argmin_{x in C} { Psi(x) + <g, x> + L * h(x) }
        """
        assert 0, "LegendreFunction: prox_map(x, L) is not defined."

    def div_prox_map(self, y, g, L):
        """
        Return argmin_{x in C} { Psi(x) + <g, x> + L * D(x,y)  } 
        default implementation by calling prox_map(g - L*g(y), L)
        """
        assert y.shape == g.shape, "Vectors y and g should have same size." 
        assert L > 0, "Relative smoothness constant L should be positive."
        return self.prox_map(g - L*self.gradient(y), L)


class SquaredL2Norm(LegendreFunction):
    """
    h(x) = (1/2)||x||_2^2
    """       
    def __call__(self, x):
        return 0.5*np.vdot(x, x)

    def gradient(self, x):         
        return x

    def divergence(self, x, y):
        assert x.shape == y.shape, "SquaredL2Norm: x and y not same shape."
        xy = x - y
        return 0.5*np.vdot(xy, xy)

    def prox_map(self, g, L):
        assert L > 0, "SquaredL2Norm: L should be positive."
        return -(1/L)*g
        
    def div_prox_map(self, y, g, L):
        assert y.shape == g.shape and L > 0, "Vectors y and g not same shape."
        return y - (1/L)*g


class LogisticRegression(RSmoothFunction):
    def __init__(self, X, y, alpha=0.01):
        jax.config.update("jax_enable_x64", True)

        self.X = X
        self.y = y
        self.alpha = alpha

        @jax.jit
        def loss_fn(omega, X, y):
            z = y * (X @ omega)
            loss = jax.nn.softplus(-z)  # log(1 + exp(-yXw))
            return jnp.mean(loss)

        self._f = jax.jit(lambda omega: loss_fn(omega, self.X, self.y))
        self._grad = jax.jit(jax.grad(lambda omega: loss_fn(omega, self.X, self.y)))
        self._hess = jax.jit(jax.hessian(lambda omega: loss_fn(omega, self.X, self.y)))

    def f(self, omega):
        return self._f(omega)

    def gradient(self, omega):
        return self._grad(omega)
    
    def func_grad(self, omega, flag=2):
        if flag == 0:
            return self.f(omega)
        
        g = self.gradient(omega)

        if flag == 1:
            return g
        
        f = self.f(omega)
        return f, g
    