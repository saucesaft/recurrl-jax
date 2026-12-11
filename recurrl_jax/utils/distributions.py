import distrax
import jax.numpy as jnp

# float32 tanh rounds to exactly +-1 from about |x| > 8, where atanh is infinite
# and log_prob is NaN. the bound is the largest that stays clear of that.
MAX_ABS_ACTION = 1.0 - 1e-6


class _SquashedGaussian(distrax.Transformed):
    def log_prob(self, value):
        return super().log_prob(jnp.clip(value, -MAX_ABS_ACTION, MAX_ABS_ACTION))


def squashed_gaussian(mean, std):
    """diagonal Gaussian squashed through tanh, sample and log_prob both
    consistent with what actually gets executed in the env.

    the actor's `mean` here is the *pre-tanh* mean; `.sample()` returns
    values already in (-1, 1) and `.log_prob(actions)` expects post-tanh
    actions and applies the tanh Jacobian correction internally.
    """
    base = distrax.MultivariateNormalDiag(mean, std)
    return _SquashedGaussian(base, distrax.Block(distrax.Tanh(), ndims=1))
