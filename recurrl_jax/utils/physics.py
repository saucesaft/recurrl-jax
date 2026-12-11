"""
MJX physics backend selection: impl='jax' (default) or impl='warp' (MuJoCo Warp).

usage:
    sys = physics.put_model(mj_model, impl)
    template = physics.make_data(mj_model, impl, num_envs, nacon_per_env, njmax)
    # per-env data: vmap a function that .replace()s the template
    # (qpos, qvel, ctrl, ...) and calls mjx.forward; never vmap make_data.

warp notes:
    - contact buffers are one pool shared by the whole batch (naconmax =
      nacon_per_env * num_envs), not a per-env axis. contacts beyond it are
      dropped and robots fall through the floor; check overflow_frac().
    - shared leaves have no batch axis, so per-env tree ops (gather, scatter,
      where) must skip them: use is_shared_leaf / tree_where.
    - no autodiff through the physics.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx

IMPLS = ('jax', 'warp')


def check_impl(impl: str) -> str:
    if impl not in IMPLS:
        raise ValueError(f"unknown physics impl {impl!r}, expected one of {IMPLS}")
    return impl


def put_model(mj_model: mujoco.MjModel, impl: str = 'jax'):
    return mjx.put_model(mj_model, impl=check_impl(impl))


def make_data(
    mj_model: mujoco.MjModel,
    impl: str = 'jax',
    num_envs: int = 1,
    nacon_per_env: int | None = None,
    njmax: int | None = None,
):
    """unbatched data template for a batch of ``num_envs`` envs.

    nacon_per_env: warp contact budget per env (the shared pool gets
        nacon_per_env * num_envs). None uses mujoco_warp's per-world guess.
    njmax: warp constraint rows per env. None keeps the mjx default.
    """
    check_impl(impl)
    if impl == 'jax':
        return mjx.make_data(mj_model, impl='jax')
    if nacon_per_env is None:
        from mujoco.mjx.third_party.mujoco_warp._src.io import _default_nconmax
        nacon_per_env = _default_nconmax(mj_model)
    kw = {'naconmax': int(nacon_per_env) * int(num_envs)}
    if njmax is not None:
        kw['njmax'] = int(njmax)
    return mjx.make_data(mj_model, impl='warp', **kw)


def is_warp(x) -> bool:
    """True for a warp mjx Model or Data."""
    return getattr(getattr(x, 'impl', None), 'value', None) == 'warp'


def batch_data(template, num_envs: int):
    """stack ``num_envs`` copies of an unbatched template (shared leaves stay shared)."""
    return jax.vmap(lambda _: template)(jnp.arange(num_envs))


def env_contacts(data, geoms_a, geom_b: int, num_envs: int) -> jax.Array:
    """(num_envs,) bool: any touching (dist < 0) warp contact between a geom in
    ``geoms_a`` and ``geom_b``."""
    impl = data._impl
    g = impl.contact__geom
    valid = (jnp.arange(g.shape[0]) < impl.nacon[0]) & (impl.contact__dist < 0)
    a = jnp.asarray(geoms_a)
    hit = ((jnp.isin(g[:, 0], a) & (g[:, 1] == geom_b))
           | (jnp.isin(g[:, 1], a) & (g[:, 0] == geom_b))) & valid
    return jnp.zeros(num_envs, bool).at[impl.contact__worldid].max(hit, mode='drop')


def _shared_names():
    try:
        from mujoco.mjx.warp.types import DATA_NON_VMAP
    except ImportError:
        return frozenset()
    return frozenset(DATA_NON_VMAP)


_SHARED = _shared_names()


def is_shared_leaf(path) -> bool:
    """True for warp data leaves shared by the whole batch (no env axis)."""
    if len(path) < 2:
        return False
    parent, last = path[-2], path[-1]
    return (getattr(parent, 'name', None) == '_impl'
            and getattr(last, 'name', None) in _SHARED)


def tree_map_batched(fn, tree, *rest):
    """tree_map over per-env leaves; shared warp leaves are taken from ``tree``."""
    return jax.tree_util.tree_map_with_path(
        lambda p, x, *xs: x if is_shared_leaf(p) else fn(x, *xs), tree, *rest)


def tree_where(mask: jax.Array, on_true, on_false):
    """per-env select; mask is (num_envs,). shared warp leaves come from on_false."""
    def sel(f, t):
        m = mask.reshape(mask.shape + (1,) * (f.ndim - mask.ndim))
        return jnp.where(m, t, f)
    return tree_map_batched(sel, on_false, on_true)


def overflow_frac(data) -> jax.Array:
    """fraction of envs whose warp buffers overflowed this episode (0 for jax)."""
    impl = getattr(data, '_impl', None)
    overflow = getattr(impl, 'overflow', None)
    if overflow is None:
        return jnp.zeros(())
    return jnp.mean((overflow != 0).astype(jnp.float32))
