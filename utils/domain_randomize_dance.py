import jax
from mujoco import mjx
import numpy as np
import jax.numpy as jnp
from typing import Dict, Any


TORSO_BODY_ID = 16
DR_RANGE = {
    "pair_friction": (0.5, 1.5),
    "dof_frictionloss_scale": (0.75, 1.25),
    "dof_armature_scale": (1.0, 1.05),
    "torso_ipos_delta": (-0.15, 0.15),
    "body_mass_scale": (0.75, 1.25),
    "torso_mass_delta": (-1.0, 1.0),
    "qpos0_jitter": (-0.05, 0.05)
}


def domain_randomize(model: mjx.Model, rngs: jax.Array, modified_items: Dict[str, Any]):
    """
    Randomizes a MuJoCo-on-JAX model for multiple parallel environments.

    Args:
      model: The base MuJoCo model (not yet batched).
      rngs: A JAX PRNGKey batched for each environment.

    Returns:
      A tuple of the batched model and its corresponding in_axes for vmap.
    """

    num_envs = rngs.shape[0]

    # --- Case 1: External modifications provided (不执行 DR) ---
    if modified_items:
        vmap_models = jax.tree_util.tree_map(
            lambda x: jnp.broadcast_to(x, (num_envs,) + x.shape), model
        )
        in_axes = jax.tree_util.tree_map(lambda x: 0, model)

        nbody = model.nbody
        ndof = model.nq - 7

        # 定义单环境的中性值（通常为缩放因子 1.0 或增量 0.0）
        single_env_neutral_params = {
            "pair_friction": jnp.array(1.0, dtype=jnp.float32),
            "dof_frictionloss_scale": jnp.ones((ndof,), dtype=jnp.float32),
            "dof_armature_scale": jnp.ones((ndof,), dtype=jnp.float32),
            "torso_ipos_delta": jnp.zeros((3,), dtype=jnp.float32),
            "body_mass_scale": jnp.ones((nbody,), dtype=jnp.float32),
            "torso_mass_delta": jnp.array(0.0, dtype=jnp.float32),
            "qpos0_jitter": jnp.zeros((ndof,), dtype=jnp.float32),
        }

        if "friction" in modified_items.keys():
            single_env_neutral_params["pair_friction"] = modified_items["friction"]
        elif "weight" in modified_items.keys():
            single_env_neutral_params["body_mass_scale"] = modified_items["weight"]

        vmap_params = jax.tree_util.tree_map(
            lambda x: jnp.stack([x] * num_envs), single_env_neutral_params
        )

        return vmap_models, in_axes, vmap_params

    # --- Case 2: No external modifications (执行标准 DR) ---
    def single_env_randomize(model, rng):
        """Randomizes a single MuJoCo-on-JAX model and returns (model, params)."""

        params = {}

        # Floor / foot friction: =U(0.5, 1.5).
        rng, key = jax.random.split(rng)
        pair_friction = jax.random.uniform(key, minval=DR_RANGE["pair_friction"][0],
                                           maxval=DR_RANGE["pair_friction"][1])
        # keep as JAX scalar/array (do not convert to Python float here)
        params["pair_friction"] = pair_friction
        # This id is fit for scene_mjx_dance.xml
        model = model.tree_replace(
            {"pair_friction": model.pair_friction.at[[3, 4, 5, 8, 9, 10], 0:2].set(pair_friction)}
        )

        # Scale static friction: *U(0.75, 1.25).
        rng, key = jax.random.split(rng)
        frictionloss_scale = jax.random.uniform(key, shape=(29,), minval=DR_RANGE["dof_frictionloss_scale"][0],
                                                maxval=DR_RANGE["dof_frictionloss_scale"][1])
        frictionloss = model.dof_frictionloss[6:] * frictionloss_scale
        params["dof_frictionloss_scale"] = frictionloss_scale
        model = model.tree_replace(
            {"dof_frictionloss": model.dof_frictionloss.at[6:].set(frictionloss)}
        )

        # Scale armature: *U(1.0, 1.05).
        rng, key = jax.random.split(rng)
        armature_scale = jax.random.uniform(key, shape=(29,), minval=DR_RANGE["dof_armature_scale"][0],
                                            maxval=DR_RANGE["dof_armature_scale"][1])
        armature = model.dof_armature[6:] * armature_scale
        params["dof_armature_scale"] = armature_scale
        model = model.tree_replace(
            {"dof_armature": model.dof_armature.at[6:].set(armature)}
        )

        # Jitter center of mass position: +U(-0.15, 0.15).
        rng, key = jax.random.split(rng)
        torso_ipos_delta = jax.random.uniform(key, (3,), minval=DR_RANGE["torso_ipos_delta"][0],
                                              maxval=DR_RANGE["torso_ipos_delta"][1])
        params["torso_ipos_delta"] = torso_ipos_delta
        model = model.tree_replace(
            {"body_ipos": model.body_ipos.at[TORSO_BODY_ID].set(
                model.body_ipos[TORSO_BODY_ID] + torso_ipos_delta)}
        )

        # Scale all link masses: *U(0.75, 1.25).
        rng, key = jax.random.split(rng)
        mass_scale = jax.random.uniform(key, shape=(model.nbody,), minval=DR_RANGE["body_mass_scale"][0],
                                        maxval=DR_RANGE["body_mass_scale"][1])
        params["body_mass_scale"] = mass_scale
        model = model.tree_replace(
            {"body_mass": model.body_mass.at[:].set(model.body_mass * mass_scale)}
        )

        # Add mass to torso: +U(-1.0, 1.0).
        rng, key = jax.random.split(rng)
        torso_mass_delta = jax.random.uniform(key, minval=DR_RANGE["torso_mass_delta"][0],
                                              maxval=DR_RANGE["torso_mass_delta"][1])
        params["torso_mass_delta"] = torso_mass_delta
        model = model.tree_replace(
            {"body_mass": model.body_mass.at[TORSO_BODY_ID].set(model.body_mass[TORSO_BODY_ID] + torso_mass_delta)}
        )

        # Jitter qpos0: +U(-0.05, 0.05).
        rng, key = jax.random.split(rng)
        qpos0 = model.qpos0
        qpos_jitter = jax.random.uniform(key, shape=(29,), minval=DR_RANGE["qpos0_jitter"][0],
                                         maxval=DR_RANGE["qpos0_jitter"][1])
        params["qpos0_jitter"] = qpos_jitter
        qpos0 = qpos0.at[7:].set(qpos0[7:] + qpos_jitter)
        model = model.tree_replace({"qpos0": qpos0})

        return model, params

    # vmapping will return a tuple (model, params) per env; we need to stack models and collect params
    vmapped_randomize = jax.vmap(single_env_randomize, in_axes=(None, 0))
    vmap_models, vmap_params = vmapped_randomize(model, rngs)

    # in_axes for vmap over models is 0 for each field
    in_axes = jax.tree_util.tree_map(lambda x: 0, vmap_models)

    # vmap_params is a pytree of arrays (or arrays inside dicts). We want to bring params to host-friendly python objects.
    # For simplicity, keep them as a list of dicts on host by converting device arrays to numpy via jax.device_get later in sim.
    return vmap_models, in_axes, vmap_params


def normalize_dr_params(dr):
    # dr: dict of arrays, each key shape (num_envs, ...)
    keys = [
        "pair_friction",
        "dof_frictionloss_scale",
        "dof_armature_scale",
        "torso_ipos_delta",
        "body_mass_scale",
        "torso_mass_delta"
    ]
    arrs = []
    num_envs = None
    for k in keys:
        v = dr[k]
        v = np.asarray(v)
        if num_envs is None:
            num_envs = v.shape[0]

        low, high = DR_RANGE[k]
        v_norm = (v - low) / (high - low)
        if v_norm.ndim == 1:
            v_norm = v_norm.reshape(num_envs, 1)
        arrs.append(v_norm)

    dr_feat = np.concatenate(arrs, axis=1)
    return dr_feat
