import casadi as ca
import numpy as np
import jax
import jax.numpy as jnp
from jaxadi import convert

from functools import partial
import time

from fabrics.planner.parameterized_planner import ParameterizedFabricPlanner


class ParallelParameterizedFabricPlanner(ParameterizedFabricPlanner):
    def __init__(self, dof, forward_kinematics, **kwargs):
        super().__init__(dof, forward_kinematics, **kwargs)
    
    def make_batch_rollout(self, N, T):
        h_fun_jax = convert(self.h_fun, compile=True)

        n = np.sum([var.numel() for var in self.vars])  # number of states
        def rollout(x0: jnp.ndarray, obstacles: jnp.array, T: int) -> jnp.ndarray:
            def step(xk, _):
                (qddot,) = h_fun_jax(xk[:int(n/2)], xk[int(n/2):], obstacles)
                qddot = qddot.flatten()
                x_next = jnp.array([xk[:int(n/2)] + xk[int(n/2):]*0.01, xk[int(n/2):] + qddot*0.01])  # TODO: replace this with options for different integration schemes
                return x_next.flatten(), x_next.flatten() # TODO: could be more efficient by only keeping the carry, ie the previous state. But then we don't have the entire trajectory for plotting ;D

            _, X = jax.lax.scan(step, x0, None, length=T)
            return jnp.vstack([x0[None, :], X])

        rollout_T = partial(rollout, T=T)  # fix the rollout length

        @jax.jit
        def batched_rollout(x0s, obstacles):
            return jax.vmap(rollout_T, in_axes=(0, None))(x0s, obstacles)

        # warmup the batched_rollout_fn
        x0s = jnp.array(np.random.uniform(size=(N, n)))
        obstacles = jnp.array(np.random.uniform(size=self.obstacles.shape))
        time_1 = time.perf_counter()
        _ = batched_rollout(x0s, obstacles).block_until_ready()
        time_2 = time.perf_counter()
        # logger.info(
        #     "Warmstarting the batch rollout took %.3fs.",
        #     time_2 - time_1
        # )
        self.batch_rollout_fn = batched_rollout

    def compute_batch_rollouts(self):
        raise NotImplementedError