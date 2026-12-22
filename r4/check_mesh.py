"""Test global order and cross-device gradient reduction on virtual CPU devices."""

import sys
import jax
import jax.numpy as jnp
import numpy as np
from openpi.training import sharding
from runtime import validate_devices, BATCH

n = int(sys.argv[1])
validate_devices(n, platform="cpu")
mesh = sharding.make_mesh(1)
data = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
x = jax.device_put(np.arange(BATCH, dtype=np.float32), data)
assert len(x.addressable_shards) == n
assert all(z.data.shape == (BATCH // n,) for z in x.addressable_shards)
f = jax.jit(
    jax.grad(lambda w, b: jnp.mean((w * b) ** 2)),
    in_shardings=(rep, data),
    out_shardings=rep,
)
with sharding.set_mesh(mesh):
    grad = f(jax.device_put(1.0, rep), x)
np.testing.assert_allclose(grad, 2 * np.mean(np.arange(BATCH) ** 2), rtol=1e-6)
print("PASS: virtual devices", n, "replicated gradient", grad)
