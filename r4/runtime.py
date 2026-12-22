"""Single-process data parallel training. Physical state and action width is 16."""

import os
import jax
from samples import check

BATCH = 24
STEPS = 20000
SAVES = sorted({100, 500, 1200, 1500, *range(1000, STEPS + 1, 1000)})


def validate_devices(expected, *, platform="gpu"):
    devices = jax.devices()
    print("JAX devices", devices)
    check(
        jax.process_count() == 1
        and jax.default_backend() == platform
        and len(devices) == expected
        and expected in (2, 4, 8)
        and BATCH % expected == 0,
        "check assigned devices and JAX backend",
    )
    print(f"global batch {BATCH}, local batch {BATCH // expected} per device")


def check_gpu():
    validate_devices(int(os.environ["R4_DEVICE_COUNT"]))
