# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Error measures, limits and recorded attention kernels of the native Cosmos3 runs."""

from math import inf

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

from rl_engine.models.cosmos3.native_limits import (
    attention_kernels,
    check_kernels,
    native_limits,
    tensor_errors,
)

ZEROS, REFERENCE = torch.zeros(4), torch.tensor([1.0, -1, 1, -1])


def test_errors():
    """The last value is off by 1, and the reference has a norm of 2 and an RMS of 1."""
    actual = torch.tensor([1.0, -1, 1, 0]).bfloat16()
    assert tensor_errors(actual, REFERENCE) == (0.5, 1)
    assert tensor_errors(4 * actual, 4 * REFERENCE) == (0.5, 1)
    assert tensor_errors(ZEROS, ZEROS) == (0, 0)
    assert tensor_errors(actual, ZEROS) == (inf, inf)
    with pytest.raises(ValueError, match=r"^shape \(1,\), reference \(4,\)\Z"):
        tensor_errors(actual[:1], REFERENCE)


def test_limits():
    """Each measure has its largest value in another run."""
    spread = REFERENCE + 0.5
    single = REFERENCE + torch.tensor([0, 0, 0, 0.75])
    runs = [({"x": value}, {"x": REFERENCE}) for value in (REFERENCE, spread, single)]
    for ordered in (runs, runs[::-1]):
        assert native_limits(ordered) == {"x": (1, 1.5)}
    assert native_limits(runs[2:]) == {"x": (0.75, 1.5)}


@pytest.mark.parametrize("names", [("x", "y", "x", "x"), ("x", "x", "y", "y")])
def test_other_tensors(names):
    """In BF16 and FP32 of one input, and between two inputs."""
    first, second, third, fourth = ({name: REFERENCE} for name in names)
    with pytest.raises(ValueError, match="^the recorded runs have different tensors\\Z"):
        native_limits([(first, second), (third, fourth)])


def test_attention_kernels():
    """The kernel that ran counts. A comparison that records another one is rejected."""
    query = torch.ones(1, 2, 3, 8)
    observed = {}
    for side, backend in (("rollout", SDPBackend.MATH), ("trainer", SDPBackend.FLASH_ATTENTION)):
        with sdpa_kernel(backend):
            observed[side] = attention_kernels(
                lambda: scaled_dot_product_attention(query, query, query)
            )
    recorded = {"rollout": "attention_math", "trainer": "flash_attention_for_cpu"}
    check_kernels(recorded, observed)
    message = r"^trainer: \['flash_attention_for_cpu'\] ran, recorded "
    with pytest.raises(ValueError, match=message + r"attention_math\Z"):
        check_kernels(recorded | {"trainer": "attention_math"}, observed)
    with pytest.raises(ValueError, match=message + r"None\Z"):
        check_kernels({"rollout": "attention_math"}, observed)
    with pytest.raises(ValueError, match=r"^rollout: \[\] ran"):
        check_kernels(recorded, {"rollout": attention_kernels(lambda: None)})
