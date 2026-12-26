# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Limits against native Diffusers, and the attention kernels of a comparison, RFC #1476 row 04."""

from collections.abc import Callable, Collection, Iterable, Mapping

import torch
from torch.profiler import ProfilerActivity, profile

Tensors = Mapping[str, torch.Tensor]


def tensor_errors(actual: torch.Tensor, reference: torch.Tensor) -> tuple[float, float]:
    """Relative L2 error, and largest error divided by the RMS of the reference."""
    if actual.shape != reference.shape:
        raise ValueError(f"shape {tuple(actual.shape)}, reference {tuple(reference.shape)}")
    reference = reference.double()
    difference = actual.double() - reference
    if not reference.any():
        # Only another zero tensor matches.
        error = float("inf") if difference.any() else 0.0
        return error, error
    norm = reference.norm()
    rms = norm / reference.numel() ** 0.5
    return (difference.norm() / norm).item(), (difference.abs().max() / rms).item()


def native_limits(runs: Iterable[tuple[Tensors, Tensors]]) -> dict[str, tuple[float, float]]:
    """Twice the largest errors between BF16 and FP32 over the recorded inputs, for each tensor."""
    limits: dict[str, tuple[float, float]] = {}
    for bf16, fp32 in runs:
        if bf16.keys() != fp32.keys() or limits and limits.keys() != bf16.keys():
            raise ValueError("the recorded runs have different tensors")
        for name, reference in fp32.items():
            errors = tensor_errors(bf16[name], reference)
            largest = limits.get(name, (0.0, 0.0))
            limits[name] = max(largest[0], 2 * errors[0]), max(largest[1], 2 * errors[1])
    return limits


def attention_kernels(run: Callable[[], object]) -> set[str]:
    """The kernels that PyTorch SDPA starts during a run."""
    with profile(activities=[ProfilerActivity.CPU]) as events:
        run()
    prefix = "aten::_scaled_dot_product_"
    return {
        event.key.removeprefix(prefix)
        for event in events.key_averages()
        if event.key.startswith(prefix)
    }


def check_kernels(recorded: Mapping[str, str], observed: Mapping[str, Collection[str]]) -> None:
    """A comparison records the attention kernel of each side."""
    for side, kernels in observed.items():
        if set(kernels) != {recorded.get(side)}:
            raise ValueError(f"{side}: {sorted(kernels)} ran, recorded {recorded.get(side)}")
