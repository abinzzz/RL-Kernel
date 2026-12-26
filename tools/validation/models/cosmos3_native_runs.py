# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Unmodified vLLM-Omni against Diffusers on ``edge-t2i``, RFC #1476 row 04 (a).

Run it on one free GPU: ``python -m tools.validation.models.cosmos3_native_runs ROOT FOLDER``.
"""

import argparse
import json
import platform
import subprocess
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import Any

import torch
from safetensors.torch import save_file
from verl_omni.pipelines.cosmos3_flow_grpo.vllm_omni_rollout_adapter import _select_sde_steps
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
from vllm_omni.lora.request import LoRARequest

from rl_engine.models.cosmos3.checkpoint_identity import EDGE_T2I, verify_snapshot
from rl_engine.models.cosmos3.native_limits import attention_kernels, check_kernels, tensor_errors
from tools.validation.models.cosmos3_layer_calibration import (
    LORA_TARGETS,
    TIMED_STEPS,
    WARMUP_STEPS,
    add_adapter,
    load_trainer,
    make_scheduler,
    step_log_prob,
    step_times,
    trainer_velocity,
)

PIPELINE = "verl_omni.pipelines.cosmos3_flow_grpo.vllm_omni_rollout_adapter.Cosmos3FlowGRPOPipeline"
KERNELS = {"rollout": "flash_attention", "trainer": "flash_attention"}
PACKAGES = ("torch", "vllm", "vllm-omni", "verl-omni", "diffusers", "transformers", "peft")
PROMPTS = range(len(EDGE_T2I["cases"]))
NO_CACHES = {"cond_cache": (None, None), "uncond_cache": (None, None)}


def load_engine(root: Path) -> tuple[DiffusionWorker, OmniDiffusionConfig]:
    config = OmniDiffusionConfig.from_kwargs(
        model=str(root),
        model_class_name="Cosmos3OmniDiffusersPipeline",
        dtype="bfloat16",
        enforce_eager=True,
        model_config={"guardrails": False},
        diffusion_attention_backend="TORCH_SDPA",
    )
    config.enrich_config()
    worker = DiffusionWorker(0, 0, config, skip_load_model=True, set_proc_title=False)
    worker.load_model(load_format="custom_pipeline", custom_pipeline_name=PIPELINE)
    worker.init_lora_manager()
    return worker, config


def rollout_inputs(prompt: int) -> dict[str, Any]:
    ids = [
        torch.tensor([tokens], device="cuda")
        for tokens in (EDGE_T2I["cases"][prompt]["token_ids"], EDGE_T2I["negative_token_ids"])
    ]
    return {
        "cond_ids": ids[0],
        "cond_mask": torch.ones_like(ids[0]),
        "uncond_ids": ids[1],
        "uncond_mask": torch.ones_like(ids[1]),
        "guidance_scale": EDGE_T2I["guidance_scale"],
        "guidance_interval": tuple(EDGE_T2I["guidance_interval"]),
        "shared_kwargs": {"video_shape": tuple(EDGE_T2I["latent_shape"][1:]), "fps": 24.0},
    }


def sample_rollout(pipe: Any, prompt: int) -> tuple[list, list, dict[str, Any]]:
    """The loop of VeRL-Omni: latents, velocities, and what it hands to the trainer."""
    generator = torch.Generator("cuda").manual_seed(EDGE_T2I["cases"][prompt]["seed"])
    latents, velocities = [], []
    predict = pipe._predict_guided_velocity

    def record(**kwargs: Any) -> tuple:
        output = predict(**kwargs)
        latents.append(kwargs["full_latents"])
        velocities.append(output[0])
        return output

    pipe._predict_guided_velocity = record
    scheduler, times = make_scheduler()
    window = ("sde_window_size", "sde_window_range", "sde_contiguous")
    # The recipe adds one to the seed after each optimizer step.
    seed = EDGE_T2I["sde_window_seed"] + prompt
    steps = _select_sde_steps(len(times), **{name: EDGE_T2I[name] for name in window}, seed=seed)
    pipe.diffuse(
        torch.randn(1, *EDGE_T2I["latent_shape"], generator=generator, device="cuda"),
        times,
        **rollout_inputs(prompt),
        scheduler=scheduler,
        generator=generator,
        noise_level=EDGE_T2I["noise_level"],
        sde_type=EDGE_T2I["sde_type"],
        selected_steps=set(steps),
        record_logprobs=True,
    )
    del pipe._predict_guided_velocity
    return latents, velocities, {"steps": steps, **pipe._flow_grpo_trajectory}


def compare_rollouts(pipe: Any, trainer: Any) -> tuple[list[dict], dict[str, torch.Tensor]]:
    """Every step of every prompt, with a second run of both sides."""
    times = make_scheduler()[1]
    rows, recorded = [], {}
    for prompt in PROMPTS:
        latents, velocities, trajectory = sample_rollout(pipe, prompt)
        repeated = sample_rollout(pipe, prompt)[1]
        for step, (latent, velocity) in enumerate(zip(latents, velocities)):
            replayed, again = (trainer_velocity(trainer, latent, times[step], prompt) for _ in "ab")
            row = {
                "prompt": prompt,
                "timestep": round(times[step].item(), 1),
                "relative_l2": tensor_errors(velocity, replayed)[0],
                "changed": (velocity != replayed).double().mean().item(),
                "repeat_equal": torch.equal(velocity, repeated[step])
                and torch.equal(replayed, again),
            }
            if step in trajectory["steps"]:
                index = trajectory["steps"].index(step)
                following = trajectory["all_next_latents"][:, index].cuda()
                log_prob = step_log_prob(replayed, latent, following, step).cpu()
                difference = trajectory["trajectory_log_probs"][:, index] - log_prob
                row["log_prob_difference"] = difference.abs().item()
                recorded[f"latent.{prompt}.{step}"] = latent.cpu()
                recorded[f"next.{prompt}.{step}"] = following.cpu()
            rows.append(row)
    return rows, recorded


def error_summary(errors: list[float]) -> dict[str, float]:
    return {"tensors": len(errors), "different": sum(map(bool, errors)), "relative_l2": max(errors)}


def repeated_gradients(trainer: Any, latent: torch.Tensor, following: torch.Tensor) -> dict:
    """The LoRA gradients of one trained step, computed twice."""
    factors = [value for name, value in trainer.named_parameters() if ".lora_" in name]
    timestep = make_scheduler()[1][3]

    def gradients() -> tuple[torch.Tensor, ...]:
        velocity = trainer_velocity(trainer, latent, timestep, 0)
        return torch.autograd.grad(step_log_prob(velocity, latent, following, 3).sum(), factors)

    return error_summary([tensor_errors(*pair)[0] for pair in zip(gradients(), gradients())])


def operator_modules(pipe: Any, trainer: Any) -> Iterator[tuple[str, Any, Any]]:
    """Modules with a weight on both sides. A module with LoRA counts as one operator."""
    for name, module in trainer.named_modules():
        engine_name = pipe._remap_ckpt_key(f"{name}.weight")
        inside = ".base_layer" in name or ".lora_" in name
        if hasattr(module, "weight") and engine_name and not inside:
            yield name, pipe.get_submodule(engine_name.removesuffix(".weight")), module


def compare_operators(pipe: Any, trainer: Any, latent: torch.Tensor) -> dict[str, dict]:
    """Each operator of the engine on the values of the trainer, over all layers."""
    timestep = make_scheduler()[1][3]
    values = defaultdict(list)
    hooks = []
    errors = defaultdict(list)

    def keep(name: str) -> Callable:
        def hook(module: torch.nn.Module, args: tuple, output: torch.Tensor) -> None:
            values[name].append((args[0], output))

        return hook

    def replace(name: str) -> Callable:
        operator = name.split(".", 2)[-1] if name.startswith("layers.") else name

        def hook(module: torch.nn.Module, args: tuple, output: torch.Tensor) -> torch.Tensor:
            reference = values[name].pop(0)
            for kind, ours, theirs in zip(("input", "output"), (args[0], output), reference):
                # The engine embeds the timestep once, the trainer once for each token.
                theirs = theirs.reshape(-1, *ours.shape[1:])[: len(ours)].reshape(ours.shape)
                if ours.is_floating_point():
                    errors[f"{operator}.{kind}"].append(tensor_errors(ours, theirs)[0])
            return theirs

        return hook

    for name, engine_module, module in operator_modules(pipe, trainer):
        hooks.append(module.register_forward_hook(keep(name)))
        hooks.append(engine_module.register_forward_hook(replace(name)))
    tables = []
    hooks.append(
        trainer.rotary_emb.register_forward_hook(lambda module, args, output: tables.append(output))
    )
    trainer_velocity(trainer, latent, timestep, 0)
    caches = pipe._predict_guided_velocity(
        full_latents=latent, timestep=timestep, **rollout_inputs(0), **NO_CACHES
    )[1:]
    for hook in hooks:
        hook.remove()
    for table, cache in zip(tables, caches):
        for kind, theirs, value in zip(("cos", "sin"), table, cache[1]):
            value = value.reshape(-1, value.shape[-1])
            theirs = theirs.reshape(-1, theirs.shape[-1])[-len(value) :]
            assert value.dtype == theirs.dtype == torch.bfloat16
            errors[f"rotary_table.{kind}"].append(tensor_errors(value, theirs)[0])
    return {name: error_summary(found) for name, found in errors.items()}


@contextmanager
def aligned_engine(pipe: Any, trainer: Any) -> Iterator[None]:
    """The rounding points of Diffusers on native kernels, as Miles #109 does for Cosmos3-Nano."""
    embedder = pipe.transformer.time_embedder
    embed = embedder.forward
    tokens = EDGE_T2I["latent_shape"][-1] * EDGE_T2I["latent_shape"][-2] // 4
    embedder.forward = lambda timestep: embed(timestep.expand(tokens))[:1]
    changed = [embedder]
    for _, engine_module, module in operator_modules(pipe, trainer):
        if hasattr(module, "lora_A"):
            # PEFT multiplies FP32 factors and rounds after the sum.
            engine_module.forward = module.forward
            changed.append(engine_module)
    try:
        yield
    finally:
        for module in changed:
            del module.forward


def time_steps(pipe: Any, trainer: Any, latent: torch.Tensor, following: torch.Tensor) -> dict:
    """Three alternating rounds with LoRA on. A step has both guidance branches."""
    step = 3
    timestep = make_scheduler()[1][step]
    inputs = rollout_inputs(0) | {"full_latents": latent, "timestep": timestep}
    factors = [value for name, value in trainer.named_parameters() if ".lora_" in name]
    optimizer = torch.optim.AdamW(factors, lr=0.0)

    def rollout_step(caches: dict) -> Any:
        with torch.no_grad():
            return pipe._predict_guided_velocity(**inputs, **caches)

    def train_step() -> None:
        velocity = trainer_velocity(trainer, latent, timestep, 0)
        step_log_prob(velocity, latent, following, step).sum().backward()

    trainer.enable_gradient_checkpointing()
    caches = dict(zip(NO_CACHES, rollout_step(NO_CACHES)[1:]))
    arms = {
        "rollout": lambda: rollout_step(caches),
        "rollout_cache_fill": lambda: rollout_step(NO_CACHES),
        "train": train_step,
        "optimizer": optimizer.step,
    }
    elapsed, memory = defaultdict(list), {}

    def measure(name: str, run: Callable[[], object]) -> None:
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        elapsed[name] += step_times(run)
        memory[name] = (torch.cuda.max_memory_allocated() - baseline) / 2**30

    for _ in range(3):
        measure("rollout", arms["rollout"])
        with aligned_engine(pipe, trainer):
            measure("rollout_aligned", arms["rollout"])
        for name in ("rollout_cache_fill", "train", "optimizer"):
            measure(name, arms[name])
    trainer.disable_gradient_checkpointing()
    return {
        name: {"median_ms": median(values), "peak_gib_above_start": memory[name]}
        for name, values in elapsed.items()
    }


def load_adapter(worker: DiffusionWorker, factors: dict[str, torch.Tensor]) -> None:
    """The way of a weight update in VeRL-Omni."""
    config = {"r": 64, "lora_alpha": 64, "target_modules": LORA_TARGETS, "peft_type": "LORA"}
    factors, config = worker.model_runner.pipeline.map_lora_update_to_engine(factors, config)
    with TemporaryDirectory() as folder:
        save_file(factors, Path(folder) / "adapter_model.safetensors")
        (Path(folder) / "adapter_config.json").write_text(json.dumps(config))
        worker.lora_manager.set_active_adapter(LoRARequest("fixed", 1, folder), 1.0)


def environment() -> dict[str, str]:
    query = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"]
    return {
        "gpu": f"1 x {torch.cuda.get_device_name()}",
        "driver": subprocess.check_output(query, text=True).strip(),
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        **{name: version(name) for name in PACKAGES},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="snapshot of the pinned Edge release")
    parser.add_argument("folder", type=Path, help="new directory for the results")
    args = parser.parse_args()
    verify_snapshot(args.root)
    args.folder.mkdir(parents=True)
    worker, config = load_engine(args.root)
    pipe, trainer = worker.model_runner.pipeline, load_trainer(args.root)
    report: dict[str, Any] = {"environment": environment(), "attention": KERNELS}
    protocol = {"warmup": WARMUP_STEPS, "timed": TIMED_STEPS, "rounds": 3, "compile": "eager"}
    with set_forward_context(vllm_config=worker.vllm_config, omni_diffusion_config=config):
        with torch.no_grad():
            report["base"], recorded = compare_rollouts(pipe, trainer)
            save_file(recorded, args.folder / "rollouts.safetensors")
            latent, following = (recorded[f"{name}.0.3"].cuda() for name in ("latent", "next"))
            observed = {
                "rollout": attention_kernels(lambda: sample_rollout(pipe, 0)),
                "trainer": attention_kernels(
                    lambda: trainer_velocity(trainer, latent, make_scheduler()[1][3], 0)
                ),
            }
            check_kernels(KERNELS, observed)
            report["operators_base"] = compare_operators(pipe, trainer, latent)
            load_adapter(worker, add_adapter(trainer))
            report["lora"] = compare_rollouts(pipe, trainer)[0]
            report["operators_lora"] = compare_operators(pipe, trainer, latent)
            with aligned_engine(pipe, trainer):
                report["lora_aligned"] = compare_rollouts(pipe, trainer)[0]
        report["lora_gradient_repeat"] = repeated_gradients(trainer, latent, following)
        report["timing"] = protocol | {"steps": time_steps(pipe, trainer, latent, following)}
    (args.folder / "native_runs.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
