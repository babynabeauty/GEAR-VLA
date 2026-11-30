"""Unified local, DDP, and DeepSpeed training runtime."""

from __future__ import annotations

import os
import random
from collections.abc import Iterable, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Protocol

import numpy as np
import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from .config import TrainConfig

DISTRIBUTED_TIMEOUT = timedelta(minutes=30)
STAGE3_PARAM_PERSISTENCE_THRESHOLD = 100_000
STAGE3_MAX_LIVE_PARAMETERS = 1_000_000_000
STAGE3_MAX_REUSE_DISTANCE = 1_000_000_000


@dataclass(frozen=True)
class DistributedContext:
    rank: int
    world_size: int
    local_rank: int

    @property
    def is_primary(self) -> bool:
        return self.rank == 0

    @property
    def enabled(self) -> bool:
        return self.world_size > 1


def get_distributed_context() -> DistributedContext:
    return DistributedContext(
        rank=int(os.environ.get("RANK", "0")),
        world_size=int(os.environ.get("WORLD_SIZE", "1")),
        local_rank=int(os.environ.get("LOCAL_RANK", "0")),
    )


def initialize_distributed() -> DistributedContext:
    context = get_distributed_context()
    if not context.enabled:
        return context
    if torch.cuda.is_available():
        torch.cuda.set_device(context.local_rank)
        backend = "nccl"
    else:
        backend = "gloo"
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(
            backend=backend,
            init_method="env://",
            rank=context.rank,
            world_size=context.world_size,
            timeout=DISTRIBUTED_TIMEOUT,
        )
    return context


def barrier() -> None:
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return
    if torch.distributed.get_backend() == "nccl":
        torch.distributed.barrier(device_ids=[torch.cuda.current_device()])
    else:
        torch.distributed.barrier()


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def all_gather_object(value: Any) -> list[Any]:
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return [value]
    values = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(values, value)
    return values


def synchronize_failure(message: str | None, *, device: torch.device) -> str | None:
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return message
    failed = torch.tensor(int(message is not None), dtype=torch.int32, device=device)
    torch.distributed.all_reduce(failed, op=torch.distributed.ReduceOp.MAX)
    if not bool(failed.item()):
        return None
    messages: list[str | None] = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(messages, message)
    return next((item for item in messages if item), "A distributed worker failed.")


def resolve_device(
    requested: str = "auto",
    *,
    local_rank: int | None = None,
) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda", 0 if local_rank is None else local_rank)
        return torch.device("cpu")
    return torch.device(requested)


def precision_dtype(name: str) -> torch.dtype:
    try:
        return {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[name]
    except KeyError as error:
        raise ValueError(f"Unsupported precision: {name!r}.") from error


def autocast_context(
    device: torch.device,
    precision: str,
) -> AbstractContextManager:
    if precision == "float32":
        return nullcontext()
    return torch.autocast(
        device_type=device.type,
        dtype=precision_dtype(precision),
    )


@dataclass(frozen=True)
class BackwardTimings:
    backward_time_ms: float
    optimizer_time_ms: float


@dataclass(frozen=True)
class OptimizerStepStatus:
    skipped: bool = False
    nonfinite_gradient_groups: tuple[str, ...] = ()


class ParallelRuntime(Protocol):
    device: torch.device
    distributed: DistributedContext
    uses_sharded_optimizer: bool
    steps_during_backward: bool

    @property
    def optimizer_step_status(self) -> OptimizerStepStatus: ...

    @property
    def gradients_synchronized(self) -> bool: ...

    @property
    def resume_contract(self) -> Mapping[str, Any]: ...

    def prepare_model(self, model: nn.Module) -> nn.Module: ...

    def prepare_training(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
    ) -> tuple[
        nn.Module,
        torch.optim.Optimizer,
        torch.optim.lr_scheduler.LRScheduler,
    ]: ...

    def accumulate(
        self,
        model: nn.Module,
        *,
        synchronize: bool,
    ) -> AbstractContextManager: ...

    def backward(
        self,
        loss: torch.Tensor,
        *,
        collect_timings: bool,
    ) -> BackwardTimings | None: ...

    def autocast(self) -> AbstractContextManager: ...

    def clip_grad_norm(
        self,
        parameters: Iterable[nn.Parameter],
        max_norm: float | None,
    ) -> torch.Tensor | None: ...

    def parameter_norm(self, parameters: Iterable[nn.Parameter]) -> torch.Tensor: ...

    def unwrap_model(self, model: nn.Module) -> nn.Module: ...

    def wait_for_everyone(self) -> None: ...

    def get_model_state_dict(self, model: nn.Module) -> dict[str, torch.Tensor]: ...

    def save_sharded_state(self, path: str) -> None: ...

    def load_sharded_state(self, path: str) -> None: ...


class TorchParallelRuntime:
    uses_sharded_optimizer = False
    steps_during_backward = False

    def __init__(self, config: TrainConfig) -> None:
        self.config = config
        self.distributed = initialize_distributed()
        self.device = resolve_device(
            "auto",
            local_rank=(self.distributed.local_rank if self.distributed.enabled else None),
        )

    @property
    def optimizer_step_status(self) -> OptimizerStepStatus:
        return OptimizerStepStatus()

    @property
    def resume_contract(self) -> Mapping[str, Any]:
        return {
            "strategy": "ddp",
            "world_size": self.distributed.world_size,
        }

    def prepare_model(self, model: nn.Module) -> nn.Module:
        model = model.to(self.device)
        if not self.distributed.enabled:
            return model
        return DistributedDataParallel(
            model,
            device_ids=(self.distributed.local_rank,) if self.device.type == "cuda" else None,
            output_device=(self.distributed.local_rank if self.device.type == "cuda" else None),
            find_unused_parameters=True,
            gradient_as_bucket_view=True,
        )

    def prepare_training(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
    ) -> tuple[
        nn.Module,
        torch.optim.Optimizer,
        torch.optim.lr_scheduler.LRScheduler,
    ]:
        return model, optimizer, scheduler

    def accumulate(
        self,
        model: nn.Module,
        *,
        synchronize: bool,
    ) -> AbstractContextManager:
        if synchronize or not self.distributed.enabled:
            return nullcontext()
        return model.no_sync()

    def backward(
        self,
        loss: torch.Tensor,
        *,
        collect_timings: bool,
    ) -> BackwardTimings | None:
        del collect_timings
        (loss / self.config.gradient_accumulation_steps).backward()
        return None

    def autocast(self) -> AbstractContextManager:
        return autocast_context(self.device, self.config.precision)

    @property
    def gradients_synchronized(self) -> bool:
        return True

    def clip_grad_norm(
        self,
        parameters: Iterable[nn.Parameter],
        max_norm: float | None,
    ) -> torch.Tensor | None:
        values = list(parameters)
        if max_norm is not None:
            return torch.nn.utils.clip_grad_norm_(values, max_norm)
        return None

    def parameter_norm(self, parameters: Iterable[nn.Parameter]) -> torch.Tensor:
        values = list(parameters)
        if not values:
            return torch.zeros((), device=self.device)
        total = torch.zeros((), dtype=torch.float32, device=self.device)
        for parameter in values:
            total += parameter.detach().float().square().sum()
        return total.sqrt()

    @staticmethod
    def unwrap_model(model: nn.Module) -> nn.Module:
        return model.module if isinstance(model, DistributedDataParallel) else model

    @staticmethod
    def wait_for_everyone() -> None:
        barrier()

    def get_model_state_dict(self, model: nn.Module) -> dict[str, torch.Tensor]:
        return self.unwrap_model(model).state_dict()

    @staticmethod
    def save_sharded_state(path: str) -> None:
        del path
        raise RuntimeError("The PyTorch DDP runtime has no sharded optimizer state.")

    @staticmethod
    def load_sharded_state(path: str) -> None:
        del path
        raise RuntimeError("The PyTorch DDP runtime has no sharded optimizer state.")


class DeepSpeedParallelRuntime:
    uses_sharded_optimizer = True
    steps_during_backward = True

    def __init__(self, config: TrainConfig) -> None:
        self.config = config
        try:
            from accelerate import (
                Accelerator,
                DataLoaderConfiguration,
                DeepSpeedPlugin,
            )
            from accelerate.utils import (
                GradientAccumulationPlugin,
                InitProcessGroupKwargs,
            )
        except ImportError as error:
            raise ImportError("DeepSpeed training requires `pip install -e '.[distributed]'`.") from error
        if not torch.cuda.is_available():
            raise RuntimeError("DeepSpeed training requires CUDA.")
        accumulation = GradientAccumulationPlugin(
            num_steps=config.gradient_accumulation_steps,
            sync_each_batch=True,
        )
        plugin = DeepSpeedPlugin(
            hf_ds_config=build_deepspeed_config(config),
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            zero3_init_flag=False,
            zero3_save_16bit_model=config.parallelism.zero_stage == 3,
        )
        self.accelerator = Accelerator(
            gradient_accumulation_plugin=accumulation,
            mixed_precision={
                "float32": "no",
                "float16": "fp16",
                "bfloat16": "bf16",
            }[config.precision],
            step_scheduler_with_optimizer=False,
            dataloader_config=DataLoaderConfiguration(
                split_batches=False,
                dispatch_batches=False,
            ),
            kwargs_handlers=[
                InitProcessGroupKwargs(timeout=DISTRIBUTED_TIMEOUT),
            ],
            deepspeed_plugin=plugin,
        )
        self.device = self.accelerator.device
        self.distributed = DistributedContext(
            rank=int(self.accelerator.process_index),
            world_size=int(self.accelerator.num_processes),
            local_rank=int(self.accelerator.local_process_index),
        )
        if not self.distributed.enabled:
            raise RuntimeError("DeepSpeed training requires more than one process.")
        self._optimizer_step_status = OptimizerStepStatus()

    @property
    def optimizer_step_status(self) -> OptimizerStepStatus:
        return self._optimizer_step_status

    @property
    def resume_contract(self) -> Mapping[str, Any]:
        return {
            "strategy": "deepspeed",
            "zero_stage": self.config.parallelism.zero_stage,
            "world_size": self.distributed.world_size,
        }

    @staticmethod
    def prepare_model(model: nn.Module) -> nn.Module:
        return model

    def prepare_training(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
    ) -> tuple[
        nn.Module,
        torch.optim.Optimizer,
        torch.optim.lr_scheduler.LRScheduler,
    ]:
        prepared = self.accelerator.prepare(model, optimizer, scheduler)
        self._prepared_model = prepared[0]
        return prepared

    def accumulate(
        self,
        model: nn.Module,
        *,
        synchronize: bool,
    ) -> AbstractContextManager:
        del synchronize
        return self.accelerator.accumulate(model)

    def backward(
        self,
        loss: torch.Tensor,
        *,
        collect_timings: bool,
    ) -> BackwardTimings | None:
        engine = getattr(self, "_prepared_model", None)
        if engine is None:
            raise RuntimeError("DeepSpeed model is not prepared.")
        self._optimizer_step_status = OptimizerStepStatus()
        if not collect_timings:
            self._backward_and_step(engine, loss)
            return None
        backward_start = torch.cuda.Event(enable_timing=True)
        backward_end = torch.cuda.Event(enable_timing=True)
        optimizer_end = torch.cuda.Event(enable_timing=True)
        backward_start.record()
        engine.backward(loss)
        backward_end.record()
        self._guarded_engine_step(engine)
        optimizer_end.record()
        torch.cuda.synchronize(self.device)
        return BackwardTimings(
            backward_time_ms=backward_start.elapsed_time(backward_end),
            optimizer_time_ms=backward_end.elapsed_time(optimizer_end),
        )

    def _backward_and_step(self, engine: Any, loss: torch.Tensor) -> None:
        engine.backward(loss)
        self._guarded_engine_step(engine)

    def _guarded_engine_step(self, engine: Any) -> None:
        zero_optimizer = getattr(engine, "optimizer", None)
        skipped = False
        if self.config.precision == "bfloat16" and engine.is_gradient_accumulation_boundary():
            detector = getattr(zero_optimizer, "has_overflow", None)
            if not callable(detector) or not hasattr(zero_optimizer, "overflow"):
                raise RuntimeError("The prepared DeepSpeed optimizer cannot audit BF16 gradients.")
            skipped = bool(detector(partition_gradients=True))
            if skipped:
                self._optimizer_step_status = OptimizerStepStatus(
                    skipped=True,
                    nonfinite_gradient_groups=(_deepspeed_nonfinite_gradient_groups(zero_optimizer)),
                )
                zero_optimizer.overflow = True
        try:
            engine.step()
        finally:
            if skipped:
                zero_optimizer.overflow = False
        if not skipped:
            self._optimizer_step_status = OptimizerStepStatus()

    def autocast(self) -> AbstractContextManager:
        return self.accelerator.autocast()

    @property
    def gradients_synchronized(self) -> bool:
        return bool(self.accelerator.sync_gradients)

    def clip_grad_norm(
        self,
        parameters: Iterable[nn.Parameter],
        max_norm: float | None,
    ) -> torch.Tensor | None:
        del parameters, max_norm
        wrapped = getattr(self.accelerator, "deepspeed_engine_wrapped", None)
        candidates = (
            getattr(self, "_prepared_model", None),
            getattr(wrapped, "engine", None),
        )
        seen: set[int] = set()
        for candidate in candidates:
            if candidate is None or id(candidate) in seen:
                continue
            seen.add(id(candidate))
            getter = getattr(candidate, "get_global_grad_norm", None)
            if callable(getter):
                value = getter()
                if value is not None:
                    return torch.as_tensor(value, device=self.device)
        return None

    def parameter_norm(self, parameters: Iterable[nn.Parameter]) -> torch.Tensor:
        values = list(parameters)
        if not values:
            return torch.zeros((), device=self.device)
        if self.config.parallelism.zero_stage != 3:
            total = torch.zeros((), dtype=torch.float32, device=self.device)
            for parameter in values:
                total += parameter.detach().float().square().sum()
            return total.sqrt()

        total = torch.zeros((), dtype=torch.float32, device=self.device)
        for parameter in values:
            shard = getattr(parameter, "ds_tensor", None)
            if torch.is_tensor(shard):
                total += shard.detach().float().square().sum()
            elif self.distributed.is_primary:
                total += parameter.detach().float().square().sum()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            engine = getattr(self, "_prepared_model", None)
            optimizer = getattr(engine, "optimizer", None)
            torch.distributed.all_reduce(
                total,
                op=torch.distributed.ReduceOp.SUM,
                group=getattr(optimizer, "dp_process_group", None),
            )
        return total.sqrt()

    def unwrap_model(self, model: nn.Module) -> nn.Module:
        return self.accelerator.unwrap_model(model)

    def wait_for_everyone(self) -> None:
        self.accelerator.wait_for_everyone()

    def get_model_state_dict(self, model: nn.Module) -> dict[str, torch.Tensor]:
        return self.accelerator.get_state_dict(model)

    def save_sharded_state(self, path: str) -> None:
        self.accelerator.save_state(path)

    def load_sharded_state(self, path: str) -> None:
        self.accelerator.load_state(path)


def create_parallel_runtime(config: TrainConfig) -> ParallelRuntime:
    if config.parallelism.strategy == "deepspeed":
        return DeepSpeedParallelRuntime(config)
    return TorchParallelRuntime(config)


def _deepspeed_nonfinite_gradient_groups(zero_optimizer: Any) -> tuple[str, ...]:
    gradients_by_group = getattr(zero_optimizer, "averaged_gradients", None)
    optimizer = getattr(zero_optimizer, "optimizer", None)
    parameter_groups = getattr(optimizer, "param_groups", ())
    if isinstance(gradients_by_group, Mapping):
        grouped_gradients = tuple(gradients_by_group.get(index) for index in range(len(parameter_groups)))
    elif isinstance(gradients_by_group, (list, tuple)):
        grouped_gradients = tuple(gradients_by_group)
    else:
        return ("unknown",)

    device = torch.device(getattr(zero_optimizer, "device", "cuda"))
    flags = torch.zeros(
        len(grouped_gradients),
        dtype=torch.uint8,
        device=device,
    )
    for index, gradients in enumerate(grouped_gradients):
        for gradient in gradients or ():
            if gradient is not None:
                flags[index] = torch.maximum(
                    flags[index],
                    (~torch.isfinite(gradient).all()).to(dtype=flags.dtype),
                )
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(
            flags,
            op=torch.distributed.ReduceOp.MAX,
            group=getattr(zero_optimizer, "dp_process_group", None),
        )

    names = set()
    for index, nonfinite in enumerate(flags.cpu().tolist()):
        if not nonfinite:
            continue
        group = parameter_groups[index] if index < len(parameter_groups) else {}
        names.add(str(group.get("module") or group.get("name") or f"group_{index}"))
    return tuple(sorted(names)) or ("unknown",)


def build_deepspeed_config(config: TrainConfig) -> dict[str, Any]:
    """Build the DeepSpeed contract for the configured ZeRO stage."""

    parallelism = config.parallelism
    zero_config: dict[str, Any] = {
        "stage": parallelism.zero_stage,
        "contiguous_gradients": True,
        "reduce_bucket_size": parallelism.reduce_bucket_size,
        "overlap_comm": parallelism.overlap_communication,
    }
    if parallelism.zero_stage in {1, 2}:
        zero_config.update(
            {
                "allgather_partitions": True,
                "allgather_bucket_size": parallelism.allgather_bucket_size,
                "reduce_scatter": parallelism.zero_stage == 2,
            }
        )
    else:
        zero_config.update(
            {
                "reduce_scatter": True,
                "stage3_prefetch_bucket_size": (parallelism.stage3_prefetch_bucket_size),
                "stage3_param_persistence_threshold": (STAGE3_PARAM_PERSISTENCE_THRESHOLD),
                "stage3_max_live_parameters": STAGE3_MAX_LIVE_PARAMETERS,
                "stage3_max_reuse_distance": STAGE3_MAX_REUSE_DISTANCE,
                "stage3_gather_16bit_weights_on_model_save": True,
            }
        )
    return {
        "train_micro_batch_size_per_gpu": config.batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "gradient_clipping": float(config.optimizer.max_grad_norm or 0.0),
        "zero_optimization": zero_config,
    }


__all__ = [
    "BackwardTimings",
    "DeepSpeedParallelRuntime",
    "DistributedContext",
    "OptimizerStepStatus",
    "ParallelRuntime",
    "TorchParallelRuntime",
    "all_gather_object",
    "barrier",
    "build_deepspeed_config",
    "create_parallel_runtime",
    "get_distributed_context",
    "initialize_distributed",
    "precision_dtype",
    "set_random_seed",
    "synchronize_failure",
]
