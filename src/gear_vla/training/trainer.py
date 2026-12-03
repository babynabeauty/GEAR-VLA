from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import FrameType, TracebackType

import torch
from torch import nn

from gear_vla.models.gear_vla_config import GearVLAConfig
from gear_vla.policies.robot_adapters import get_robot_adapter
from gear_vla.shared.logging import configure_training_logging, log_training_progress
from gear_vla.shared.types import Observation, TrainingBatch, TrainingTargets
from gear_vla.transforms import move_to_device

from .checkpoints import (
    CheckpointManager,
    TrackerCheckpointState,
    capture_rng_state,
    load_initial_weights,
    restore_rng_state,
)
from .config import TrainConfig, validate_config
from .data_loader import TrainingDataLoader
from .metrics import (
    MetricAccumulator,
    collect_system_metrics,
    parameter_norm,
    reduce_interval_totals,
    reduce_weighted_metrics,
    sanitize_metrics,
)
from .online_latent_targets import create_online_latent_target_encoder
from .optimizer import create_optimizer, create_scheduler
from .parallel import (
    BackwardTimings,
    all_gather_object,
    barrier,
    create_parallel_runtime,
    get_distributed_context,
    precision_dtype,
    set_random_seed,
    synchronize_failure,
)
from .tracking import ExperimentTracker, create_experiment_tracker

_MAX_CONSECUTIVE_NONFINITE_UPDATES = 3
_GRACEFUL_STOP_FILE_ENV = "GEAR_VLA_GRACEFUL_STOP_FILE"


@dataclass(frozen=True)
class _ParameterSelection:
    trainable_parameters: int
    modules: dict[str, int]


def _select_parameters(
    model: nn.Module,
    model_config: GearVLAConfig,
    module_names: tuple[str, ...],
    *,
    state_projector_names: tuple[str, ...] = (),
) -> _ParameterSelection:
    """Apply the configured model parameter filter and derive optimizer masks."""

    matched = {name: 0 for name in module_names}
    for parameter_name, parameter in model.named_parameters():
        module_name = model_config.get_trainable_module(
            parameter_name,
            module_names,
            state_projector_names=state_projector_names,
        )
        parameter.requires_grad_(module_name is not None)
        if module_name is None:
            continue
        matched[module_name] += parameter.numel()

    missing = [name for name, count in matched.items() if count == 0]
    if missing:
        raise ValueError(f"Trainable module names matched no parameters: {missing}")
    return _ParameterSelection(
        trainable_parameters=sum(matched.values()),
        modules=matched,
    )


class _StopController:
    """Synchronize signals or a marker file at optimizer-step boundaries."""

    def __init__(self, request_file: str | Path | None = None) -> None:
        self.request_file = Path(request_file) if request_file else None
        self._reason: str | None = None
        self._previous_handlers: dict[signal.Signals, object] = {}
        self._signal_handler: object | None = None

    @classmethod
    def from_environment(cls) -> _StopController:
        return cls(os.environ.get(_GRACEFUL_STOP_FILE_ENV))

    @property
    def reason(self) -> str | None:
        return self._reason

    def request(self, reason: str) -> None:
        if self._reason is None:
            self._reason = str(reason)

    def _poll_local(self) -> bool:
        if self._reason is None and self.request_file is not None and self.request_file.is_file():
            self.request("request_file")
        return self._reason is not None

    def synchronize(self, *, device: torch.device) -> bool:
        local_request = self._poll_local()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            requested = torch.tensor(int(local_request), dtype=torch.int32, device=device)
            torch.distributed.all_reduce(
                requested,
                op=torch.distributed.ReduceOp.MAX,
            )
            if bool(requested.item()) and not local_request:
                self.request("peer_rank")
        return self._reason is not None

    def __enter__(self) -> _StopController:  # noqa: PYI034
        if threading.current_thread() is not threading.main_thread():
            return self

        def handle_signal(signum: int, _frame: FrameType | None) -> None:
            try:
                signal_name = signal.Signals(signum).name
            except ValueError:
                signal_name = str(signum)
            self.request(f"signal:{signal_name}")

        self._signal_handler = handle_signal
        for candidate in (signal.SIGTERM, signal.SIGINT):
            self._previous_handlers[candidate] = signal.getsignal(candidate)
            signal.signal(candidate, handle_signal)
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        for candidate, previous in self._previous_handlers.items():
            if signal.getsignal(candidate) is self._signal_handler:
                signal.signal(candidate, previous)
        self._previous_handlers.clear()
        self._signal_handler = None


@dataclass(frozen=True)
class TrainStepOutput:
    loss: torch.Tensor
    metrics: dict[str, torch.Tensor]
    num_samples: int
    num_action_tokens: int
    optimizer_step_performed: bool


@dataclass(frozen=True)
class TrainResult:
    global_step: int
    checkpoint_path: Path
    metrics: dict[str, float]
    termination_reason: str | None = None


@dataclass
class _StepTimer:
    enabled: bool
    device: torch.device
    use_cuda: bool
    forward_started_at: float | None = None
    backward_started_at: float | None = None
    forward_start_event: torch.cuda.Event | None = None
    forward_end_event: torch.cuda.Event | None = None
    backward_end_event: torch.cuda.Event | None = None

    @classmethod
    def start(cls, *, enabled: bool, device: torch.device) -> _StepTimer:
        timer = cls(
            enabled=enabled,
            device=device,
            use_cuda=enabled and device.type == "cuda",
            forward_started_at=time.perf_counter() if enabled else None,
        )
        if timer.use_cuda:
            timer.forward_start_event = torch.cuda.Event(enable_timing=True)
            timer.forward_end_event = torch.cuda.Event(enable_timing=True)
            timer.backward_end_event = torch.cuda.Event(enable_timing=True)
            timer.forward_start_event.record()
        return timer

    def finish_forward(self) -> None:
        if self.forward_end_event is not None:
            self.forward_end_event.record()

    def start_backward(self) -> None:
        if self.enabled:
            self.backward_started_at = time.perf_counter()

    def finish_backward(
        self,
        *,
        runtime: BackwardTimings | None,
        reference: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if not self.enabled:
            return {}
        if self.backward_end_event is not None:
            self.backward_end_event.record()
        if self.use_cuda:
            torch.cuda.synchronize(self.device)
            assert self.forward_start_event is not None
            assert self.forward_end_event is not None
            assert self.backward_end_event is not None
            forward_ms = self.forward_start_event.elapsed_time(self.forward_end_event)
            backward_ms = self.forward_end_event.elapsed_time(self.backward_end_event)
        else:
            assert self.forward_started_at is not None
            assert self.backward_started_at is not None
            forward_ms = (self.backward_started_at - self.forward_started_at) * 1000.0
            backward_ms = (time.perf_counter() - self.backward_started_at) * 1000.0
        optimizer_ms = None
        if runtime is not None:
            backward_ms = runtime.backward_time_ms
            optimizer_ms = runtime.optimizer_time_ms
        metrics = {
            "performance/forward_time_ms": reference.new_tensor(forward_ms),
            "performance/backward_time_ms": reference.new_tensor(backward_ms),
        }
        if optimizer_ms is not None:
            metrics["performance/optimizer_time_ms"] = reference.new_tensor(optimizer_ms)
        return metrics


class Trainer:
    """The single optimizer loop for both public training stages."""

    def __init__(
        self,
        *,
        config: TrainConfig,
        model: nn.Module,
        data_loader: TrainingDataLoader,
        tracker: ExperimentTracker,
    ) -> None:
        validate_config(config)
        self.config = config
        self.data_loader = data_loader
        self.parallel_runtime = create_parallel_runtime(config)
        self.distributed = self.parallel_runtime.distributed
        self.device = self.parallel_runtime.device
        self.dtype = precision_dtype(config.precision)
        self._build_training_stack(model)
        self.global_step = 0
        self._data_epoch = 0
        self._data_batch_index = 0
        self._restored = False
        self.tracker = tracker
        self.metric_accumulator = MetricAccumulator()
        self._result_metrics = MetricAccumulator()
        self._samples_seen = 0
        self._action_tokens_seen = 0
        self._interval_samples = 0
        self._interval_action_tokens = 0
        self._skipped_steps = 0
        self._consecutive_nonfinite_updates = 0
        self._interval_started_at = time.perf_counter()
        self._tracker_started = False
        self._resume_tracker_run_id: str | None = None
        self._resuming_tracker = False
        self._last_checkpoint_step: int | None = None
        self._last_checkpoint_path: Path | None = None
        self._stop_controller = _StopController.from_environment()
        self.logger = configure_training_logging(
            log_dir=config.tracking.log_dir,
            rank=self.distributed.rank,
        )
        self.checkpoint_manager = CheckpointManager(
            output_dir=config.checkpoint_dir,
            stage=config.stage,
            model=self.model,
            model_config=config.model,
            norm_stats=self.data_loader.norm_stats,
            asset_id=config.data.asset_id or get_robot_adapter(config.data.robot).kind,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            parallel_runtime=self.parallel_runtime,
            optimizer_mode=config.optimizer.mode,
        )

    def _build_training_stack(self, model: nn.Module) -> None:
        self.raw_model = model
        if self.config.resume_from_checkpoint is None:
            load_initial_weights(self.raw_model, self.config.weight_loader)
        self.latent_target_preparer = create_online_latent_target_encoder(
            self.config,
            self.raw_model,
        )
        self._prepare_stage1_state_projector()
        self.config.trainable_modules.validate()
        self.trainability = _select_parameters(
            self.raw_model,
            self.config.model,
            self.config.trainable_modules.names,
            state_projector_names=self.config.trainable_state_projectors,
        )
        self._total_parameters = sum(parameter.numel() for parameter in self.raw_model.parameters())
        self.model = self.parallel_runtime.prepare_model(self.raw_model)
        self.optimizer = create_optimizer(self.model, self.config.optimizer)
        self.scheduler = create_scheduler(
            self.optimizer,
            self.config.optimizer,
            num_train_steps=self.config.num_train_steps,
        )
        self.model, self.optimizer, self.scheduler = self.parallel_runtime.prepare_training(
            self.model,
            self.optimizer,
            self.scheduler,
        )
        self.raw_model = self.parallel_runtime.unwrap_model(self.model)

    def _prepare_stage1_state_projector(self) -> None:
        if self.config.stage != "state_projector_alignment" or self.config.model.architecture == "debug":
            return
        state_projector = getattr(self.raw_model, "state_projector", None)
        if state_projector is None:
            raise ValueError("state_projector_alignment requires a state projector.")
        state_projector.to(dtype=torch.float32)
        if self.config.resume_from_checkpoint is None:
            for name in self.config.trainable_state_projectors:
                state_projector.reset_parameters(name)

    def _forward_batch(
        self,
        observation: Observation,
        targets: TrainingTargets,
        timer: _StepTimer,
    ) -> tuple[Observation, TrainingTargets, dict[str, torch.Tensor]]:
        local_error = None
        losses = None
        try:
            observation = move_to_device(
                observation,
                self.device,
                dtype=self.dtype,
            )
            targets = move_to_device(targets, self.device, dtype=self.dtype)
            if self.latent_target_preparer is not None:
                observation, targets = self.latent_target_preparer.prepare_batch(
                    observation,
                    targets,
                )
            with self.parallel_runtime.autocast():
                losses = self.model(observation, targets)
                if "loss" not in losses:
                    raise KeyError("GearVLA.compute_loss() must return a 'loss' tensor.")
                loss = losses["loss"]
            if loss.ndim != 0 or not torch.isfinite(loss):
                raise FloatingPointError(f"Training loss must be one finite scalar, got {loss}.")
            timer.finish_forward()
        except Exception as error:  # noqa: BLE001
            local_error = f"{type(error).__name__}: {error}"
        distributed_error = synchronize_failure(local_error, device=self.device)
        if distributed_error is not None:
            raise RuntimeError(f"Distributed train step failed: {distributed_error}")
        assert losses is not None
        return observation, targets, losses

    def _loss_metrics(
        self,
        losses: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        objective = self.config.model.objective
        enabled = {"loss": "loss/total"}
        if objective.text_ce_weight > 0:
            enabled["text_ce_loss"] = "loss/language_ce"
        if objective.fast_ce_weight > 0:
            enabled["fast_ce_loss"] = "loss/fast_ce"
        if objective.latent_action_ce_weight > 0:
            enabled["latent_action_ce_loss"] = "loss/latent_action_ce"
        if objective.flow_matching_weight > 0:
            enabled["flow_loss"] = "loss/flow_matching"
        if self.config.model.rotation_aux_loss_weight > 0:
            enabled["rotation_aux_loss"] = "loss/rotation_auxiliary"
        metrics = {
            metric_name: losses[loss_name].detach()
            for loss_name, metric_name in enabled.items()
            if loss_name in losses and losses[loss_name].ndim == 0
        }
        stage = "stage1/" if self.config.stage == "state_projector_alignment" else "stage2/"
        metrics.update(
            {name: value.detach() for name, value in losses.items() if name.startswith(stage) and value.ndim == 0}
        )
        return metrics

    @staticmethod
    def _data_metrics(
        observation: Observation,
        targets: TrainingTargets,
    ) -> dict[str, torch.Tensor]:
        action_mask = targets.action_mask.detach()
        valid_samples = action_mask.reshape(action_mask.shape[0], -1).any(dim=1)
        view_masks = [mask.detach().to(dtype=torch.float32) for mask in observation.image_masks.values()]
        valid_views = torch.stack(view_masks, dim=0).sum(dim=0)
        return {
            "data/valid_sample_ratio": valid_samples.float().mean(),
            "data/action_mask_ratio": action_mask.float().mean(),
            "data/valid_views_mean": valid_views.mean(),
        }

    def train_step(
        self,
        observation: Observation,
        targets: TrainingTargets,
    ) -> TrainStepOutput:
        timer = _StepTimer.start(
            enabled=getattr(self.raw_model, "_diagnostics_enabled", False),
            device=self.device,
        )
        observation, targets, losses = self._forward_batch(
            observation,
            targets,
            timer,
        )
        loss = losses["loss"]
        timer.start_backward()
        runtime_timings = self.parallel_runtime.backward(
            loss,
            collect_timings=timer.enabled,
        )
        metrics = self._loss_metrics(losses)
        metrics.update(timer.finish_backward(runtime=runtime_timings, reference=loss))
        metrics.update(self._data_metrics(observation, targets))
        num_samples = int(targets.actions.shape[0])
        num_action_tokens = int(targets.action_mask.detach().any(dim=-1).sum().to(device="cpu").item())
        return TrainStepOutput(
            loss=loss.detach(),
            metrics=metrics,
            num_samples=num_samples,
            num_action_tokens=num_action_tokens,
            optimizer_step_performed=False,
        )

    def _next_batch(
        self,
        iterator: Iterator[TrainingBatch],
    ) -> tuple[TrainingBatch, Iterator[TrainingBatch]]:
        try:
            batch = next(iterator)
            self._data_batch_index += 1
            return batch, iterator
        except StopIteration:
            self._data_epoch += 1
            self._data_batch_index = 0
            self.data_loader.set_epoch(self._data_epoch)
            iterator = iter(self.data_loader)
            batch = next(iterator)
            self._data_batch_index = 1
            return batch, iterator

    def train(self) -> TrainResult:
        if not self._tracker_started:
            self.tracker.start(
                config=self._tracking_config(),
                resume_run_id=self._resume_tracker_run_id,
            )
            self._tracker_started = True
        if not self._restored:
            set_random_seed(self.config.seed + self.distributed.rank)
        try:
            with self._stop_controller:
                result = self._run_training_loop()
        except BaseException:
            self.logger.exception("Training failed at step %s.", self.global_step)
            self.tracker.finish(status="failed")
            raise
        else:
            self.tracker.finish(status="stopped" if result.termination_reason else "finished")
            return result

    def _enable_step_diagnostics(self) -> bool:
        enabled = (
            self.global_step + 1
        ) % self.config.tracking.log_interval == 0 or self.global_step + 1 == self.config.num_train_steps
        setter = getattr(self.raw_model, "set_diagnostics_enabled", None)
        if setter is not None:
            setter(enabled)
        return enabled

    def _load_batch(
        self,
        iterator: Iterator[TrainingBatch],
    ) -> tuple[TrainingBatch, Iterator[TrainingBatch], float]:
        local_error = None
        batch = None
        started_at = time.perf_counter()
        try:
            batch, iterator = self._next_batch(iterator)
        except Exception as error:  # noqa: BLE001
            local_error = f"{type(error).__name__}: {error}"
        elapsed = time.perf_counter() - started_at
        distributed_error = synchronize_failure(local_error, device=self.device)
        if distributed_error is not None:
            raise RuntimeError(f"Distributed data loading failed: {distributed_error}")
        assert batch is not None
        return batch, iterator, elapsed

    def _log_first_batch(self, batch: TrainingBatch) -> None:
        if not self._should_log_first_batch():
            return
        try:
            self.tracker.log_media(
                self._collect_first_batch_media(batch),
                step=self.global_step,
            )
        except Exception as error:  # noqa: BLE001
            self.logger.warning(
                "First-batch media logging failed; continuing: %s",
                error,
            )

    def _record_step_output(self, output: TrainStepOutput) -> None:
        self.metric_accumulator.update(
            output.metrics,
            weight=output.num_samples,
        )
        self._result_metrics.update(
            output.metrics,
            weight=output.num_samples,
        )
        self._samples_seen += output.num_samples
        self._action_tokens_seen += output.num_action_tokens
        self._interval_samples += output.num_samples
        self._interval_action_tokens += output.num_action_tokens

    def _run_micro_batches(
        self,
        iterator: Iterator[TrainingBatch],
    ) -> tuple[Iterator[TrainingBatch], float]:
        data_time = 0.0
        final_micro_step = self.config.gradient_accumulation_steps - 1
        for micro_step in range(self.config.gradient_accumulation_steps):
            batch, iterator, elapsed = self._load_batch(iterator)
            data_time += elapsed
            self._log_first_batch(batch)
            synchronize = not self.distributed.enabled or micro_step == final_micro_step
            with self.parallel_runtime.accumulate(
                self.model,
                synchronize=synchronize,
            ):
                output = self.train_step(batch.observation, batch.targets)
            self._record_step_output(output)
        return iterator, data_time

    def _finish_optimizer_step(
        self,
        *,
        diagnostics_enabled: bool,
        data_time: float,
        step_started_at: float,
    ) -> tuple[list[nn.Parameter], bool]:
        if not self.parallel_runtime.gradients_synchronized:
            raise RuntimeError("Gradient accumulation ended before the runtime synchronization boundary.")
        trainable = [parameter for parameter in self.raw_model.parameters() if parameter.requires_grad]
        optimizer_status = self.parallel_runtime.optimizer_step_status
        if optimizer_status.skipped:
            self._skipped_steps += 1
            self._consecutive_nonfinite_updates += 1
            groups = optimizer_status.nonfinite_gradient_groups
            if self.distributed.is_primary:
                self.logger.warning(
                    "Skipped a non-finite BF16 update at step %s; groups=%s",
                    self.global_step + 1,
                    groups,
                )
            if self._consecutive_nonfinite_updates > _MAX_CONSECUTIVE_NONFINITE_UPDATES:
                raise FloatingPointError(
                    "DeepSpeed observed non-finite BF16 gradients in "
                    f"{self._consecutive_nonfinite_updates} consecutive windows; "
                    f"last groups={groups}."
                )
            return trainable, False
        self._consecutive_nonfinite_updates = 0
        projector_grad_norm = None
        if self.config.stage == "state_projector_alignment" and self.config.model.architecture != "debug":
            projector_grad_norm = parameter_norm(
                parameter.grad for parameter in trainable if parameter.grad is not None
            )
            if not math.isfinite(projector_grad_norm) or projector_grad_norm <= 0.0:
                raise RuntimeError("Stage 1 requires a finite, non-zero state-projector gradient.")
        grad_norm = self.parallel_runtime.clip_grad_norm(
            trainable,
            self.config.optimizer.max_grad_norm,
        )
        if grad_norm is None and diagnostics_enabled and self.config.optimizer.max_grad_norm is None:
            grad_norm = parameter_norm(parameter.grad for parameter in trainable if parameter.grad is not None)
        optimizer_started_at = time.perf_counter()
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        optimizer_time = time.perf_counter() - optimizer_started_at
        self.global_step += 1
        metrics = {
            "performance/data_time_ms": data_time * 1000.0,
            "performance/step_time_ms": (time.perf_counter() - step_started_at) * 1000.0,
        }
        if not self.parallel_runtime.steps_during_backward:
            metrics["performance/optimizer_time_ms"] = optimizer_time * 1000.0
        if diagnostics_enabled and grad_norm is not None:
            metrics["optimization/grad_norm"] = grad_norm
        if projector_grad_norm is not None:
            metrics["gradients/state_projector_norm"] = projector_grad_norm
        self.metric_accumulator.update(metrics)
        return trainable, True

    def _synchronized_stop_reason(self) -> str | None:
        if not self._stop_controller.synchronize(device=self.device):
            return None
        return self._stop_controller.reason or "peer_rank"

    def _checkpoint_graceful_stop(
        self,
        *,
        reason: str,
        trainable_parameters: list[nn.Parameter],
        metrics_logged: bool,
    ) -> Path:
        if not metrics_logged:
            self._log_metrics(trainable_parameters)
        self.logger.warning(
            "Graceful stop requested at step %s: %s",
            self.global_step,
            reason,
        )
        return self.save_checkpoint()

    def _run_training_loop(self) -> TrainResult:
        self.model.train()
        self.data_loader.set_epoch(self._data_epoch)
        iterator = iter(self.data_loader)
        iterator = self._restore_data_position(iterator)
        self.optimizer.zero_grad(set_to_none=True)
        starting_step = self.global_step
        checkpoint = None
        termination_reason = None
        while self.global_step < self.config.num_train_steps:
            step_started_at = time.perf_counter()
            diagnostics = self._enable_step_diagnostics()
            iterator, data_time = self._run_micro_batches(iterator)
            trainable, optimizer_step_performed = self._finish_optimizer_step(
                diagnostics_enabled=diagnostics,
                data_time=data_time,
                step_started_at=step_started_at,
            )
            if not optimizer_step_performed:
                termination_reason = self._synchronized_stop_reason()
                if termination_reason is not None:
                    checkpoint = self._checkpoint_graceful_stop(
                        reason=termination_reason,
                        trainable_parameters=trainable,
                        metrics_logged=False,
                    )
                    break
                continue
            should_log = (
                self.global_step % self.config.tracking.log_interval == 0
                or self.global_step == self.config.num_train_steps
            )
            if should_log:
                self._log_metrics(trainable)
            termination_reason = self._synchronized_stop_reason()
            if termination_reason is not None:
                checkpoint = self._checkpoint_graceful_stop(
                    reason=termination_reason,
                    trainable_parameters=trainable,
                    metrics_logged=should_log,
                )
                break
            checkpoint_interval = self.config.checkpoint_interval
            if (
                checkpoint_interval is not None
                and self.global_step % checkpoint_interval == 0
                and self.global_step < self.config.num_train_steps
            ):
                self.save_checkpoint()
                termination_reason = self._synchronized_stop_reason()
                if termination_reason is not None:
                    checkpoint = self._checkpoint_graceful_stop(
                        reason=termination_reason,
                        trainable_parameters=trainable,
                        metrics_logged=should_log,
                    )
                    break

        if checkpoint is None:
            checkpoint = self._last_checkpoint_path
            if checkpoint is None or self.global_step != starting_step:
                checkpoint = self.save_checkpoint()
        return TrainResult(
            global_step=self.global_step,
            checkpoint_path=checkpoint,
            metrics=sanitize_metrics(self._result_metrics.compute()),
            termination_reason=termination_reason,
        )

    def _restore_data_position(
        self,
        iterator: Iterator[TrainingBatch],
    ) -> Iterator[TrainingBatch]:
        if not self._restored or self._data_batch_index == 0:
            return iterator

        rng_state = capture_rng_state()
        try:
            for _ in range(self._data_batch_index):
                next(iterator)
        except StopIteration as error:
            raise RuntimeError("Checkpoint data cursor exceeds the restored epoch.") from error
        finally:
            restore_rng_state(rng_state, rank=0)
        return iterator

    def _reduce_interval_metrics(
        self,
        trainable_parameters: list[nn.Parameter],
    ) -> dict[str, float | int]:
        elapsed = max(time.perf_counter() - self._interval_started_at, 1e-12)
        self.metric_accumulator.update(
            {
                "trainer/optimizer_step": self.global_step,
                "trainer/progress": self.global_step / self.config.num_train_steps,
                "optimization/learning_rate": self.optimizer.param_groups[0]["lr"],
                "optimization/param_norm": self.parallel_runtime.parameter_norm(trainable_parameters),
                "optimization/skipped_steps": self._skipped_steps,
                **collect_system_metrics(self.device),
            }
        )
        metrics = reduce_weighted_metrics(
            self.metric_accumulator.tensor_state(device=self.device),
            distributed_runtime=self.distributed,
        )
        (
            samples_seen,
            action_tokens_seen,
            interval_samples,
            interval_action_tokens,
            elapsed,
        ) = reduce_interval_totals(
            samples_seen=self._samples_seen,
            action_tokens_seen=self._action_tokens_seen,
            interval_samples=self._interval_samples,
            interval_action_tokens=self._interval_action_tokens,
            interval_seconds=elapsed,
            device=self.device,
            distributed_runtime=self.distributed,
        )
        metrics.update(
            {
                "trainer/samples_seen": samples_seen,
                "trainer/action_tokens_seen": action_tokens_seen,
                "performance/samples_per_second": interval_samples / elapsed,
                "performance/action_tokens_per_second": (interval_action_tokens / elapsed),
            }
        )
        return sanitize_metrics(metrics)

    def _emit_metrics(self, metrics: dict[str, float | int]) -> None:
        if not self.distributed.is_primary:
            return
        self.tracker.log_metrics(metrics, step=self.global_step)
        log_training_progress(
            self.logger,
            metrics,
            step=self.global_step,
            total_steps=self.config.num_train_steps,
        )
        histogram_interval = self.config.tracking.histogram_log_interval
        if histogram_interval is None or self.global_step % histogram_interval != 0:
            return
        histograms = self._collect_histograms()
        if not histograms:
            return
        try:
            self.tracker.log_media(histograms, step=self.global_step)
        except Exception as error:  # noqa: BLE001
            self.logger.warning(
                "Histogram logging failed; continuing: %s",
                error,
            )

    def _log_metrics(self, trainable_parameters: list[nn.Parameter]) -> None:
        metrics = self._reduce_interval_metrics(trainable_parameters)
        self._emit_metrics(metrics)
        self.metric_accumulator.reset()
        self._interval_samples = 0
        self._interval_action_tokens = 0
        self._interval_started_at = time.perf_counter()

    def _collect_histograms(self) -> dict[str, torch.Tensor]:
        prefixes = (
            "embodiment.state_projector",
            "action.expert.input_projection",
            "action.expert.output_projection",
        )
        return {
            f"histograms/{name}": parameter.detach()
            for name, parameter in self.raw_model.named_parameters()
            if any(name.startswith(prefix) for prefix in prefixes)
        }

    def _should_log_first_batch(self) -> bool:
        return (
            self.distributed.is_primary
            and self.config.tracking.log_first_batch
            and self.global_step == 0
            and not self._resuming_tracker
            and not getattr(self, "_first_batch_logged", False)
        )

    @staticmethod
    def _display_image(image: torch.Tensor) -> torch.Tensor:
        image = image.detach().to(device="cpu")
        if image.ndim == 4:
            image = image[0]
        if image.ndim == 3 and image.shape[0] in {1, 3, 4}:
            image = image.permute(1, 2, 0)
        image = image.float()
        if image.numel() and (float(image.min()) < 0.0 or float(image.max()) > 1.0):
            mean = image.new_tensor([0.485, 0.456, 0.406])
            std = image.new_tensor([0.229, 0.224, 0.225])
            if image.shape[-1] == 3:
                image = image * std + mean
        return (image.clamp(0.0, 1.0) * 255.0).round().to(dtype=torch.uint8)

    def _collect_first_batch_media(self, batch: TrainingBatch) -> dict[str, object]:
        self._first_batch_logged = True
        sample_count = min(8, int(batch.observation.state.shape[0]))
        camera_names = tuple(sorted(batch.observation.images))
        camera_views: list[torch.Tensor] = []
        for sample_index in range(sample_count):
            views = [self._display_image(batch.observation.images[name][sample_index]) for name in camera_names]
            camera_views.append(torch.cat(views, dim=1))
        prompts = [
            " ".join(str(int(token)) for token in batch.observation.tokenized_prompt[index].detach())
            for index in range(sample_count)
        ]
        actions = batch.targets.actions[:sample_count].detach().to(device="cpu")
        states = batch.observation.state[:sample_count].detach().to(device="cpu")
        return {
            "media/camera_views": camera_views,
            "media/prompt_examples": prompts,
            "media/action_targets": actions,
            "media/state_summary": states,
        }

    @staticmethod
    def _git_metadata() -> dict[str, str | bool]:
        try:

            def run_git(*args: str) -> str:
                return subprocess.run(
                    ["git", *args],
                    check=False,
                    capture_output=True,
                    text=True,
                ).stdout.strip()

            return {
                "git/commit": run_git("rev-parse", "HEAD"),
                "git/branch": run_git("branch", "--show-current"),
                "git/dirty": bool(run_git("status", "--porcelain")),
            }
        except OSError:
            return {
                "git/commit": "unknown",
                "git/branch": "unknown",
                "git/dirty": False,
            }

    def _tracking_config(self) -> dict:
        payload = self.config.to_tracking_dict()
        norm_identity = hashlib.sha256(
            json.dumps(
                self.config.data.norm_stats,
                sort_keys=True,
                default=str,
            ).encode("utf-8")
        ).hexdigest()[:16]
        trainable = self.trainability.trainable_parameters
        total = self._total_parameters
        source_contract = getattr(self.raw_model, "checkpoint_contract", None) or {}
        source_path = self.config.resume_from_checkpoint or self.config.weight_loader.path
        payload.update(
            {
                **self._git_metadata(),
                "runtime/hostname": platform.node(),
                "runtime/world_size": self.distributed.world_size,
                "runtime/precision": self.config.precision,
                "runtime/pytorch_version": torch.__version__,
                "runtime/cuda_version": torch.version.cuda,
                "runtime/python_version": sys.version.split()[0],
                "model/total_parameters": total,
                "model/trainable_parameters": trainable,
                "model/trainable_ratio": trainable / max(total, 1),
                "data/dataset_name": self.config.data.dataset_name,
                "data/normalization_identity": norm_identity,
                "checkpoint/source_path": (source_path.name if source_path is not None else None),
                "checkpoint/source_format": source_contract.get("format"),
                "checkpoint/source_version": source_contract.get("version"),
            }
        )
        if self.latent_target_preparer is not None:
            payload["data/latent_action_target"] = dict(self.latent_target_preparer.metadata)
        return payload

    def save_checkpoint(self) -> Path:
        if self._last_checkpoint_step == self.global_step and self._last_checkpoint_path is not None:
            return self._last_checkpoint_path
        rng_states = all_gather_object(capture_rng_state())
        local_trainer_state = {
            "data_epoch": self._data_epoch,
            "data_batch_index": self._data_batch_index,
            "samples_seen": self._samples_seen,
            "action_tokens_seen": self._action_tokens_seen,
            "skipped_steps": self._skipped_steps,
        }
        trainer_states = all_gather_object(local_trainer_state)
        trainer_state = {
            **local_trainer_state,
            "world_size": self.distributed.world_size,
            "per_rank": trainer_states,
        }
        checkpoint = self.checkpoint_manager.save(
            global_step=self.global_step,
            optimizer_step=self.global_step,
            trainer_state=trainer_state,
            rng_states=rng_states,
            tracker_state=TrackerCheckpointState(
                backend=self.config.tracking.backend,
                run_id=self.tracker.run_id,
                project=self.config.tracking.project,
                entity=self.config.tracking.entity,
            ),
        )
        if self.distributed.is_primary:
            self.tracker.set_summary(
                {
                    "trainer/global_step": self.global_step,
                    "checkpoint/step": self.global_step,
                    "checkpoint/path": checkpoint.parent.name,
                }
            )
            should_log_artifact = self.config.tracking.log_checkpoints == "all" or (
                self.config.tracking.log_checkpoints == "final" and self.global_step >= self.config.num_train_steps
            )
            if should_log_artifact:
                self.tracker.log_artifact(
                    str(checkpoint),
                    name=f"{self.config.name}-checkpoint-{self.global_step}",
                    artifact_type="checkpoint",
                    aliases=(("final",) if self.global_step >= self.config.num_train_steps else ()),
                )
        self._last_checkpoint_step = self.global_step
        self._last_checkpoint_path = checkpoint
        return checkpoint

    def restore_checkpoint(self, checkpoint_path: str | Path) -> None:
        restored = self.checkpoint_manager.restore(
            checkpoint_path,
            rank=self.distributed.rank,
        )
        self.global_step = restored.global_step
        self._last_checkpoint_step = restored.global_step
        self._last_checkpoint_path = restored.checkpoint.path
        trainer_state = dict(restored.trainer_state)
        per_rank_state = trainer_state.get("per_rank")
        if isinstance(per_rank_state, list):
            checkpoint_world_size = int(trainer_state.get("world_size", len(per_rank_state)))
            if (
                checkpoint_world_size != self.distributed.world_size
                or len(per_rank_state) != self.distributed.world_size
            ):
                raise ValueError(
                    "Checkpoint world size differs from the current runtime: "
                    f"checkpoint={checkpoint_world_size}, "
                    f"runtime={self.distributed.world_size}."
                )
            trainer_state = dict(per_rank_state[self.distributed.rank])
        self._resume_tracker_run_id = (
            restored.tracker_state.run_id if restored.tracker_state.backend == self.config.tracking.backend else None
        )
        self._resuming_tracker = True
        self._data_epoch = int(trainer_state.get("data_epoch", 0))
        self._data_batch_index = int(trainer_state.get("data_batch_index", 0))
        if self._data_batch_index and self.distributed.is_primary:
            self.logger.info(
                "Restoring streaming data at epoch %s after %s consumed batches.",
                self._data_epoch,
                self._data_batch_index,
            )
        self._samples_seen = int(trainer_state.get("samples_seen", 0))
        self._action_tokens_seen = int(trainer_state.get("action_tokens_seen", 0))
        self._skipped_steps = int(trainer_state.get("skipped_steps", 0))
        self.data_loader.set_epoch(self._data_epoch)
        self._restored = True
        barrier()


def create_trainer(
    *,
    config: TrainConfig,
    model: nn.Module,
    data_loader: TrainingDataLoader,
) -> Trainer:
    tracker = create_experiment_tracker(
        config.tracking,
        is_main_process=get_distributed_context().is_primary,
        experiment_name=config.name,
    )
    trainer = Trainer(
        config=config,
        model=model,
        data_loader=data_loader,
        tracker=tracker,
    )
    if config.resume_from_checkpoint is not None:
        trainer.restore_checkpoint(config.resume_from_checkpoint)
    return trainer


__all__ = ["TrainResult", "TrainStepOutput", "Trainer", "create_trainer"]
