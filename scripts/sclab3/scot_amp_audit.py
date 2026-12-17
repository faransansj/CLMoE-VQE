#!/usr/bin/env python3
"""Observe native SCoT AMP updates; a capped probe is not a completed smoke.

Production entrypoint accepts the native training argv unchanged. Local tests may
use install_audit(torch, path, scaler_class=torch.amp.GradScaler) with a real CPU
GradScaler; this does not relax the production torch 2.2.2 CUDA requirement.
"""

import functools
import importlib
import json
import math
from pathlib import Path
import runpy
import sys
import weakref


PROBE_STOP_BOUNDARY = (
    "Inside GradScaler.update, after the real scale update and audit event; "
    "before returning to the native caller's scheduler and zero_grad. "
    "This does not establish completion of the current batch or first task."
)


class ProbeStop(BaseException):
    """Intentional diagnostic boundary, not native training completion."""


def _number(value):
    if hasattr(value, "detach"):
        value = value.detach().item()
    value = float(value)
    if math.isfinite(value):
        return value
    return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")


def _empty_summary(probe_only):
    return {
        "kind": "SCoT-AMP-audit",
        "probe_only": probe_only,
        "native_completed": False,
        "amp_attempts": 0,
        "optimizer_steps": 0,
        "skipped_steps": 0,
        "scaler_instances": 0,
        "nonfinite_gradient_attempts": 0,
        "error": None,
        "stop_reason": None,
        "probe_stop_boundary": PROBE_STOP_BOUNDARY if probe_only else None,
    }


class AmpAudit:
    def __init__(self, torch_module, event_path, max_amp_steps=None, scaler_class=None):
        if max_amp_steps is not None and (
            type(max_amp_steps) is not int or max_amp_steps < 1
        ):
            raise ValueError("max_amp_steps must be a positive integer or null")
        self.torch = torch_module
        self.event_path = Path(event_path)
        self.max_amp_steps = max_amp_steps
        self.scaler_class = scaler_class or torch_module.cuda.amp.GradScaler
        self.amp_attempts = 0
        self.optimizer_steps = 0
        self.skipped_steps = 0
        self.scaler_instances = 0
        self.nonfinite_gradient_attempts = 0
        self.probe_stopped = False
        self._scalers = weakref.WeakKeyDictionary()
        self._optimizers = weakref.WeakKeyDictionary()
        self._optimizer_instances = 0
        self._pending = None
        self._clip_norm = None
        self._originals = []
        self._stream = None
        self._optimizer_hook = None

    def _emit(self, event, **fields):
        self._stream.write(json.dumps({"event": event, **fields}, allow_nan=False) + "\n")
        self._stream.flush()

    def _optimizer_id(self, optimizer):
        if optimizer not in self._optimizers:
            self._optimizer_instances += 1
            self._optimizers[optimizer] = self._optimizer_instances
        return self._optimizers[optimizer]

    def _optimizer_called(self, optimizer, args, kwargs):
        self.optimizer_steps += 1
        optimizer_id = self._optimizer_id(optimizer)
        if self._pending is not None and self._pending["optimizer_id"] == optimizer_id:
            self._pending["optimizer_steps"] += 1
        self._emit("optimizer_step", optimizer_id=optimizer_id,
                   optimizer_steps_total=self.optimizer_steps,
                   attempt=self._pending["attempt"] if self._pending else None)

    def _patch(self, owner, name, replacement):
        self._originals.append((owner, name, getattr(owner, name)))
        setattr(owner, name, replacement)

    def __enter__(self):
        if self._stream is not None:
            raise RuntimeError("An AmpAudit instance can only be installed once")
        self._stream = self.event_path.open("x", encoding="utf-8")
        scaler_class = self.scaler_class
        original_init = scaler_class.__init__
        original_step = scaler_class.step
        original_update = scaler_class.update
        original_clip = self.torch.nn.utils.clip_grad_norm_
        audit = self

        @functools.wraps(original_init)
        def scaler_init(scaler, *args, **kwargs):
            original_init(scaler, *args, **kwargs)
            audit.scaler_instances += 1
            audit._scalers[scaler] = audit.scaler_instances
            audit._emit("scaler_created", scaler_id=audit.scaler_instances,
                        initial_scale=_number(scaler.get_scale()),
                        enabled=scaler.is_enabled())

        @functools.wraps(original_clip)
        def clip_grad_norm(*args, **kwargs):
            norm = original_clip(*args, **kwargs)
            audit._clip_norm = _number(norm)
            return norm

        @functools.wraps(original_step)
        def scaler_step(scaler, optimizer, *args, **kwargs):
            if audit._pending is not None:
                raise RuntimeError("Audit supports native SCoT's one optimizer step per scaler update")
            audit.amp_attempts += 1
            pending = {
                "attempt": audit.amp_attempts,
                "scaler_id": audit._scalers[scaler],
                "optimizer_id": audit._optimizer_id(optimizer),
                "scale_before": _number(scaler.get_scale()),
                "lr": [_number(group["lr"]) for group in optimizer.param_groups],
                "clip_norm": audit._clip_norm,
                "optimizer_steps": 0,
            }
            audit._clip_norm = None
            audit._pending = pending
            try:
                result = original_step(scaler, optimizer, *args, **kwargs)
                # GradScaler.update clears this mapping: read it before that call.
                state = scaler._per_optimizer_states.get(id(optimizer), {})
                found = {str(device): _number(value) for device, value in
                         state.get("found_inf_per_device", {}).items()}
                pending["found_inf_per_device"] = found
                pending["found_inf"] = sum(found.values()) if found else None
                if pending["found_inf"] is not None and pending["found_inf"] > 0:
                    audit.nonfinite_gradient_attempts += 1
                return result
            except BaseException as exc:
                audit._emit("amp_attempt_error", **pending,
                            phase="step", error=f"{type(exc).__name__}: {exc}")
                raise

        @functools.wraps(original_update)
        def scaler_update(scaler, *args, **kwargs):
            pending = audit._pending
            if pending is None or pending["scaler_id"] != audit._scalers[scaler]:
                raise RuntimeError("Audit expected a native scaler.step before scaler.update")
            try:
                result = original_update(scaler, *args, **kwargs)
            except BaseException as exc:
                audit._emit("amp_attempt_error", **pending,
                            phase="update", error=f"{type(exc).__name__}: {exc}")
                raise
            pending["scale_after"] = _number(scaler.get_scale())
            pending["optimizer_called"] = pending["optimizer_steps"] > 0
            pending["skipped"] = not pending["optimizer_called"]
            audit.skipped_steps += int(pending["skipped"])
            audit._emit("amp_attempt", **pending)
            audit._pending = None
            if audit.max_amp_steps is not None and audit.amp_attempts >= audit.max_amp_steps:
                audit.probe_stopped = True
                raise ProbeStop(PROBE_STOP_BOUNDARY)
            return result

        try:
            optimizer_module = importlib.import_module("torch.optim.optimizer")
            self._optimizer_hook = optimizer_module.register_optimizer_step_post_hook(
                self._optimizer_called
            )
            self._patch(scaler_class, "__init__", scaler_init)
            self._patch(scaler_class, "step", scaler_step)
            self._patch(scaler_class, "update", scaler_update)
            self._patch(self.torch.nn.utils, "clip_grad_norm_", clip_grad_norm)
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def __exit__(self, exc_type, exc, traceback):
        for owner, name, original in reversed(self._originals):
            setattr(owner, name, original)
        self._originals.clear()
        if self._optimizer_hook is not None:
            self._optimizer_hook.remove()
        if self._stream is not None:
            self._stream.close()
        return False

    def summary(self, native_completed=False, error=None):
        report = _empty_summary(self.max_amp_steps is not None)
        for name in ("amp_attempts", "optimizer_steps", "skipped_steps",
                     "scaler_instances", "nonfinite_gradient_attempts"):
            report[name] = getattr(self, name)
        report.update(
            native_completed=native_completed,
            error=error,
            stop_reason=("error" if error is not None else "max_amp_steps" if self.probe_stopped
                         else "native_return" if native_completed else None),
            incomplete_amp_attempt=self._pending,
        )
        return report


def install_audit(torch_module, event_path, max_amp_steps=None, scaler_class=None):
    """Return an observer context manager; construct scalers inside the context."""
    return AmpAudit(torch_module, event_path, max_amp_steps, scaler_class)


def _run_directory(argv):
    outputs = []
    for index, arg in enumerate(argv):
        if arg == "--output":
            if index + 1 == len(argv):
                raise ValueError("--output requires a path")
            outputs.append(argv[index + 1])
        elif arg.startswith("--output="):
            outputs.append(arg.split("=", 1)[1])
    if len(outputs) != 1:
        raise ValueError("Exactly one native --output RUN/snap is required")
    output = Path(outputs[0]).resolve()
    if output.name != "snap":
        raise ValueError("Native --output must name RUN/snap")
    return output.parent


def main():
    run = _run_directory(sys.argv[1:])
    audit = None
    report = _empty_summary(False)
    native_completed = False
    error = None
    try:
        config = json.loads((run / "amp-audit-config.json").read_text())
        max_amp_steps = config["max_amp_steps"]
        if max_amp_steps is not None and (type(max_amp_steps) is not int or max_amp_steps != 4):
            raise ValueError("Production audit requires max_amp_steps=4 (probe) or null (smoke)")
        report["probe_only"] = max_amp_steps is not None
        report["probe_stop_boundary"] = PROBE_STOP_BOUNDARY if report["probe_only"] else None
        import torch
        if torch.__version__.split("+", 1)[0] != "2.2.2":
            raise RuntimeError(f"Production AMP audit requires torch 2.2.2, got {torch.__version__}")
        if not torch.cuda.is_available():
            raise RuntimeError("Production AMP audit requires CUDA; CPU is only for install_audit tests")
        if "--fp16" not in sys.argv[1:]:
            raise ValueError("Production audit requires the unchanged native --fp16 flag")
        audit = install_audit(torch, run / "amp-step-audit.jsonl", max_amp_steps)
        try:
            with audit:
                runpy.run_module("vqacl_tv", run_name="__main__", alter_sys=True)
                native_completed = True
        except ProbeStop:
            if not audit.probe_stopped:
                raise
            print("AMP_PROBE_STOP", PROBE_STOP_BOUNDARY, flush=True)
        if native_completed:
            if not torch.cuda.is_initialized():
                raise RuntimeError("CUDA was not initialized by the trainer")
            torch.cuda.synchronize(0)
            memory = {
                "device": 0,
                "max_memory_allocated_bytes": torch.cuda.max_memory_allocated(0),
                "max_memory_reserved_bytes": torch.cuda.max_memory_reserved(0),
                "scope": "training worker PyTorch allocator; excludes non-PyTorch CUDA allocations",
            }
            (run / "cuda-memory.json").write_text(json.dumps(memory, indent=2) + "\n")
            print("CUDA_MEMORY_PEAK", memory, flush=True)
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if audit is not None:
            report = audit.summary(native_completed=native_completed, error=error)
        elif error is not None:
            report.update(error=error, stop_reason="error")
        (run / "amp-audit-summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print("AMP_AUDIT_SUMMARY", json.dumps(report, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
