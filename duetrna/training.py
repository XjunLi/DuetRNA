"""Training callbacks and distributed logging helpers.

Runtime helpers adapted from
https://github.com/microsoft/protein-frame-flow/blob/main/experiments/utils.py
"""

import logging

import torch
from pytorch_lightning import Callback
from pytorch_lightning.utilities.rank_zero import rank_zero_only


def get_pylogger(name=__name__) -> logging.Logger:
    """Initialize a rank-zero-only Python logger."""
    logger = logging.getLogger(name)
    for level in ("debug", "info", "warning", "error", "exception", "fatal", "critical"):
        setattr(logger, level, rank_zero_only(getattr(logger, level)))
    return logger


def flatten_dict(raw_dict):
    flattened = []
    for k, v in raw_dict.items():
        if isinstance(v, dict):
            flattened.extend((f"{k}:{i}", j) for i, j in flatten_dict(v))
        else:
            flattened.append((k, v))
    return flattened


class NanGradientCallback(Callback):
    """Fail immediately before an optimizer step if any parameter gradient is non-finite."""

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        del optimizer
        grad_info = self._first_nonfinite_gradient(pl_module)
        if grad_info is None:
            return
        param_name, nonfinite_count, finite_max_abs = grad_info
        if trainer.logger is not None:
            trainer.logger.log_metrics(
                {
                    "nan_gradient_detected": 1,
                    "nonfinite_gradient_count": float(nonfinite_count),
                    "nonfinite_gradient_finite_max_abs": float(finite_max_abs),
                },
                step=trainer.global_step,
            )
        raise FloatingPointError(
            "Non-finite gradients detected at global step "
            f"{trainer.global_step}, first_param={param_name}, "
            f"nonfinite_count={nonfinite_count}, finite_max_abs={finite_max_abs:.4e}"
        )

    def _first_nonfinite_gradient(self, pl_module):
        for name, param in pl_module.named_parameters():
            if param.grad is None:
                continue
            grad = param.grad
            finite_mask = torch.isfinite(grad)
            if bool(finite_mask.all()):
                continue
            finite_grad = grad[finite_mask]
            finite_max_abs = float(finite_grad.abs().max().item()) if finite_grad.numel() > 0 else 0.0
            return name, int((~finite_mask).sum().item()), finite_max_abs
        return None


__all__ = ["NanGradientCallback", "flatten_dict", "get_pylogger"]
