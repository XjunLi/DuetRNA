from __future__ import annotations

import os
from contextlib import nullcontext
from pathlib import Path
import sys

# Resolve local packages for both direct-file and module execution.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import time

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.core.override_parser.overrides_parser import OverridesParser
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Callback, Trainer

from duetrna import training as eu
from duetrna.data.dataset import LengthDataset
from duetrna.sample_run import generation_run, validate_generation_request
from duetrna.models.flow_module import DuetRNAFlowModule


log = eu.get_pylogger(__name__)


def _process_rank() -> int:
    return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))


def resolve_benchmark_preset(preset: str | None) -> Path | None:
    if not preset:
        return None
    preset_path = Path(str(preset))
    if not preset_path.is_absolute():
        preset_path = REPO_ROOT / preset_path
    if not preset_path.exists():
        raise FileNotFoundError(f"Benchmark preset not found: {preset_path}")
    return preset_path


def apply_benchmark_preset(cfg: DictConfig, *, override_keys=None) -> DictConfig:
    """Apply protocol defaults while retaining explicit configuration choices."""
    preset_path = resolve_benchmark_preset(cfg.inference.benchmark_preset)
    if preset_path is None:
        return cfg
    preset_cfg = OmegaConf.load(preset_path)
    defaults = OmegaConf.to_container(
        OmegaConf.load(Path(__file__).parent / "configs/inference.yaml"), resolve=False,
    )
    configured = OmegaConf.to_container(cfg, resolve=False)
    if override_keys is None:
        overrides = HydraConfig.get().overrides.task if HydraConfig.initialized() else []
        override_keys = {
            override.key_or_group
            for override in OverridesParser.create().parse_overrides(overrides)
        }
    missing = object()

    def lookup(mapping, parts):
        for part in parts:
            if not isinstance(mapping, dict) or part not in mapping:
                return missing
            mapping = mapping[part]
        return mapping

    def leaves(mapping, parts=()):
        for key, value in mapping.items():
            path = (*parts, key)
            if isinstance(value, dict):
                yield from leaves(value, path)
            else:
                yield path, value

    result = OmegaConf.merge(cfg)
    OmegaConf.set_struct(result, False)
    for parts, value in leaves(OmegaConf.to_container(preset_cfg, resolve=False)):
        key = ".".join(parts)
        explicit = any(key == path or key.startswith(path + ".") for path in override_keys)
        current = lookup(configured, parts)
        if explicit or (current is not missing and current != lookup(defaults, parts)):
            continue
        OmegaConf.update(result, key, value, merge=False, force_add=True)
    return result


def _evalsuite_gpu_ids(infer_cfg: DictConfig) -> tuple[int, int]:
    _, devices, _ = _trainer_device_config(infer_cfg)
    return 0, int(devices > 1)


def _load_ckpt_cfg(ckpt_dir, explicit_path=None):
    if explicit_path:
        requested_path = os.path.expanduser(str(explicit_path))
        candidates = [requested_path]
        if not os.path.isabs(requested_path):
            candidates.append(os.path.join(ckpt_dir, requested_path))
        for path in candidates:
            if os.path.isfile(path):
                return OmegaConf.load(path), path
        raise FileNotFoundError(
            "The requested checkpoint training configuration does not exist: "
            f"{explicit_path}"
        )

    config_path = os.path.join(ckpt_dir, "config.yaml")
    if os.path.isfile(config_path):
        return OmegaConf.load(config_path), config_path

    raise FileNotFoundError(
        f"No checkpoint training configuration found in {ckpt_dir}. Expected "
        "config.yaml; otherwise set inference.training_config_path."
    )


def _load_flow_module(ckpt_path: str, cfg: DictConfig) -> DuetRNAFlowModule:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"]
    module = DuetRNAFlowModule(cfg)
    module.load_state_dict(state_dict, strict=True)
    if bool(cfg.inference.use_ema_weights):
        copied = _copy_ema_weights(module.model, ckpt.get("ema_state_dict"))
        log.info(f"Loaded EMA weights for DuetRNA inference: {copied} tensors")
    else:
        log.info("Loaded model state_dict weights for DuetRNA inference")
    return module


def _copy_ema_weights(model, ema_state) -> int:
    """Copy EMA parameters from ``ema_state`` into ``model``."""
    if not ema_state:
        raise ValueError("EMA weights requested, but checkpoint does not contain `ema_state_dict`.")
    model_params = dict(model.named_parameters())
    required = {
        name for name, param in model_params.items()
        if param.requires_grad and torch.is_floating_point(param)
    }
    missing = sorted(required - ema_state.keys())
    unexpected = sorted(ema_state.keys() - model_params.keys())
    mismatched = sorted(
        name for name in ema_state.keys() & model_params.keys()
        if ema_state[name].shape != model_params[name].shape
    )
    if missing or unexpected or mismatched:
        raise ValueError(
            f"EMA checkpoint mismatch: missing={missing}, unexpected={unexpected}, "
            f"shape_mismatch={mismatched}"
        )
    with torch.no_grad():
        for name, value in ema_state.items():
            param = model_params[name]
            param.copy_(value.to(device=param.device, dtype=param.dtype))
    return len(ema_state)


def _trainer_device_config(infer_cfg: DictConfig, *, sample_count: int | None = None) -> tuple[str, int, str]:
    requested = int(infer_cfg.num_gpus)
    if not infer_cfg.use_gpu or requested <= 0:
        return "cpu", 1, "auto"
    visible = torch.cuda.device_count()
    if visible <= 0:
        raise RuntimeError(
            "No visible CUDA devices found but inference.use_gpu=true. "
            "Set `inference.use_gpu=false` to run on CPU."
        )
    if requested > visible:
        raise ValueError(
            f"Requested {requested} GPU(s), but only {visible} CUDA device(s) are visible. "
            "Set `inference.num_gpus` accordingly."
        )
    devices = requested
    if sample_count is not None:
        if sample_count < 1:
            raise ValueError("Generation requires at least one sample")
        devices = min(devices, sample_count)
    return "gpu", devices, "ddp" if devices > 1 else "auto"


def _prepare_runtime_cfg(cfg: DictConfig) -> tuple[DictConfig, str]:
    ckpt_path = cfg.inference.ckpt_path
    ckpt_dir = os.path.dirname(ckpt_path)
    ckpt_cfg, ckpt_cfg_path = _load_ckpt_cfg(
        ckpt_dir,
        explicit_path=cfg.inference.training_config_path,
    )

    OmegaConf.set_struct(cfg, False)
    OmegaConf.set_struct(ckpt_cfg, False)
    cfg = OmegaConf.merge(ckpt_cfg, cfg)
    cfg = apply_benchmark_preset(cfg)
    cfg.experiment.checkpointer.dirpath = "./"
    return cfg, ckpt_cfg_path


class _PredictionCompletionBarrier(Callback):
    def on_predict_end(self, trainer, pl_module):
        # Synchronize while the process group is still alive. After predict()
        # returns, Lightning may already have torn down the DDP strategy.
        if trainer.world_size > 1:
            trainer.strategy.barrier("duetrna_prediction_complete")


class DuetRNASampler:
    def __init__(self, cfg: DictConfig):
        cfg, ckpt_cfg_path = _prepare_runtime_cfg(cfg)
        ckpt_path = cfg.inference.ckpt_path

        self._cfg = cfg
        self._infer_cfg = cfg.inference
        self._samples_cfg = self._infer_cfg.samples
        self._output_dir = os.path.join(self._infer_cfg.output_dir, self._infer_cfg.name)
        self._eval_dataset = LengthDataset(self._samples_cfg)
        self._flow_module = _load_flow_module(ckpt_path=ckpt_path, cfg=cfg)
        log.info(f"Loaded checkpoint config from {ckpt_cfg_path}")

        self._flow_module.eval()
        self._flow_module.configure_inference(self._infer_cfg, self._output_dir)

    @property
    def cfg(self) -> DictConfig:
        return self._cfg

    def run_sampling(self):
        accelerator, devices, strategy = _trainer_device_config(
            self._infer_cfg, sample_count=len(self._eval_dataset),
        )

        dataloader = torch.utils.data.DataLoader(
            self._eval_dataset,
            batch_size=1,
            shuffle=False,
            drop_last=False,
        )
        trainer = Trainer(
            accelerator=accelerator, strategy=strategy, devices=devices,
            callbacks=[_PredictionCompletionBarrier()], logger=False, enable_checkpointing=False,
        )
        start_time = time.time()
        run = generation_run(Path(self._output_dir), self._cfg, self._eval_dataset) if _process_rank() == 0 else nullcontext()
        with run:
            trainer.predict(self._flow_module, dataloaders=dataloader)
        elapsed_time = time.time() - start_time
        log.info(f"Finished DuetRNA inference in {elapsed_time:.2f}s with {len(self._eval_dataset)} samples")
        return trainer.is_global_zero


@hydra.main(version_base=None, config_path="configs", config_name="inference")
def run(cfg: DictConfig) -> None:
    runtime_cfg = None
    is_global_zero = _process_rank() == 0
    if cfg.inference.run_inference:
        log.info("Starting DuetRNA inference")
        sampler = DuetRNASampler(cfg)
        runtime_cfg = sampler.cfg
        is_global_zero = sampler.run_sampling()
    elif cfg.inference.evalsuite.run_eval:
        runtime_cfg, _ = _prepare_runtime_cfg(cfg)

    eval_cfg = runtime_cfg if runtime_cfg is not None else cfg
    if is_global_zero and eval_cfg.inference.evalsuite.run_eval:
        from benchmark.evalsuite import DuetRNAEvalSuite

        rna_samples_dir = f"{eval_cfg.inference.output_dir}/{eval_cfg.inference.name}"
        validate_generation_request(Path(rna_samples_dir), eval_cfg)
        saving_dir = eval_cfg.inference.evalsuite.eval_save_dir
        gpu_id1, gpu_id2 = _evalsuite_gpu_ids(eval_cfg.inference)
        evalsuite = DuetRNAEvalSuite(
            save_dir=saving_dir,
            paths=eval_cfg.inference.evalsuite.paths,
            constants=eval_cfg.inference.evalsuite.constants,
            gpu_id1=gpu_id1,
            gpu_id2=gpu_id2,
            use_invfold=bool(eval_cfg.inference.evalsuite.use_invfold),
            prefer_generated_fasta=bool(eval_cfg.inference.evalsuite.prefer_generated_fasta),
            seed=int(eval_cfg.inference.evalsuite.seed),
            use_gpu=bool(eval_cfg.inference.use_gpu) and int(eval_cfg.inference.num_gpus) > 0,
        )
        evalsuite.perform_eval(rna_samples_dir, flatten_dir=True)
        metrics_fp = os.path.join(saving_dir, "final_metrics.pt")
        metric_dict = evalsuite.load_from_metric_dict(metrics_fp)
        evalsuite.print_metrics(metric_dict)


if __name__ == "__main__":
    run()
