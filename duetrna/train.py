"""DuetRNA training entrypoint."""

import os
from pathlib import Path
import sys

# Resolve local packages for both direct-file and module execution.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


import hydra
import torch
import wandb
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers.wandb import WandbLogger

from duetrna import training as eu
from duetrna.training import NanGradientCallback
from duetrna.data.dataset import PDBNABaseDataModule
from duetrna.models.flow_module import DuetRNAFlowModule


log = eu.get_pylogger(__name__)
torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


class FinalStepModelCheckpoint(ModelCheckpoint):
    """Write one optimizer-resumable checkpoint when the training budget is met."""

    CHECKPOINT_NAME_LAST = "final-step-{step:08d}"

    def on_train_epoch_end(self, trainer, pl_module):
        # ModelCheckpoint otherwise writes save_last at every epoch, even when
        # every_n_epochs=0. Wait for the configured step or epoch limit.
        pass

    def on_validation_end(self, trainer, pl_module):
        pass

    def on_train_end(self, trainer, pl_module):
        completed_epochs = int(trainer.fit_loop.epoch_progress.current.completed)
        budget_reached = (
            trainer.max_steps > 0 and trainer.global_step >= trainer.max_steps
        ) or (
            trainer.max_epochs > 0 and completed_epochs >= trainer.max_epochs
        )
        if not budget_reached:
            log.warning("Not writing the final snapshot: the training budget was not reached.")
            return
        super().on_train_end(trainer, pl_module)


def _is_external_distributed_child() -> bool:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    return (
        world_size > 1
        and "LOCAL_RANK" in os.environ
        and os.environ.get("DUETRNA_EXTERNAL_TORCHRUN") == "1"
    )


class DuetRNATrainer:
    def __init__(self, *, cfg: DictConfig):
        seed_everything(int(cfg.experiment.seed), workers=True)
        self._cfg = cfg
        self._data_cfg = cfg.data_cfg
        self._exp_cfg = cfg.experiment
        self._model = DuetRNAFlowModule(self._cfg)
        self._datamodule = PDBNABaseDataModule(data_cfg=self._data_cfg)

    def train(self):
        callbacks = []
        trainer_kwargs = OmegaConf.to_container(self._exp_cfg.trainer, resolve=True)

        if self._exp_cfg.debug:
            logger = None
            self._exp_cfg.num_devices = 1
            self._data_cfg.num_workers = 0
        else:
            logger = WandbLogger(**self._exp_cfg.wandb)
            checkpointer_cfg = self._exp_cfg.checkpointer
            snapshot_every_n_steps = int(checkpointer_cfg.step_snapshot_every_n_train_steps)
            snapshot_dirname = str(checkpointer_cfg.step_snapshot_dirname)
            save_final_on_train_end = bool(checkpointer_cfg.save_final_on_train_end)
            final_snapshot_dirname = str(checkpointer_cfg.final_snapshot_dirname)
            ckpt_dir = str(checkpointer_cfg.dirpath)
            os.makedirs(ckpt_dir, exist_ok=True)
            if snapshot_every_n_steps > 0:
                callbacks.append(
                    ModelCheckpoint(
                        dirpath=os.path.join(ckpt_dir, snapshot_dirname),
                        filename="step-{step:08d}",
                        monitor=None,
                        save_top_k=-1,
                        save_last=False,
                        every_n_train_steps=snapshot_every_n_steps,
                        every_n_epochs=None,
                        auto_insert_metric_name=False,
                    )
                )
            if save_final_on_train_end:
                callbacks.append(
                    FinalStepModelCheckpoint(
                        dirpath=os.path.join(ckpt_dir, final_snapshot_dirname),
                        monitor=None,
                        save_top_k=0,
                        save_last=True,
                        save_on_exception=False,
                        every_n_epochs=0,
                        every_n_train_steps=None,
                        save_on_train_epoch_end=True,
                        auto_insert_metric_name=False,
                    )
                )
            callbacks.append(NanGradientCallback())
            if int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))) == 0:
                cfg_path = os.path.join(ckpt_dir, "config.yaml")
                tmp_path = f"{cfg_path}.tmp.{os.getpid()}"
                try:
                    with open(tmp_path, "w", encoding="utf-8") as handle:
                        OmegaConf.save(config=self._cfg, f=handle)
                    os.replace(tmp_path, cfg_path)
                finally:
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)
            cfg_dict = OmegaConf.to_container(self._cfg, resolve=True)
            flat_cfg = dict(eu.flatten_dict(cfg_dict))
            if isinstance(logger.experiment.config, wandb.sdk.wandb_config.Config):
                logger.experiment.config.update(flat_cfg)

        accelerator = str(self._exp_cfg.trainer.accelerator).lower()
        requested_devices = int(self._exp_cfg.num_devices)
        if accelerator == "cpu":
            devices = requested_devices
            trainer_kwargs["strategy"] = "auto"
        else:
            if _is_external_distributed_child() and requested_devices > 1:
                devices = 1
            else:
                visible_devices = torch.cuda.device_count()
                if requested_devices < 1 or requested_devices > visible_devices:
                    raise ValueError(
                        f"Requested {requested_devices} GPU(s), but only {visible_devices} "
                        "CUDA device(s) are visible. Set experiment.num_devices accordingly."
                    )
                # Lightning accepts a count of logical CUDA devices. Physical IDs
                # from nvidia-smi are wrong when CUDA_VISIBLE_DEVICES remaps them.
                devices = requested_devices
                if requested_devices == 1:
                    trainer_kwargs["strategy"] = "auto"

        trainer = Trainer(
            **trainer_kwargs,
            callbacks=callbacks,
            logger=logger,
            use_distributed_sampler=False,
            enable_progress_bar=True,
            enable_model_summary=True,
            devices=devices,
        )
        trainer.fit(
            model=self._model,
            datamodule=self._datamodule,
            ckpt_path=self._exp_cfg.warm_start,
        )


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    trainer = DuetRNATrainer(cfg=cfg)
    trainer.train()


if __name__ == "__main__":
    main()
