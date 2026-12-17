from __future__ import annotations

from functools import lru_cache
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import wandb
from omegaconf import OmegaConf
from pytorch_lightning import LightningModule
from pytorch_lightning.loggers import WandbLogger

from duetrna.chemistry.residues import (
    AATYPE4_TO_RESTYPE,
    COMMON_ATOM_ORDER,
    GLYCOSIDIC_ATOM_INDEX,
    aatype4_to_sequence,
    compact_atom_index,
    is_purine,
)
from duetrna.data.io import sample_output_paths, write_atom23_to_pdb
from duetrna.geometry import so3 as so3_utils
from duetrna.geometry.coordinates import to_numpy
from duetrna.interpolant import DuetRNAInterpolant, _derive_rel_from_absolute
from duetrna.models.flow_model import DuetRNAFlowModel
from duetrna.models.metrics import (
    ResidueRMSDMean,
    calc_rna_c4_c4_metrics,
    chi_angle_loss,
    compute_rmsd,
    inter_residue_clash_loss,
)
from duetrna.models.reconstruction import (
    base_atom_class_mask,
    reconstruct_atom23,
    reconstruct_sequence_weighted_base_atoms,
)

O3_INDEX = COMMON_ATOM_ORDER["O3'"]
P_INDEX = COMMON_ATOM_ORDER["P"]
C1_INDEX = COMMON_ATOM_ORDER["C1'"]
C4_INDEX = COMMON_ATOM_ORDER["C4'"]


@torch.inference_mode(False)
@lru_cache(maxsize=4)
def _atom_loss_profile_table_cpu(profile_key: str) -> torch.Tensor:
    num_classes = len(AATYPE4_TO_RESTYPE)
    if profile_key == "full23":
        return torch.ones(num_classes, 23, dtype=torch.float32)
    if profile_key == "backbone_base_plane":
        table = torch.zeros(num_classes, 23, dtype=torch.float32)
        common_indices = [
            COMMON_ATOM_ORDER["C3'"],
            COMMON_ATOM_ORDER["C4'"],
            COMMON_ATOM_ORDER["O4'"],
            COMMON_ATOM_ORDER["C1'"],
            COMMON_ATOM_ORDER["C5'"],
            COMMON_ATOM_ORDER["O3'"],
            COMMON_ATOM_ORDER["P"],
            COMMON_ATOM_ORDER["OP1"],
            COMMON_ATOM_ORDER["OP2"],
            GLYCOSIDIC_ATOM_INDEX,
        ]
        for class_idx, restype in AATYPE4_TO_RESTYPE.items():
            base_plane_atoms = ("C4", "C8") if is_purine(restype) else ("C4", "C2")
            indices = common_indices + [compact_atom_index(restype, name) for name in base_plane_atoms]
            table[int(class_idx), indices] = 1.0
        return table
    raise ValueError(
        f"Unsupported DuetRNA atom_loss_profile `{profile_key}`. "
        "Expected `backbone_base_plane` or `full23`."
    )


def _atom_loss_profile_mask(aatype4: torch.Tensor, profile: str, *, dtype: torch.dtype) -> torch.Tensor:
    """Select supervised atoms for the all-atom reconstruction objective."""
    table = _atom_loss_profile_table_cpu(str(profile).lower()).to(device=aatype4.device, dtype=dtype)
    return table.index_select(0, aatype4.long().reshape(-1)).reshape(*aatype4.shape, 23)


def _base_geometry_index_lookup() -> tuple[torch.Tensor, torch.Tensor]:
    glycosidic = torch.zeros(len(AATYPE4_TO_RESTYPE), dtype=torch.long)
    plane = torch.zeros(len(AATYPE4_TO_RESTYPE), 2, dtype=torch.long)
    for aatype, restype in AATYPE4_TO_RESTYPE.items():
        if is_purine(restype):
            anchor_name, plane_names = "N9", ("C4", "C8")
        else:
            anchor_name, plane_names = "N1", ("C4", "C2")
        glycosidic[int(aatype)] = compact_atom_index(restype, anchor_name)
        plane[int(aatype), 0] = compact_atom_index(restype, plane_names[0])
        plane[int(aatype), 1] = compact_atom_index(restype, plane_names[1])
    return glycosidic, plane


BASE_GLYCOSIDIC_INDEX_LOOKUP, BASE_PLANE_INDEX_LOOKUP = _base_geometry_index_lookup()


def _gather_atom_coords(atom23: torch.Tensor, atom_indices: torch.Tensor) -> torch.Tensor:
    gather_indices = atom_indices[..., None, None].expand(*atom_indices.shape, 1, 3)
    return torch.gather(atom23, dim=2, index=gather_indices).squeeze(2)


def _gather_atom_mask(atom23_mask: torch.Tensor, atom_indices: torch.Tensor) -> torch.Tensor:
    return torch.gather(atom23_mask, dim=2, index=atom_indices[..., None]).squeeze(2)


def _scatter_sample_losses(reference: torch.Tensor, active_idx: torch.Tensor, active_values: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(reference)
    out.index_copy_(0, active_idx, active_values)
    return out


def _runtime_step_seed(
    base_seed: int,
    global_rank: int,
    global_step: int,
    microbatch_index: int = 0,
) -> int:
    """Derive the training seed from the rank, optimizer step, and microbatch."""
    return (
        int(base_seed)
        + 1_000_003 * int(global_rank)
        + 10_000_019 * int(global_step)
        + 1_000_000_007 * int(microbatch_index)
    ) % (2**31 - 1)


def _shared_step_uniform(
    base_seed: int,
    global_step: int,
    stream: int = 0,
    *,
    microbatch_index: int = 0,
) -> float:
    """Return a deterministic rank-independent uniform value without GPU sync."""
    mask = (1 << 64) - 1
    value = (
        (int(base_seed) & mask)
        ^ (((int(global_step) + 1) * 0x9E3779B97F4A7C15) & mask)
        ^ (((int(stream) + 1) * 0xD1B54A32D192ED03) & mask)
    )
    if microbatch_index:
        value ^= ((int(microbatch_index) * 0x94D049BB133111EB) & mask)
    value = (value + 0x9E3779B97F4A7C15) & mask
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    value ^= value >> 31
    return float(value >> 11) * (1.0 / (1 << 53))


def _shared_step_bernoulli(
    base_seed: int,
    global_step: int,
    probability: float,
    *,
    stream: int = 0,
    microbatch_index: int = 0,
) -> bool:
    """Make one reproducible Bernoulli decision shared by every DDP rank."""
    probability = float(probability)
    if probability <= 0.0:
        return False
    if probability >= 1.0:
        return True
    return (
        _shared_step_uniform(
            base_seed,
            global_step,
            stream,
            microbatch_index=microbatch_index,
        )
        < probability
    )


def _inference_sample_seed(base_seed: int, sample_length: int, sample_id: int) -> int:
    """Return a deterministic per-sample seed independent of DDP assignment."""
    return (
        int(base_seed)
        + 1_000_003 * int(sample_length)
        + int(sample_id)
    ) % (2**31 - 1)


def _seed_runtime_rng(seed: int) -> None:
    """Seed both translation draws and the SciPy rotation prior."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2**32))


class DuetRNAFlowModule(LightningModule):
    """Coordinate model losses, EMA, and the Lightning training lifecycle."""

    def __init__(self, cfg, *, model=None):
        super().__init__()
        self._exp_cfg = cfg.experiment
        self._model_cfg = cfg.model
        self._interpolant_cfg = cfg.interpolant
        self.model = model if model is not None else DuetRNAFlowModel(cfg.model)
        if not self._chi_enabled():
            self.model.chi_head.requires_grad_(False)
        self.interpolant = DuetRNAInterpolant(cfg.interpolant)
        self._sample_write_dir = self._exp_cfg.checkpointer.dirpath
        os.makedirs(self._sample_write_dir, exist_ok=True)
        self.validation_epoch_metrics = []
        self.validation_epoch_samples = []
        ema_cfg = self._exp_cfg.ema
        self._ema_enabled = bool(ema_cfg.enable)
        self._ema_decay = float(ema_cfg.decay)
        self._ema_warmup_steps = int(ema_cfg.warmup_steps)
        self._ema_state: dict[str, torch.Tensor] = {}
        self._ema_backup: dict[str, torch.Tensor] | None = None
        self._ema_num_updates = 0
        self._train_atom23_rmsd = ResidueRMSDMean()
        self._valid_atom23_rmsd = ResidueRMSDMean()
        self._infer_cfg = None
        self._samples_cfg = None
        self._output_dir = None

    def configure_inference(self, infer_cfg, output_dir: str) -> None:
        self._infer_cfg = infer_cfg
        self._samples_cfg = infer_cfg.samples
        self._output_dir = output_dir

    def _chi_enabled(self) -> bool:
        training_cfg = self._exp_cfg.training
        return bool(training_cfg.enable_chi_loss and float(training_cfg.chi_loss_weight) > 0.0)

    def on_train_start(self):
        self._epoch_start_time = time.time()
        self._validation_start_time = None
        if self._ema_enabled:
            self._ensure_ema_state()

    def on_train_epoch_end(self):
        epoch_time = (time.time() - self._epoch_start_time) / 60.0
        trainer = getattr(self, "_trainer", None)
        sync_dist = trainer is not None and trainer.world_size > 1
        self.log("train/epoch_time_minutes", epoch_time, on_step=False, on_epoch=True, prog_bar=False, sync_dist=sync_dist)
        if trainer is not None and trainer.num_training_batches is not None:
            self.log("train/epoch_num_batches", float(trainer.num_training_batches), on_step=False, on_epoch=True, prog_bar=False)
        self._epoch_start_time = time.time()

    def on_validation_epoch_start(self):
        self._validation_start_time = time.time()
        self._swap_to_ema_weights()

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        # Update EMA only after an optimizer step, including under AMP.
        trainer = getattr(self, "_trainer", None)
        scaler = getattr(getattr(trainer, "precision_plugin", None), "scaler", None)
        scale_before = None if scaler is None else scaler.get_scale()
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)
        if scaler is None or scaler.get_scale() >= scale_before:
            self._update_ema()

    def _ema_parameters(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and torch.is_floating_point(param):
                yield name, param

    def _validate_ema_keys(self, mapping: dict[str, torch.Tensor], label: str) -> None:
        expected = {name for name, _ in self._ema_parameters()}
        actual = set(mapping.keys())
        if actual != expected:
            missing = sorted(expected - actual)
            unexpected = sorted(actual - expected)
            raise ValueError(f"{label} parameter mismatch: missing={missing}, unexpected={unexpected}")

    def _ensure_ema_state(self):
        if self._ema_state:
            self._validate_ema_keys(self._ema_state, "EMA state")
            for name, param in self._ema_parameters():
                self._ema_state[name] = self._ema_state[name].to(device=param.device, dtype=param.dtype)
            return
        self._ema_state = {
            name: param.detach().clone()
            for name, param in self._ema_parameters()
        }

    def _current_ema_decay(self) -> float:
        if self._ema_warmup_steps <= 0:
            return self._ema_decay
        ramp = min(1.0, float(max(self._ema_num_updates, 1)) / float(self._ema_warmup_steps))
        return self._ema_decay * ramp

    def _update_ema(self):
        if not self._ema_enabled or not self.training:
            return
        self._ensure_ema_state()
        decay = self._current_ema_decay()
        with torch.no_grad():
            for name, param in self._ema_parameters():
                ema_param = self._ema_state[name].to(device=param.device, dtype=param.dtype)
                ema_param.mul_(decay).add_(param.detach(), alpha=1.0 - decay)
                self._ema_state[name] = ema_param
        self._ema_num_updates += 1

    def _swap_to_ema_weights(self):
        if not self._ema_enabled or not self._ema_state or self._ema_backup is not None:
            return
        self._validate_ema_keys(self._ema_state, "EMA state")
        self._ema_backup = {}
        with torch.no_grad():
            for name, param in self._ema_parameters():
                self._ema_backup[name] = param.detach().clone()
                param.copy_(self._ema_state[name].to(device=param.device, dtype=param.dtype))

    def _restore_training_weights(self):
        if self._ema_backup is None:
            return
        self._validate_ema_keys(self._ema_backup, "EMA backup")
        with torch.no_grad():
            for name, param in self._ema_parameters():
                param.copy_(self._ema_backup[name].to(device=param.device, dtype=param.dtype))
        self._ema_backup = None

    def on_save_checkpoint(self, checkpoint):
        if self._ema_enabled and self._ema_state:
            checkpoint["ema_state_dict"] = {
                name: value.detach().cpu()
                for name, value in self._ema_state.items()
            }
            checkpoint["ema_num_updates"] = int(self._ema_num_updates)

    def on_load_checkpoint(self, checkpoint):
        ema_state = checkpoint.get("ema_state_dict")
        if ema_state:
            self._ema_state = {
                name: value.detach().clone()
                for name, value in ema_state.items()
            }
            self._ema_num_updates = int(checkpoint.get("ema_num_updates", 0))

    def _frame_losses(self, noisy_batch, pred_trans, pred_rotmats, gt_trans, gt_rotmats, trans_key_prefix: str):
        training_cfg = self._exp_cfg.training
        loss_mask = noisy_batch["res_mask"]
        t = noisy_batch["t"]
        norm_scale = 1 - torch.min(t[..., None], torch.tensor(training_cfg.t_normalize_clip, device=t.device))
        rotmats_t = noisy_batch[f"{trans_key_prefix}_rotmats_t"]
        gt_rot_vf = so3_utils.calc_rot_vf(rotmats_t, gt_rotmats.type(torch.float32))
        pred_rot_vf = so3_utils.calc_rot_vf(rotmats_t, pred_rotmats)

        trans_weight = float(training_cfg.translation_loss_weight)
        rot_weight = float(training_cfg.rotation_loss_weights)

        trans_error = (gt_trans - pred_trans) / norm_scale * training_cfg.trans_scale
        trans_loss = trans_weight * torch.sum(
            trans_error**2 * loss_mask[..., None],
            dim=(-1, -2),
        ) / (torch.sum(loss_mask, dim=-1) * 3).clamp(min=1.0)
        rot_error = (gt_rot_vf - pred_rot_vf) / norm_scale
        rot_loss = rot_weight * torch.sum(
            rot_error**2 * loss_mask[..., None],
            dim=(-1, -2),
        ) / (torch.sum(loss_mask, dim=-1) * 3).clamp(min=1.0)
        return trans_loss, rot_loss

    def _rel_terminal_losses(self, pred_rel_trans, pred_rel_rotmats, gt_rel_trans, gt_rel_rotmats, loss_mask):
        training_cfg = self._exp_cfg.training
        trans_weight = float(training_cfg.rel_translation_loss_weight)
        rot_weight = float(training_cfg.rel_rotation_loss_weight)

        rel_trans_error = (pred_rel_trans - gt_rel_trans) * training_cfg.trans_scale
        rel_trans_loss = trans_weight * torch.sum(
            rel_trans_error**2 * loss_mask[..., None],
            dim=(-1, -2),
        ) / (torch.sum(loss_mask, dim=-1) * 3).clamp(min=1.0)

        rel_rot_error = so3_utils.calc_rot_vf(pred_rel_rotmats, gt_rel_rotmats.type(torch.float32))
        rel_rot_loss = rot_weight * torch.sum(
            rel_rot_error**2 * loss_mask[..., None],
            dim=(-1, -2),
        ) / (torch.sum(loss_mask, dim=-1) * 3).clamp(min=1.0)
        return rel_trans_loss, rel_rot_loss

    def _chain_loss(self, pred_atom23, gt_atom23, atom23_mask, loss_mask):
        edge_mask = (
            atom23_mask[:, :-1, O3_INDEX]
            * atom23_mask[:, 1:, P_INDEX]
            * loss_mask[:, :-1]
            * loss_mask[:, 1:]
        )
        pred_dist = torch.linalg.norm(
            pred_atom23[:, :-1, O3_INDEX] - pred_atom23[:, 1:, P_INDEX],
            dim=-1,
        )
        gt_dist = torch.linalg.norm(
            gt_atom23[:, :-1, O3_INDEX] - gt_atom23[:, 1:, P_INDEX],
            dim=-1,
        )
        return torch.sum(((pred_dist - gt_dist) ** 2) * edge_mask, dim=-1) / edge_mask.sum(dim=-1).clamp(min=1.0)

    def _local_geometry_losses(self, pred_atom23, gt_atom23, atom23_mask, loss_mask, aatype4):
        glyco_lookup = BASE_GLYCOSIDIC_INDEX_LOOKUP.to(device=aatype4.device)
        plane_lookup = BASE_PLANE_INDEX_LOOKUP.to(device=aatype4.device)
        glyco_idx = glyco_lookup.index_select(0, aatype4.long().reshape(-1)).reshape(*aatype4.shape)
        plane_idx = plane_lookup.index_select(0, aatype4.long().reshape(-1)).reshape(*aatype4.shape, 2)
        plane_idx_0 = plane_idx[..., 0]
        plane_idx_1 = plane_idx[..., 1]

        pred_c1 = pred_atom23[:, :, C1_INDEX]
        gt_c1 = gt_atom23[:, :, C1_INDEX]
        pred_n = _gather_atom_coords(pred_atom23, glyco_idx)
        gt_n = _gather_atom_coords(gt_atom23, glyco_idx)
        pred_plane_0 = _gather_atom_coords(pred_atom23, plane_idx_0)
        pred_plane_1 = _gather_atom_coords(pred_atom23, plane_idx_1)
        gt_plane_0 = _gather_atom_coords(gt_atom23, plane_idx_0)
        gt_plane_1 = _gather_atom_coords(gt_atom23, plane_idx_1)

        c1_mask = atom23_mask[:, :, C1_INDEX]
        glyco_mask = _gather_atom_mask(atom23_mask, glyco_idx)
        plane_mask_0 = _gather_atom_mask(atom23_mask, plane_idx_0)
        plane_mask_1 = _gather_atom_mask(atom23_mask, plane_idx_1)
        anchor_mask = loss_mask * c1_mask * glyco_mask
        plane_mask = anchor_mask * plane_mask_0 * plane_mask_1

        pred_c1_to_n = pred_n - pred_c1
        gt_c1_to_n = gt_n - gt_c1
        anchor_vector_sq = torch.sum((pred_c1_to_n - gt_c1_to_n) ** 2, dim=-1)
        pred_glyco_dist = torch.linalg.norm(pred_c1_to_n, dim=-1)
        gt_glyco_dist = torch.linalg.norm(gt_c1_to_n, dim=-1)
        glyco_distance_sq = (pred_glyco_dist - gt_glyco_dist) ** 2

        pred_n_to_plane_0 = pred_plane_0 - pred_n
        pred_n_to_plane_1 = pred_plane_1 - pred_n
        gt_n_to_plane_0 = gt_plane_0 - gt_n
        gt_n_to_plane_1 = gt_plane_1 - gt_n
        base_shape_sq = 0.5 * (
            torch.sum((pred_n_to_plane_0 - gt_n_to_plane_0) ** 2, dim=-1)
            + torch.sum((pred_n_to_plane_1 - gt_n_to_plane_1) ** 2, dim=-1)
        )

        anchor_denom = anchor_mask.sum(dim=-1).clamp(min=1.0)
        plane_denom = plane_mask.sum(dim=-1).clamp(min=1.0)
        return {
            "local_geometry_anchor_vector_loss": torch.sum(anchor_vector_sq * anchor_mask, dim=-1) / anchor_denom,
            "local_geometry_glycosidic_distance_loss": torch.sum(glyco_distance_sq * anchor_mask, dim=-1) / anchor_denom,
            "local_geometry_base_shape_loss": torch.sum(base_shape_sq * plane_mask, dim=-1) / plane_denom,
        }

    def _require_finite(self, name: str, value: torch.Tensor) -> torch.Tensor:
        if torch.isfinite(value).all():
            return value
        bad_entries = torch.nonzero(~torch.isfinite(value), as_tuple=False)[:10].tolist()
        raise FloatingPointError(f"DuetRNA produced non-finite `{name}` at entries {bad_entries}.")

    def _log_atom23_rmsd(self, batch_losses: dict[str, torch.Tensor], *, stage: str) -> None:
        """Log residue-weighted atom23 RMSD."""
        is_training = stage == "train"
        metric_attribute = "_train_atom23_rmsd" if is_training else "_valid_atom23_rmsd"
        metric = getattr(self, metric_attribute)
        rmsd, valid = batch_losses["atom23_rmsd"], batch_losses["atom23_rmsd_mask"]
        if is_training:
            metric(rmsd, valid)
        else:
            metric.update(rmsd, valid)
        self.log(
            f"{stage}/atom23_rmsd", metric, on_step=is_training, on_epoch=True,
            prog_bar=False, metric_attribute=metric_attribute,
        )
        count = valid.sum().to(dtype=torch.float64)
        if is_training:
            self.log(
                "train/atom23_rmsd_count_step", count, on_step=True, on_epoch=False,
                prog_bar=False, sync_dist=False,
            )
        trainer = getattr(self, "_trainer", None)
        self.log(
            f"{stage}/atom23_rmsd_count" + ("_epoch" if is_training else ""),
            count, on_step=False, on_epoch=True, prog_bar=False, reduce_fx="sum",
            sync_dist=trainer is not None and trainer.world_size > 1,
        )

    def model_step(self, noisy_batch):
        """Compute training losses from frames, atom23 and sequence targets."""
        training_cfg = self._exp_cfg.training
        loss_mask = noisy_batch["res_mask"]
        valid_counts = torch.sum(loss_mask, dim=-1)
        if torch.any(valid_counts <= 0):
            bad_batch = torch.nonzero(valid_counts <= 0, as_tuple=False).flatten().tolist()
            raise ValueError(
                f"DuetRNA batch contains samples with zero valid residues at indices {bad_batch}."
            )
        aatype4 = noisy_batch["aatype4"]
        atom23_gt = noisy_batch["atom23_gt_positions"]
        atom23_mask = noisy_batch["atom23_gt_mask"]
        num_batch, num_res = loss_mask.shape

        gt_base_trans = noisy_batch["base_trans_1"]
        gt_base_rotmats = noisy_batch["base_rotmats_1"]
        gt_sugar_trans = noisy_batch["sugar_trans_1"]
        gt_sugar_rotmats = noisy_batch["sugar_rotmats_1"]
        gt_rel_trans = noisy_batch["rel_trans_1"]
        gt_rel_rotmats = noisy_batch["rel_rotmats_1"]
        gt_torsions = noisy_batch["torsion_angles_sin_cos"][:, :, :8, :].reshape(num_batch, num_res, 16)
        gt_chi = noisy_batch["torsion_angles_sin_cos"][:, :, 9, :]
        torsion_mask = noisy_batch["torsion_angles_mask"]

        model_output = self.model(noisy_batch)
        pred_base_trans = model_output["pred_base_trans"]
        pred_base_rotmats = model_output["pred_base_rotmats"]
        pred_sugar_trans = model_output["pred_sugar_trans"]
        pred_sugar_rotmats = model_output["pred_sugar_rotmats"]
        pred_rel_trans = model_output["pred_rel_trans"]
        pred_rel_rotmats = model_output["pred_rel_rotmats"]
        pred_torsions = model_output["pred_torsions"].reshape(num_batch, num_res, 16)
        pred_base_logits = model_output["pred_base_logits"]
        pred_chi = model_output["pred_chi"]

        atom_weight = float(training_cfg.atom_loss_weight)
        sequence_base_weight = float(training_cfg.sequence_base_loss_weight)
        chain_weight = float(training_cfg.chain_loss_weight)
        chi_weight = float(training_cfg.chi_loss_weight)
        clash_weight = float(training_cfg.clash_loss_weight)
        local_geometry_weight = float(training_cfg.local_geometry_loss_weight)
        local_geometry_anchor_weight = float(training_cfg.local_geometry_anchor_weight)
        local_geometry_distance_weight = float(training_cfg.local_geometry_glycosidic_distance_weight)
        local_geometry_base_shape_weight = float(training_cfg.local_geometry_base_shape_weight)
        clash_normalization = str(training_cfg.clash_loss_normalization)
        clash_exclude_neighbor_residues = int(training_cfg.clash_exclude_neighbor_residues)
        chi_enabled = self._chi_enabled()
        clash_enabled = bool(training_cfg.enable_clash_loss and clash_weight > 0.0)
        local_geometry_enabled = bool(training_cfg.enable_local_geometry_loss and local_geometry_weight > 0.0)

        base_trans_loss, base_rot_loss = self._frame_losses(
            noisy_batch, pred_base_trans, pred_base_rotmats, gt_base_trans, gt_base_rotmats, "base",
        )
        sugar_trans_loss, sugar_rot_loss = self._frame_losses(
            noisy_batch, pred_sugar_trans, pred_sugar_rotmats, gt_sugar_trans, gt_sugar_rotmats, "sugar",
        )
        rel_terminal_trans_loss, rel_terminal_rot_loss = self._rel_terminal_losses(
            pred_rel_trans, pred_rel_rotmats, gt_rel_trans, gt_rel_rotmats, loss_mask,
        )
        base_trans_loss = self._require_finite("base_trans_loss", base_trans_loss)
        base_rot_loss = self._require_finite("base_rot_loss", base_rot_loss)
        rel_terminal_trans_loss = self._require_finite("rel_terminal_trans_loss", rel_terminal_trans_loss)
        rel_terminal_rot_loss = self._require_finite("rel_terminal_rot_loss", rel_terminal_rot_loss)
        sugar_trans_loss = self._require_finite("sugar_trans_loss", sugar_trans_loss)
        sugar_rot_loss = self._require_finite("sugar_rot_loss", sugar_rot_loss)

        flat_logits = pred_base_logits.reshape(num_batch * num_res, 4)
        flat_targets = aatype4.reshape(num_batch * num_res)
        base_ce = F.cross_entropy(flat_logits, flat_targets, reduction="none").reshape(num_batch, num_res)
        base_ce_loss = float(training_cfg.base_ce_loss_weight) * torch.sum(
            base_ce * loss_mask, dim=-1
        ) / torch.sum(loss_mask, dim=-1).clamp(min=1.0)
        base_ce_loss = self._require_finite("base_ce_loss", base_ce_loss)

        aux_active = noisy_batch["t"][:, 0] > training_cfg.aux_loss_t_pass
        active_idx = torch.nonzero(aux_active, as_tuple=False).flatten()
        active_fraction = aux_active.float()

        torsion_loss = torch.zeros_like(base_ce_loss)
        atom_loss = torch.zeros_like(base_ce_loss)
        sequence_base_loss = torch.zeros_like(base_ce_loss)
        chain_loss = torch.zeros_like(base_ce_loss)
        chi_loss = torch.zeros_like(base_ce_loss)
        clash_loss = torch.zeros_like(base_ce_loss)
        local_geometry_loss = torch.zeros_like(base_ce_loss)
        local_geometry_anchor_vector_loss = torch.zeros_like(base_ce_loss)
        local_geometry_glycosidic_distance_loss = torch.zeros_like(base_ce_loss)
        local_geometry_base_shape_loss = torch.zeros_like(base_ce_loss)
        atom_rmsd = torch.zeros_like(loss_mask, dtype=base_ce_loss.dtype)

        if active_idx.numel() > 0:
            active_loss_mask = loss_mask.index_select(0, active_idx)
            active_aatype4 = aatype4.index_select(0, active_idx)
            active_atom23_gt = atom23_gt.index_select(0, active_idx)
            active_atom23_mask = atom23_mask.index_select(0, active_idx)

            pred_torsions_view = pred_torsions.index_select(0, active_idx).reshape(active_idx.numel(), num_res, 8, 2)
            gt_torsions_view = gt_torsions.index_select(0, active_idx).reshape(active_idx.numel(), num_res, 8, 2)
            active_torsion_mask = torsion_mask.index_select(0, active_idx)[:, :, :8] * active_loss_mask[..., None]
            valid_angles = active_torsion_mask > 0
            # Undefined targets may contain non-finite placeholders; select before arithmetic.
            pred_torsions_view = torch.where(valid_angles[..., None], pred_torsions_view, 0.0)
            gt_torsions_view = torch.where(valid_angles[..., None], gt_torsions_view, 0.0)
            active_torsion_loss = float(training_cfg.tors_loss_scale) * torch.sum(
                torch.sum((pred_torsions_view - gt_torsions_view) ** 2, dim=-1) * active_torsion_mask,
                dim=(-1, -2),
            ) / active_torsion_mask.sum(dim=(-1, -2)).clamp(min=1.0)
            torsion_loss = self._require_finite(
                "torsion_loss", _scatter_sample_losses(torsion_loss, active_idx, active_torsion_loss)
            )

            pred_atom23_active = reconstruct_atom23(
                pred_base_trans.index_select(0, active_idx),
                pred_base_rotmats.index_select(0, active_idx),
                pred_sugar_trans.index_select(0, active_idx),
                pred_sugar_rotmats.index_select(0, active_idx),
                pred_torsions.index_select(0, active_idx),
                noisy_batch["is_na_residue_mask"].bool().index_select(0, active_idx),
                active_aatype4,
            )
            pred_atom23_active = self._require_finite("pred_atom23", pred_atom23_active)
            atom_profile = _atom_loss_profile_mask(
                active_aatype4,
                training_cfg.atom_loss_profile,
                dtype=active_atom23_mask.dtype,
            )
            atom_loss_mask = active_atom23_mask * active_loss_mask[..., None] * atom_profile
            active_atom_loss = atom_weight * torch.sum(
                ((pred_atom23_active - active_atom23_gt) ** 2) * atom_loss_mask[..., None],
                dim=(-1, -2, -3),
            ) / atom_loss_mask.sum(dim=(-1, -2)).clamp(min=1.0)
            atom_loss = self._require_finite(
                "atom_loss", _scatter_sample_losses(atom_loss, active_idx, active_atom_loss)
            )
            active_atom_rmsd = compute_rmsd(
                pred_atom23_active, active_atom23_gt,
                mask=active_atom23_mask * active_loss_mask[..., None],
            )
            atom_rmsd = self._require_finite(
                "atom23_rmsd", _scatter_sample_losses(atom_rmsd, active_idx, active_atom_rmsd)
            )

            if sequence_base_weight > 0.0:
                active_base_probs = F.softmax(pred_base_logits.index_select(0, active_idx), dim=-1)
                pred_sequence_base_atoms = reconstruct_sequence_weighted_base_atoms(
                    pred_base_trans.index_select(0, active_idx),
                    pred_base_rotmats.index_select(0, active_idx),
                    active_base_probs,
                )
                target_base_atom_mask = base_atom_class_mask(active_atom23_gt.device)
                target_base_atom_mask = target_base_atom_mask.index_select(
                    0, active_aatype4.long().reshape(-1),
                ).reshape(active_idx.numel(), num_res, 23)
                sequence_base_atom_mask = (
                    active_atom23_mask * active_loss_mask[..., None] * target_base_atom_mask.to(active_atom23_mask.dtype)
                )
                active_sequence_base_loss = sequence_base_weight * torch.sum(
                    ((pred_sequence_base_atoms - active_atom23_gt) ** 2) * sequence_base_atom_mask[..., None],
                    dim=(-1, -2, -3),
                ) / sequence_base_atom_mask.sum(dim=(-1, -2)).clamp(min=1.0)
                sequence_base_loss = self._require_finite(
                    "sequence_base_loss",
                    _scatter_sample_losses(sequence_base_loss, active_idx, active_sequence_base_loss),
                )

            if chi_enabled:
                active_chi_loss = chi_weight * chi_angle_loss(
                    pred_chi.index_select(0, active_idx),
                    gt_chi.index_select(0, active_idx),
                    active_loss_mask * torsion_mask.index_select(0, active_idx)[..., 9],
                )
                chi_loss = self._require_finite(
                    "chi_loss", _scatter_sample_losses(chi_loss, active_idx, active_chi_loss)
                )

            active_chain_loss = chain_weight * self._chain_loss(
                pred_atom23_active, active_atom23_gt, active_atom23_mask, active_loss_mask,
            )
            chain_loss = self._require_finite(
                "chain_loss", _scatter_sample_losses(chain_loss, active_idx, active_chain_loss)
            )

            if local_geometry_enabled:
                active_local_geometry_losses = self._local_geometry_losses(
                    pred_atom23_active, active_atom23_gt, active_atom23_mask, active_loss_mask, active_aatype4,
                )
                active_anchor_vector_loss = active_local_geometry_losses["local_geometry_anchor_vector_loss"]
                active_glycosidic_distance_loss = active_local_geometry_losses["local_geometry_glycosidic_distance_loss"]
                active_base_shape_loss = active_local_geometry_losses["local_geometry_base_shape_loss"]
                active_local_geometry_loss = local_geometry_weight * (
                    local_geometry_anchor_weight * active_anchor_vector_loss
                    + local_geometry_distance_weight * active_glycosidic_distance_loss
                    + local_geometry_base_shape_weight * active_base_shape_loss
                )
                local_geometry_anchor_vector_loss = self._require_finite(
                    "local_geometry_anchor_vector_loss",
                    _scatter_sample_losses(local_geometry_anchor_vector_loss, active_idx, active_anchor_vector_loss),
                )
                local_geometry_glycosidic_distance_loss = self._require_finite(
                    "local_geometry_glycosidic_distance_loss",
                    _scatter_sample_losses(local_geometry_glycosidic_distance_loss, active_idx, active_glycosidic_distance_loss),
                )
                local_geometry_base_shape_loss = self._require_finite(
                    "local_geometry_base_shape_loss",
                    _scatter_sample_losses(local_geometry_base_shape_loss, active_idx, active_base_shape_loss),
                )
                local_geometry_loss = self._require_finite(
                    "local_geometry_loss",
                    _scatter_sample_losses(local_geometry_loss, active_idx, active_local_geometry_loss),
                )

            if clash_enabled:
                active_clash_loss = clash_weight * inter_residue_clash_loss(
                    pred_atom23_active,
                    active_atom23_mask,
                    active_loss_mask,
                    o3_index=O3_INDEX,
                    p_index=P_INDEX,
                    normalization=clash_normalization,
                    exclude_neighbor_residues=clash_exclude_neighbor_residues,
                )
                clash_loss = self._require_finite(
                    "clash_loss", _scatter_sample_losses(clash_loss, active_idx, active_clash_loss)
                )

        # Keep heads in DDP's autograd graph when no sample in this rank passes aux_loss_t_pass.
        torsion_loss = torsion_loss + 0.0 * pred_torsions[:, 0, 0]
        if chi_enabled:
            chi_loss = chi_loss + 0.0 * pred_chi[:, 0, 0]

        base_frame_loss = base_trans_loss + base_rot_loss
        rel_terminal_loss = rel_terminal_trans_loss + rel_terminal_rot_loss
        sugar_frame_loss = sugar_trans_loss + sugar_rot_loss
        total_loss = (
            base_frame_loss
            + rel_terminal_loss
            + sugar_frame_loss
            + base_ce_loss
            + sequence_base_loss
            + torsion_loss
            + atom_loss
            + chain_loss
        )
        if chi_enabled:
            total_loss = total_loss + chi_loss
        if clash_enabled:
            total_loss = total_loss + clash_loss
        if local_geometry_enabled:
            total_loss = total_loss + local_geometry_loss
        total_loss = self._require_finite("total_loss", total_loss)

        pred_base_label = torch.argmax(pred_base_logits, dim=-1)
        base_accuracy = torch.sum((pred_base_label == aatype4).float() * loss_mask, dim=-1) / torch.sum(loss_mask, dim=-1).clamp(min=1.0)

        out = {
            "base_trans_loss": base_trans_loss,
            "base_rot_loss": base_rot_loss,
            "base_frame_loss": base_frame_loss,
            "rel_terminal_trans_loss": rel_terminal_trans_loss,
            "rel_terminal_rot_loss": rel_terminal_rot_loss,
            "rel_terminal_loss": rel_terminal_loss,
            "sugar_trans_loss": sugar_trans_loss,
            "sugar_rot_loss": sugar_rot_loss,
            "sugar_frame_loss": sugar_frame_loss,
            "torsion_loss": torsion_loss,
            "base_ce_loss": base_ce_loss,
            "sequence_base_loss": sequence_base_loss,
            "atom_loss": atom_loss,
            "chain_loss": chain_loss,
            "atom23_rmsd": atom_rmsd,
            "atom23_rmsd_mask": aux_active[:, None] & loss_mask.bool() & atom23_mask.bool().any(dim=-1),
            "base_accuracy": base_accuracy,
            "aux_active_fraction": active_fraction,
            "total_loss": total_loss,
        }
        if chi_enabled:
            out["chi_loss"] = chi_loss
        if clash_enabled:
            out["clash_loss"] = clash_loss
        if local_geometry_enabled:
            out["local_geometry_loss"] = local_geometry_loss
            out["local_geometry_anchor_vector_loss"] = local_geometry_anchor_vector_loss
            out["local_geometry_glycosidic_distance_loss"] = local_geometry_glycosidic_distance_loss
            out["local_geometry_base_shape_loss"] = local_geometry_base_shape_loss
        return out

    def training_step(self, batch, batch_idx):
        trainer = getattr(self, "_trainer", None)
        accumulation = max(1, int(getattr(trainer, "accumulate_grad_batches", 1)))
        microbatch_index = int(batch_idx) % accumulation if accumulation > 1 else 0
        seed = int(self._exp_cfg.seed)
        _seed_runtime_rng(
            _runtime_step_seed(
                seed,
                int(self.global_rank),
                int(self.global_step),
                microbatch_index,
            )
        )
        self.interpolant.set_device(batch["res_mask"].device)
        noisy_batch = self.interpolant.corrupt_batch(batch)
        sc_apply_prob = float(self._model_cfg.self_conditioning.train_apply_prob)
        shared_sc_hit = _shared_step_bernoulli(
            seed, int(self.global_step), sc_apply_prob, stream=0, microbatch_index=microbatch_index,
        )
        if self._interpolant_cfg.self_condition and shared_sc_hit:
            with torch.no_grad():
                model_sc = self.model(noisy_batch)
                noisy_batch["base_trans_sc"] = model_sc["pred_base_trans"]
                noisy_batch["sugar_trans_sc"] = model_sc["pred_sugar_trans"]
        batch_losses = self.model_step(noisy_batch)
        total_loss = torch.mean(batch_losses["total_loss"])
        batch_size = batch["res_mask"].shape[0]
        self.log("train/loss", total_loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=batch_size)
        for key, value in batch_losses.items():
            if key == "atom23_rmsd":
                self._log_atom23_rmsd(batch_losses, stage="train")
                continue
            if key == "atom23_rmsd_mask":
                continue
            self.log(f"train/{key}", torch.mean(value), on_step=True, on_epoch=True, prog_bar=False, batch_size=batch_size)
        return total_loss

    def validation_step(self, batch, batch_idx):
        res_mask = batch["res_mask"]
        val_interpolant = DuetRNAInterpolant(self._interpolant_cfg)
        val_interpolant.set_device(res_mask.device)
        trainer = getattr(self, "_trainer", None)
        sync_dist = trainer is not None and trainer.world_size > 1
        with torch.no_grad():
            noisy_val_batch = val_interpolant.corrupt_batch(batch)
            val_losses = self.model_step(noisy_val_batch)
        for key, value in val_losses.items():
            if key == "atom23_rmsd":
                self._log_atom23_rmsd(val_losses, stage="valid_objective")
                continue
            if key == "atom23_rmsd_mask":
                continue
            metric_key = "loss" if key == "total_loss" else key
            self.log(
                f"valid_objective/{metric_key}",
                torch.mean(value),
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                batch_size=res_mask.shape[0],
                sync_dist=sync_dist,
            )
        num_batch = res_mask.shape[0]
        if "sample_length" in batch:
            sample_lengths = batch["sample_length"].to(torch.int64)
        else:
            positions = torch.arange(1, res_mask.shape[1] + 1, device=res_mask.device)
            sample_lengths = (positions * res_mask.bool()).amax(dim=-1).to(torch.int64)
        if bool((sample_lengths <= 0).any()) or bool((sample_lengths > res_mask.shape[1]).any()):
            raise ValueError("Validation sample lengths must lie inside the padded batch.")
        generated = {}
        for length in torch.unique(sample_lengths, sorted=True).tolist():
            indices = torch.nonzero(sample_lengths == length, as_tuple=False).flatten().tolist()
            trajectory, labels = val_interpolant.sample_joint(len(indices), int(length), self.model)
            coordinates = to_numpy(trajectory[-1])
            for local_index, sample_index in enumerate(indices):
                generated[sample_index] = (coordinates[local_index], labels[local_index].detach().cpu().numpy())
        batch_metrics = []
        rank = int(self.global_rank)
        for i in range(num_batch):
            valid_len = int(sample_lengths[i].item())
            final_pos, aatype4 = generated[i]
            saved_rna_path = write_atom23_to_pdb(
                final_pos,
                aatype4,
                os.path.join(self._sample_write_dir, f"sample_rank_{rank}_{i}_idx_{batch_idx}_len_{valid_len}"),
            )
            if rank == 0 and isinstance(self.logger, WandbLogger):
                self.validation_epoch_samples.append([saved_rna_path, self.global_step, wandb.Molecule(saved_rna_path)])
            batch_metrics.append(calc_rna_c4_c4_metrics(final_pos[:, C4_INDEX]))
        self.validation_epoch_metrics.append(pd.DataFrame(batch_metrics))

    def on_validation_epoch_end(self):
        if not self.validation_epoch_metrics:
            self._validation_start_time = None
            self._restore_training_weights()
            return
        trainer = getattr(self, "_trainer", None)
        sync_dist = trainer is not None and trainer.world_size > 1
        is_global_zero = trainer is None or trainer.is_global_zero
        if len(self.validation_epoch_samples) > 0 and is_global_zero and isinstance(self.logger, WandbLogger):
            self.logger.log_table(
                key="valid/samples",
                columns=["sample_path", "global_step", "RNA"],
                data=self.validation_epoch_samples,
            )
        self.validation_epoch_samples.clear()
        val_epoch_metrics = pd.concat(self.validation_epoch_metrics)
        for key, metric_val in val_epoch_metrics.mean().to_dict().items():
            self.log(
                f"valid/{key}",
                float(metric_val),
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                batch_size=len(val_epoch_metrics),
                sync_dist=sync_dist,
            )
        if self._validation_start_time is not None:
            val_epoch_time = (time.time() - self._validation_start_time) / 60.0
            self.log("valid/epoch_time_minutes", val_epoch_time, on_step=False, on_epoch=True, prog_bar=False, sync_dist=sync_dist)
            self._validation_start_time = None
        self.validation_epoch_metrics.clear()
        self._restore_training_weights()

    def configure_optimizers(self):
        optimizer_cfg = OmegaConf.to_container(self._exp_cfg.optimizer, resolve=True)
        scheduler_name = optimizer_cfg.pop("scheduler", None)
        warmup_steps = int(optimizer_cfg.pop("warmup_steps", 0))
        min_lr_ratio = float(optimizer_cfg.pop("min_lr_ratio", 0.0))
        optimizer = torch.optim.AdamW(params=self.model.parameters(), **optimizer_cfg)

        if scheduler_name is None:
            return optimizer
        if str(scheduler_name).lower() != "cosine":
            raise ValueError(
                f"Unsupported optimizer scheduler `{scheduler_name}`. Expected `cosine` or `null`."
            )

        max_steps = int(self._exp_cfg.trainer.max_steps)
        if max_steps <= 0:
            raise ValueError("Cosine scheduler requires experiment.trainer.max_steps > 0.")

        def lr_lambda(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            decay_steps = max(1, max_steps - warmup_steps)
            progress = min(1.0, float(max(0, step - warmup_steps)) / float(decay_steps))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    def predict_step(self, batch):
        device = next(self.model.parameters()).device
        interpolant = DuetRNAInterpolant(self._infer_cfg.interpolant)
        interpolant.set_device(device)
        sample_length = batch["num_res"].item()
        sample_id = batch["sample_id"].item()
        paths = sample_output_paths(
            self._output_dir, sample_length, sample_id,
            overwrite=bool(self._samples_cfg.overwrite),
        )
        base_seed = int(self._infer_cfg.seed)
        sample_seed = _inference_sample_seed(base_seed, int(sample_length), int(sample_id))
        _seed_runtime_rng(sample_seed)
        atom23_traj, pred_aatype4 = interpolant.sample_joint(1, sample_length, self.model)
        atom23_np = to_numpy(torch.concat(atom23_traj, dim=0))
        pred_aatype4_single = pred_aatype4[0].detach().cpu()
        sequence = aatype4_to_sequence(pred_aatype4_single)

        write_atom23_to_pdb(atom23_np[-1], pred_aatype4_single.numpy(), paths["sample_path"])
        write_atom23_to_pdb(atom23_np, pred_aatype4_single.numpy(), paths["traj_path"])
        with open(paths["sequence_path"], "w", encoding="utf-8") as handle:
            handle.write(f">length_{sample_length}_sample_{sample_id}\n{sequence}\n")
        return {
            **paths,
            "sequence": sequence,
            "sample_seed": sample_seed,
        }
