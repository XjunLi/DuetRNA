from __future__ import annotations


import numpy as np
import torch
from torchmetrics import Metric

from duetrna.chemistry import nucleotide_constants as nc


class ResidueRMSDMean(Metric):
    """Distributed mean of eligible per-residue RMSDs (non-persistent diagnostic state).

    Zero-count batches return 0.0 and contribute zero weight to subsequent updates.
    ``forward`` returns the current rank's batch mean; ``compute`` reduces globally.
    """

    full_state_update = False
    is_differentiable = False
    higher_is_better = False

    def __init__(self):
        super().__init__(dist_sync_on_step=False)
        self.add_state(
            "rmsd_sum", torch.tensor(0.0, dtype=torch.float64),
            dist_reduce_fx="sum", persistent=False,
        )
        self.add_state(
            "residue_count", torch.tensor(0, dtype=torch.int64),
            dist_reduce_fx="sum", persistent=False,
        )

    def update(self, rmsd: torch.Tensor, valid: torch.Tensor) -> None:
        if rmsd.shape != valid.shape:
            raise ValueError("RMSD values and eligible-residue mask must have the same shape")
        valid = valid.bool()
        values = torch.where(valid, rmsd.detach(), 0.0)
        self.rmsd_sum += values.sum(dtype=self.rmsd_sum.dtype)
        self.residue_count += valid.sum()

    def compute(self) -> torch.Tensor:
        return self.rmsd_sum / self.residue_count.clamp(min=1)


def inter_residue_clash_loss(
    atom23: torch.Tensor,
    atom23_mask: torch.Tensor,
    res_mask: torch.Tensor,
    o3_index: int,
    p_index: int,
    clash_distance: float = 1.6,
    normalization: str = "pairs",
    exclude_neighbor_residues: int = 0,
) -> torch.Tensor:
    """Penalize inter-residue atom clashes.

    Args:
        normalization: ``pairs`` averages over valid inter-residue pairs.
            ``residue`` divides the summed penalty by the number of valid residues.
        exclude_neighbor_residues: Number of sequence-neighbor residues to
            exclude from clash accounting. Use ``1`` for nonlocal steric checks
            that ignore adjacent backbone contacts.
    """
    batch_size, num_res, num_atoms, _ = atom23.shape
    normalization_key = str(normalization).lower()
    if normalization_key not in {"pairs", "residue"}:
        raise ValueError(f"Unsupported clash normalization `{normalization}`.")
    exclude_neighbor_residues = max(0, int(exclude_neighbor_residues))
    losses = []
    for batch_idx in range(batch_size):
        coords = atom23[batch_idx]
        atom_mask_b = atom23_mask[batch_idx] > 0.5
        res_mask_b = res_mask[batch_idx] > 0.5
        flat_coords = coords.reshape(num_res * num_atoms, 3)
        flat_mask = atom_mask_b.reshape(num_res * num_atoms)
        flat_res_idx = torch.arange(num_res, device=coords.device).repeat_interleave(num_atoms)
        flat_atom_idx = torch.arange(num_atoms, device=coords.device).repeat(num_res)
        valid_res = res_mask_b.index_select(0, flat_res_idx)
        valid_atoms = flat_mask & valid_res

        dists = torch.cdist(flat_coords.unsqueeze(0), flat_coords.unsqueeze(0))[0]
        valid_pairs = valid_atoms[:, None] & valid_atoms[None, :]
        valid_pairs &= flat_res_idx[:, None] < flat_res_idx[None, :]
        if exclude_neighbor_residues > 0:
            valid_pairs &= torch.abs(flat_res_idx[:, None] - flat_res_idx[None, :]) > exclude_neighbor_residues

        adjacent_o3_p = (
            (flat_res_idx[:, None] + 1 == flat_res_idx[None, :])
            & (flat_atom_idx[:, None] == o3_index)
            & (flat_atom_idx[None, :] == p_index)
        )
        valid_pairs &= ~adjacent_o3_p

        valid_dists = dists[valid_pairs]
        if valid_dists.numel() == 0:
            losses.append(coords.new_tensor(0.0))
            continue
        penalties = torch.relu(valid_dists.new_tensor(clash_distance) - valid_dists) ** 2
        if normalization_key == "pairs":
            losses.append(penalties.mean())
        else:
            denom = res_mask_b.float().sum().clamp(min=1.0)
            losses.append(penalties.sum() / denom)
    return torch.stack(losses, dim=0)


def chi_angle_loss(
    pred_chi: torch.Tensor,
    gt_chi: torch.Tensor,
    loss_mask: torch.Tensor,
) -> torch.Tensor:
    valid = loss_mask > 0
    pred_chi = torch.where(valid[..., None], pred_chi, torch.zeros_like(pred_chi))
    gt_chi = torch.where(valid[..., None], gt_chi, torch.zeros_like(gt_chi))
    return torch.sum(
        torch.linalg.norm(pred_chi - gt_chi, dim=-1) ** 2 * loss_mask,
        dim=-1,
    ) / torch.sum(loss_mask, dim=-1).clamp(min=1.0)


def compute_rmsd(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Root mean squared Euclidean atom distance, without rigid alignment.

    The penultimate dimension enumerates atoms; leading batch/residue dimensions
    are retained. Masked atoms do not contribute to either the sum or count.
    """
    if pred.shape != target.shape or pred.ndim < 2 or pred.shape[-1] != 3:
        raise ValueError("RMSD inputs must have matching shapes ending in (atoms, 3)")
    squared_distance = (pred - target).square().sum(dim=-1)
    if mask is not None:
        if mask.shape != pred.shape[:-1]:
            raise ValueError("RMSD atom mask must match all coordinate dimensions except xyz")
        squared_distance = torch.where(mask > 0, squared_distance * mask, 0.0)
        denom = mask.sum(dim=-1).clamp(min=1.0)
    else:
        denom = max(pred.shape[-2], 1)
    return torch.sqrt(squared_distance.sum(dim=-1) / denom)


def calc_rna_c4_c4_metrics(c4_pos: np.ndarray, bond_tol: float = 0.1, clash_tol: float = 1.0) -> dict[str, float]:
    coords = np.asarray(c4_pos, dtype=np.float32)
    if coords.ndim != 2 or coords.shape[-1] != 3:
        raise ValueError(f"Expected C4 coordinates with shape [N, 3], got {coords.shape}")
    if coords.shape[0] < 2:
        return {
            "avg_c4_bond_dists": 0.0,
            "c4_c4_deviation": 0.0,
            "c4_c4_valid_percent": 0.0,
            "num_c4_c4_clashes": 0.0,
            "radius_of_gyration": 0.0,
        }

    c4_bond_dists = np.linalg.norm(coords[1:] - coords[:-1], axis=-1)
    avg_c4_bond_dist = float(c4_bond_dists.mean())
    c4_c4_dev = float(np.mean(np.abs(c4_bond_dists - nc.c4_c4)))
    c4_c4_valid = float(np.mean(c4_bond_dists < (nc.c4_c4 + bond_tol)))

    c4_c4_dists2d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    inter_dists = c4_c4_dists2d[np.triu_indices(len(coords), k=1)]
    clashes = inter_dists < clash_tol

    center = coords.mean(axis=0, keepdims=True)
    dists_sq = np.sum((coords - center) ** 2, axis=-1)
    rad_gyr = float(np.sqrt(dists_sq.mean()))

    return {
        "avg_c4_bond_dists": avg_c4_bond_dist,
        "c4_c4_deviation": c4_c4_dev,
        "c4_c4_valid_percent": c4_c4_valid,
        "num_c4_c4_clashes": float(np.sum(clashes)),
        "radius_of_gyration": rad_gyr,
    }


__all__ = [
    "ResidueRMSDMean", "inter_residue_clash_loss", "chi_angle_loss",
    "compute_rmsd", "calc_rna_c4_c4_metrics",
]
