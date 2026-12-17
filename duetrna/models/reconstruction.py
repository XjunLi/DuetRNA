from __future__ import annotations

from functools import lru_cache
from typing import Iterable, List, Tuple

import numpy as np
import torch

from duetrna.chemistry.residues import (
    AATYPE4_TO_RESTYPE,
    GLYCOSIDIC_ATOM_INDEX,
    O2_PRIME_ATOM_INDEX,
    aatype4_to_aatype9,
    base_atom_names,
    compact_atom_index,
)
from duetrna.geometry import all_atom as all_atom_reconstruction
from duetrna.geometry.frames import build_base_plane_frame_from_atoms
from duetrna.geometry.rigid import create_rigid

_SUGAR_BACKBONE_INDICES = tuple(range(GLYCOSIDIC_ATOM_INDEX)) + (O2_PRIME_ATOM_INDEX,)


def _build_base_plane_anchor_frame_from_atom23(
    coords_row: torch.Tensor,
    restype: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    coords_np = coords_row.detach().cpu().numpy().astype(np.float64)
    atoms = {
        name: coords_np[compact_atom_index(restype, name)]
        for name in base_atom_names(restype)
    }
    frame = build_base_plane_frame_from_atoms(restype, atoms)
    if frame is None:
        raise ValueError(f"Degenerate base template for restype {restype!r}")
    rot, origin = frame
    return torch.tensor(rot, dtype=coords_row.dtype), torch.tensor(origin, dtype=coords_row.dtype)


@lru_cache(maxsize=None)
@torch.inference_mode(False)
def _base_local_template_aatype4(aatype4_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    aatype9_code = int(aatype4_to_aatype9(torch.tensor([aatype4_index], dtype=torch.long))[0].item())
    rot = torch.eye(3, dtype=torch.float32).view(1, 1, 3, 3)
    trans = torch.zeros(1, 1, 3, dtype=torch.float32)
    # Torsions are [sin, cos] pairs; zero angle is [0, 1].
    torsions = torch.zeros(1, 1, 10, 2, dtype=torch.float32)
    torsions[..., 1] = 1.0
    torsions = torsions.reshape(1, 1, 20)
    aatype9 = torch.tensor([[aatype9_code]], dtype=torch.long)
    atom23 = all_atom_reconstruction.compute_backbone(
        bb_rigids=create_rigid(rot, trans),
        torsions=torsions,
        is_na_residue_mask=torch.ones(1, 1, dtype=torch.bool),
        aatype=aatype9,
    )[0]
    restype = AATYPE4_TO_RESTYPE[int(aatype4_index)]
    base_rot, base_trans = _build_base_plane_anchor_frame_from_atom23(atom23[0], restype)
    base_rigid = create_rigid(base_rot.view(1, 1, 3, 3), base_trans.view(1, 1, 3))[0]
    atom_indices = torch.tensor(
        [compact_atom_index(restype, name) for name in base_atom_names(restype)],
        dtype=torch.long,
    )
    coords = atom23[0].index_select(0, atom_indices)
    local = base_rigid[0].invert_apply(coords.unsqueeze(0))[0]
    return atom_indices, local


@lru_cache(maxsize=None)
@torch.inference_mode(False)
def _base_template_tables_cpu() -> tuple[torch.Tensor, torch.Tensor]:
    num_classes = len(AATYPE4_TO_RESTYPE)
    local_templates = torch.zeros(num_classes, 23, 3, dtype=torch.float32)
    atom_masks = torch.zeros(num_classes, 23, dtype=torch.bool)
    for class_idx in sorted(AATYPE4_TO_RESTYPE):
        atom_indices, local = _base_local_template_aatype4(int(class_idx))
        local_templates[int(class_idx), atom_indices] = local.to(dtype=torch.float32)
        atom_masks[int(class_idx), atom_indices] = True
    return local_templates, atom_masks


def _base_template_tables(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    local_templates, atom_masks = _base_template_tables_cpu()
    return (
        local_templates.to(device=device, dtype=dtype),
        atom_masks.to(device=device),
    )


def base_atom_class_mask(device: torch.device) -> torch.Tensor:
    """Return a [4, 23] mask for atoms produced by each base template."""
    _, atom_masks = _base_template_tables_cpu()
    return atom_masks.to(device=device)


def _place_base_atoms_hard(base_trans: torch.Tensor, base_rots: torch.Tensor, aatype4: torch.Tensor) -> torch.Tensor:
    batch, num_res = aatype4.shape
    local_templates, atom_masks = _base_template_tables(base_trans.device, base_trans.dtype)
    flat_class = aatype4.long().reshape(batch * num_res)
    local = local_templates.index_select(0, flat_class).reshape(batch, num_res, 23, 3)
    mask = atom_masks.index_select(0, flat_class).reshape(batch, num_res, 23)
    placed = torch.einsum("bnij,bnaj->bnai", base_rots, local) + base_trans[..., None, :]
    return placed * mask[..., None].to(dtype=placed.dtype)


def reconstruct_sequence_weighted_base_atoms(
    base_trans: torch.Tensor,
    base_rots: torch.Tensor,
    base_probs: torch.Tensor,
) -> torch.Tensor:
    """Place a sequence-probability-weighted base template in the base frame for auxiliary loss supervision."""
    _, _, num_classes = base_probs.shape
    if num_classes != len(AATYPE4_TO_RESTYPE):
        raise ValueError(f"Expected {len(AATYPE4_TO_RESTYPE)} base classes, got {num_classes}.")

    # Mix templates in the local base frame before placing them in world
    # coordinates so missing class-specific slots do not pull toward the origin.
    local_templates, atom_masks = _base_template_tables(base_trans.device, base_trans.dtype)
    local = torch.einsum("bnc,caj->bnaj", base_probs, local_templates)
    placed = torch.einsum("bnij,bnaj->bnai", base_rots, local) + base_trans[..., None, :]
    return placed * atom_masks.any(dim=0)[None, None, :, None].to(dtype=placed.dtype)


def _sugar_backbone_atom23(sugar_trans, sugar_rots, torsions, is_na_residue_mask, aatype4):
    """Decode sugar frames and torsions to atom23, zeroing masked slots."""
    mask = is_na_residue_mask.bool()
    safe_type = torch.where(mask, aatype4, torch.zeros_like(aatype4))
    backbone = all_atom_reconstruction.compute_backbone(
        bb_rigids=create_rigid(sugar_rots, sugar_trans),
        torsions=torsions,
        is_na_residue_mask=mask,
        aatype=aatype4_to_aatype9(safe_type).long(),
    )
    return backbone, safe_type


def glycosidic_base_translation(sugar_trans, sugar_rots, torsions, is_na_residue_mask, aatype4):
    """Return the decoded N9/N1 position for terminal base translation."""
    backbone, _ = _sugar_backbone_atom23(sugar_trans, sugar_rots, torsions, is_na_residue_mask, aatype4)
    return backbone[..., GLYCOSIDIC_ATOM_INDEX, :]


def reconstruct_atom23(
    base_trans: torch.Tensor,
    base_rots: torch.Tensor,
    sugar_trans: torch.Tensor,
    sugar_rots: torch.Tensor,
    torsions: torch.Tensor,
    is_na_residue_mask: torch.Tensor,
    aatype4: torch.Tensor,
) -> torch.Tensor:
    """Decode atom23 from the Base-Plane and Sugar-GS frames.

    Sugar/backbone atoms (indices 0..10 and O2' at 12) come from ``compute_backbone``
    using the default frame table; base atoms (index >= 11, excluding O2') are
    placed via the base frame and the ``aatype4`` base template.
    """
    sugar_backbone, safe_type = _sugar_backbone_atom23(
        sugar_trans, sugar_rots, torsions, is_na_residue_mask, aatype4,
    )
    out = torch.zeros_like(sugar_backbone)
    keep_indices = torch.tensor(_SUGAR_BACKBONE_INDICES, dtype=torch.long, device=sugar_backbone.device)
    out.index_copy_(-2, keep_indices, sugar_backbone.index_select(-2, keep_indices))
    mask = is_na_residue_mask.bool()
    safe_base_trans = torch.where(mask[..., None], base_trans, torch.zeros_like(base_trans))
    identity = torch.eye(3, device=base_rots.device, dtype=base_rots.dtype)
    safe_base_rots = torch.where(mask[..., None, None], base_rots, identity)
    out = out + _place_base_atoms_hard(safe_base_trans, safe_base_rots, safe_type)
    return torch.where(mask[..., None, None], out, torch.zeros_like(out))


def reconstruct_atom23_trajectory(
    base_traj: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    sugar_traj: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    torsions: torch.Tensor,
    is_na_residue_mask: torch.Tensor,
    aatype4: torch.Tensor,
) -> List[torch.Tensor]:
    out: List[torch.Tensor] = []
    for (base_trans, base_rots), (sugar_trans, sugar_rots) in zip(base_traj, sugar_traj):
        out.append(
            reconstruct_atom23(
                base_trans,
                base_rots,
                sugar_trans,
                sugar_rots,
                torsions,
                is_na_residue_mask,
                aatype4,
            ).detach().cpu()
        )
    return out


__all__ = [
    "base_atom_class_mask",
    "glycosidic_base_translation",
    "reconstruct_atom23",
    "reconstruct_atom23_trajectory",
    "reconstruct_sequence_weighted_base_atoms",
]
