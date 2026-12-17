"""Rigid-frame primitives and DuetRNA Base-Plane/Sugar-GS frame construction."""
from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from duetrna.chemistry import nucleotide_constants as nc, vocabulary
from duetrna.chemistry.residues import FAMILY_TO_NLINK, base_atom_names, residue_family
from duetrna.chemistry.torsions import convert_na_aatype6_to_aatype9
from duetrna.geometry.rigid import Rigid, Rotation

# 180-degree rotation about the local y-axis matching the OpenFold/MMDiff
# backbone-frame orientation convention used by DEFAULT_NA_RESIDUE_FRAMES.
FRAME_CONVENTION = np.diag([-1.0, 1.0, -1.0])

_BACKBONE_FRAME_ATOMS = ("O4'", "C4'", "C3'")


def normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < eps:
        return np.zeros_like(v)
    return v / norm


def project_to_plane(v: np.ndarray, normal: np.ndarray) -> np.ndarray:
    normal = normalize(normal)
    return v - np.dot(v, normal) * normal


def reorthogonalize(rot: np.ndarray) -> np.ndarray:
    u, _, vh = np.linalg.svd(rot)
    out = u @ vh
    if np.linalg.det(out) < 0.0:
        vh[-1, :] *= -1.0
        out = u @ vh
    return out


def ensure_right_handed(x_axis: np.ndarray, y_axis: np.ndarray) -> np.ndarray:
    x = normalize(x_axis)
    y = normalize(project_to_plane(y_axis, x))
    z = normalize(np.cross(x, y))
    y = normalize(np.cross(z, x))
    return reorthogonalize(np.stack([x, y, z], axis=-1))


def rigid_from_3_points_np(
    p_neg_x_axis: np.ndarray,
    origin: np.ndarray,
    p_xy_plane: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    anchors = np.stack([p_neg_x_axis, origin, p_xy_plane])
    first = origin - p_neg_x_axis
    second = p_xy_plane - origin
    first_norm = np.linalg.norm(first)
    second_norm = np.linalg.norm(second)
    if (
        not np.isfinite(anchors).all()
        or first_norm < 1e-8
        or second_norm < 1e-8
        or np.linalg.norm(np.cross(first, second)) < 1e-8 * first_norm * second_norm
    ):
        raise ValueError("A rigid frame requires three finite, non-collinear anchors.")
    e0 = normalize(first)
    e1 = normalize(project_to_plane(second, e0))
    e2 = normalize(np.cross(e0, e1))
    e1 = normalize(np.cross(e2, e0))
    return reorthogonalize(np.stack([e0, e1, e2], axis=-1)), origin


def _restype_from_encoded_aatype(aatype: int, is_deoxy: bool) -> Optional[str]:
    if 0 <= aatype < len(nc.restypes):
        return nc.restypes[aatype]
    if aatype <= vocabulary.protein_restype_num or aatype > vocabulary.protein_restype_num + 6:
        return None
    aatype9 = int(
        convert_na_aatype6_to_aatype9(
            torch.tensor([aatype], dtype=torch.long),
            deoxy_offset_mask=torch.tensor([is_deoxy], dtype=torch.bool),
        )[0].item()
    )
    if 0 <= aatype9 < len(nc.restypes):
        return nc.restypes[aatype9]
    return None


def _base_chemical_axis(restype: str, atoms: Mapping[str, np.ndarray]) -> Optional[np.ndarray]:
    a, b = ("C4", "C8") if residue_family(restype) == "purine" else ("C4", "C2")
    if a not in atoms or b not in atoms:
        return None
    return atoms[a] - atoms[b]


def _base_normal_reference(restype: str, atoms: Mapping[str, np.ndarray]) -> Optional[np.ndarray]:
    if residue_family(restype) == "purine":
        required = ("C4", "C8", "C2", "N9")
        if not all(name in atoms for name in required):
            return None
        return np.cross(atoms["C4"] - atoms["C8"], atoms["C2"] - atoms["N9"])
    required = ("C4", "C2", "C6", "N1")
    if not all(name in atoms for name in required):
        return None
    return np.cross(atoms["C4"] - atoms["C2"], atoms["C6"] - atoms["N1"])


def build_base_plane_frame_from_atoms(
    restype: str,
    atoms: Mapping[str, np.ndarray],
    *,
    min_atoms: Optional[int] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Build the N9/N1-anchored base-plane frame from an ``{atom_name: xyz}`` mapping.

    When ``min_atoms`` is ``None``, all canonical base atoms for ``restype`` are
    required; otherwise at least ``min_atoms`` present base atoms plus the
    orientation/origin anchors are required.
    """
    if restype not in nc.restype_name_to_compact_atom_names:
        return None
    expected = base_atom_names(restype)
    present = [name for name in expected if name in atoms]
    if min_atoms is None:
        if len(present) != len(expected):
            return None
    elif len(present) < min_atoms:
        return None

    link = FAMILY_TO_NLINK[residue_family(restype)]
    if link not in atoms:
        return None
    atoms_f64 = {name: np.asarray(atoms[name], dtype=np.float64) for name in present}
    if link not in atoms_f64:
        atoms_f64[link] = np.asarray(atoms[link], dtype=np.float64)
    points = np.stack([atoms_f64[name] for name in present], axis=0)
    origin = atoms_f64[link]
    if not (np.isfinite(points).all() and np.isfinite(origin).all()):
        return None
    chem_axis = _base_chemical_axis(restype, atoms_f64)
    normal_ref = _base_normal_reference(restype, atoms_f64)
    if chem_axis is None or normal_ref is None:
        return None

    centered = points - np.mean(points, axis=0, keepdims=True)
    _, singular_values, vh = np.linalg.svd(centered, full_matrices=False)
    if len(singular_values) < 2 or singular_values[1] < 1e-8 or np.linalg.norm(normal_ref) < 1e-8:
        return None
    normal = normalize(vh[-1])
    normal_ref = normalize(normal_ref)
    if np.dot(normal, normal_ref) < 0.0:
        normal = -normal
    chem_proj = project_to_plane(chem_axis, normal)
    if np.linalg.norm(chem_proj) < 1e-8:
        return None
    x_axis = normalize(chem_proj)
    y_axis = normalize(np.cross(normal, x_axis))
    rot = ensure_right_handed(x_axis, y_axis)
    return rot @ FRAME_CONVENTION, origin


def _atoms_exist(mask_row: np.ndarray, atom_names: Sequence[str]) -> bool:
    return all(mask_row[nc.atom_order[name]] > 0.5 for name in atom_names)


def _build_sugar_gs_frame(coords_row: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    # O4'/C4'/C3' anchor definition matching the torsion decoder.
    try:
        rot, origin = rigid_from_3_points_np(
            p_neg_x_axis=coords_row[nc.atom_order["O4'"]],
            origin=coords_row[nc.atom_order["C4'"]],
            p_xy_plane=coords_row[nc.atom_order["C3'"]],
        )
    except ValueError:
        return None
    return rot @ FRAME_CONVENTION, origin


def _build_base_plane_anchor_frame(
    coords_row: np.ndarray,
    restype: str,
    origin_mode: str = "connection_atom",
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if origin_mode != "connection_atom":
        raise ValueError(f"Unsupported base origin_mode: {origin_mode!r}")
    atoms = {name: coords_row[nc.atom_order[name]] for name in base_atom_names(restype)}
    return build_base_plane_frame_from_atoms(restype, atoms)


def build_dual_frames(
    na,
    *,
    base_origin_mode: str = "connection_atom",
    sugar_origin_mode: str = "c4",
) -> Dict[str, Tuple[Rigid, torch.Tensor]]:
    if base_origin_mode != "connection_atom":
        raise ValueError(f"Unsupported base_origin_mode: {base_origin_mode!r}")
    if sugar_origin_mode != "c4":
        raise ValueError(f"Unsupported sugar_origin_mode: {sugar_origin_mode!r}")

    atom27_pos = na["all_atom_positions"]
    atom27_mask = na["all_atom_mask"]
    aatype = na["aatype"].to(torch.long)
    atom_deoxy = na["atom_deoxy"].to(torch.bool)
    num_res = atom27_pos.shape[0]

    base_rot = torch.eye(3, dtype=atom27_pos.dtype, device=atom27_pos.device).repeat(num_res, 1, 1)
    base_trans = torch.zeros(num_res, 3, dtype=atom27_pos.dtype, device=atom27_pos.device)
    base_exists = torch.zeros(num_res, dtype=atom27_mask.dtype, device=atom27_mask.device)

    sugar_rot = torch.eye(3, dtype=atom27_pos.dtype, device=atom27_pos.device).repeat(num_res, 1, 1)
    sugar_trans = torch.zeros(num_res, 3, dtype=atom27_pos.dtype, device=atom27_pos.device)
    sugar_exists = torch.zeros(num_res, dtype=atom27_mask.dtype, device=atom27_mask.device)

    for idx in range(num_res):
        restype = _restype_from_encoded_aatype(
            int(aatype[idx].item()),
            bool(atom_deoxy[idx].item()),
        )
        if restype is None:
            continue
        coords_row = atom27_pos[idx].detach().cpu().numpy().astype(np.float64)
        mask_row = atom27_mask[idx].detach().cpu().numpy().astype(np.float64)

        atom_names = base_atom_names(restype)
        if atom_names and _atoms_exist(mask_row, atom_names):
            result = _build_base_plane_anchor_frame(coords_row, restype)
            if result is not None:
                rot_i, trans_i = result
                base_rot[idx] = torch.tensor(rot_i, dtype=atom27_pos.dtype, device=atom27_pos.device)
                base_trans[idx] = torch.tensor(trans_i, dtype=atom27_pos.dtype, device=atom27_pos.device)
                base_exists[idx] = 1.0

        if _atoms_exist(mask_row, _BACKBONE_FRAME_ATOMS):
            result = _build_sugar_gs_frame(coords_row)
            if result is not None:
                rot_i, trans_i = result
                sugar_rot[idx] = torch.tensor(rot_i, dtype=atom27_pos.dtype, device=atom27_pos.device)
                sugar_trans[idx] = torch.tensor(trans_i, dtype=atom27_pos.dtype, device=atom27_pos.device)
                sugar_exists[idx] = 1.0

    return {
        "base_frame": (Rigid(rots=Rotation(rot_mats=base_rot), trans=base_trans), base_exists),
        "sugar_frame": (Rigid(rots=Rotation(rot_mats=sugar_rot), trans=sugar_trans), sugar_exists),
    }
