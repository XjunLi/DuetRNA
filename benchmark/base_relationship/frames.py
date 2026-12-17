from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from benchmark.pdb import Residue
from duetrna.chemistry.residues import base_atom_names
from duetrna.geometry.frames import build_base_plane_frame_from_atoms

BASE_ATOMS = {base: base_atom_names(base) for base in ("A", "G", "C", "U")}


@dataclass(frozen=True)
class Frame:
    rot: np.ndarray
    trans: np.ndarray

    def relative_to(self, other: "Frame") -> tuple[np.ndarray, np.ndarray]:
        rel_rot = self.rot.T @ other.rot
        rel_trans = self.rot.T @ (other.trans - self.trans)
        return rel_rot, rel_trans


@dataclass(frozen=True)
class ResidueFrames:
    residue: Residue
    base_plane: Frame | None


def build_base_plane_frame(residue: Residue) -> Frame | None:
    """Base-plane frame anchored at N9/N1 and oriented by base chemistry."""
    result = build_base_plane_frame_from_atoms(residue.resname, residue.atoms, min_atoms=5)
    if result is None:
        return None
    rot, origin = result
    return Frame(rot=rot, trans=origin)


def build_residue_frames(residues: list[Residue]) -> list[ResidueFrames]:
    return [
        ResidueFrames(
            residue=residue,
            base_plane=build_base_plane_frame(residue),
        )
        for residue in residues
    ]


def rotmat_to_rotvec(rot: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to its rotation vector."""
    return Rotation.from_matrix(np.asarray(rot, dtype=np.float64)).as_rotvec()


def relative_pose_vector(src: Frame, dst: Frame) -> np.ndarray:
    rel_rot, rel_trans = src.relative_to(dst)
    return np.concatenate([rotmat_to_rotvec(rel_rot), rel_trans], axis=0)
