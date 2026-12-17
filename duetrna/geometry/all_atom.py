"""
Utilities for calculating all atom representations.

Code adapted from
- https://github.com/jasonkyuyim/se3_diffusion/blob/master/data/all_atom.py
- https://github.com/Profluent-Internships/MMDiff/blob/main/src/data/components/pdb/all_atom.py
"""

import math

import torch
import torch.nn.functional as F

from duetrna.chemistry import nucleotide_constants
from duetrna.geometry import rigid as ru
from duetrna.chemistry.complex_constants import NUM_ALL_NA_TORSIONS, NUM_BACKBONE_TORSIONS

IDEALIZED_NA_ATOM_POS23 = torch.tensor(
    nucleotide_constants.nttype_compact_atom_rigid_group_positions
)
DEFAULT_NA_RESIDUE_FRAMES = torch.tensor(nucleotide_constants.nttype_rigid_group_default_frame)
NA_RESIDUE_ATOM23_MASK = torch.tensor(nucleotide_constants.nttype_compact_atom_mask)
# one_hot requires int64 indices; NumPy's native int is int32 on Windows.
NA_RESIDUE_GROUP_IDX = torch.tensor(
    nucleotide_constants.nttype_compact_atom_to_rigid_group, dtype=torch.long
)


def ribose_o2_frame(c1, c2, c3):
    """Place the O2' frame from the ring plane and D-ribose stereochemistry.

    The origin is C2'; its x axis points away from C1'. The O2' azimuth
    has negative signed volume for (C1'-C2', C3'-C2', O2'-C2').
    Heavy-atom placement uses local stereochemistry, not hydroxyl H rotation.
    """
    towards_c1 = F.normalize(c1 - c2, dim=-1)
    towards_c3 = c3 - c2
    in_plane = F.normalize(
        towards_c3 - (towards_c3 * towards_c1).sum(-1, keepdim=True) * towards_c1,
        dim=-1,
    )
    normal = torch.cross(towards_c1, in_plane, dim=-1)
    azimuth = math.radians(nucleotide_constants.RIBOSE_O2_PLANE_ANGLE)
    y_axis = math.cos(azimuth) * in_plane + math.sin(azimuth) * normal
    x_axis = -towards_c1
    z_axis = torch.cross(x_axis, y_axis, dim=-1)
    rotation = torch.stack((x_axis, y_axis, z_axis), dim=-1)
    return ru.Rigid(ru.Rotation(rot_mats=rotation), c2)


def place_ribose_o2(c1, c2, c3, aatype):
    """Place O2' with residue-specific bond geometry; aatype uses NA indices."""
    local = IDEALIZED_NA_ATOM_POS23.to(device=c2.device, dtype=c2.dtype)[aatype, 12]
    return ribose_o2_frame(c1, c2, c3).apply(local)




def of_na_torsion_angles_to_frames(r, alpha, aatype, rrgdf):
    """Build all 11 nucleotide rigid-group frames from backbone rigids and torsions.

    O2' is placed from ring stereochemistry via ``ribose_o2_frame`` rather than
    a free torsion angle.
    """
    # [*, N, 11, 4, 4]
    default_4x4 = rrgdf[aatype, ...]

    default_r = r.from_tensor_4x4(default_4x4)

    bb_rot1 = alpha.new_zeros((*((1,) * len(alpha.shape[:-1])), 2))
    bb_rot1[..., 1] = 1

    alpha = torch.cat(
        [
            bb_rot1.expand(*alpha.shape[:-2], -1, -1),
            alpha,
        ],
        dim=-2,
    )

    # Rotation matrices about local x from [sin, cos] pairs:
    # [[1, 0, 0], [0, cos, -sin], [0, sin, cos]]
    all_rots = alpha.new_zeros(default_r.get_rots().get_rot_mats().shape)
    all_rots[..., 0, 0] = 1
    all_rots[..., 1, 1] = alpha[..., 1]
    all_rots[..., 1, 2] = -alpha[..., 0]
    all_rots[..., 2, 1:] = alpha

    all_rots = ru.Rigid(ru.Rotation(rot_mats=all_rots), None)

    all_frames = default_r.compose(all_rots)

    backbone2_atom1_frame = all_frames[..., 1]  # C2'
    backbone2_atom2_frame = all_frames[..., 2]  # C1'
    backbone2_atom3_frame = all_frames[..., 3]  # N9/N1
    delta_frame_to_frame = all_frames[..., 4]  # O3'
    gamma_frame_to_frame = all_frames[..., 5]  # O5'
    beta_frame_to_frame = all_frames[..., 6]  # P
    alpha1_frame_to_frame = all_frames[..., 7]  # OP1
    alpha2_frame_to_frame = all_frames[..., 8]  # OP2
    chi_frame_to_frame = all_frames[..., 10]  # N1, N3, N6, N7, C2, C4, C5, C6, and C8

    backbone2_atom1_frame_to_bb = backbone2_atom1_frame
    backbone2_atom2_frame_to_bb = backbone2_atom2_frame
    # note: N9/N1 is built off the relative position of C1'
    backbone2_atom3_frame_to_bb = backbone2_atom2_frame.compose(backbone2_atom3_frame)
    delta_frame_to_bb = delta_frame_to_frame
    gamma_frame_to_bb = gamma_frame_to_frame
    beta_frame_to_bb = gamma_frame_to_bb.compose(beta_frame_to_frame)
    alpha1_frame_to_bb = beta_frame_to_bb.compose(alpha1_frame_to_frame)
    alpha2_frame_to_bb = beta_frame_to_bb.compose(alpha2_frame_to_frame)
    local_positions = IDEALIZED_NA_ATOM_POS23.to(device=r.device, dtype=alpha.dtype)[aatype]
    c1 = backbone2_atom2_frame_to_bb.apply(local_positions[..., 4, :])
    c2 = backbone2_atom1_frame_to_bb.apply(local_positions[..., 3, :])
    c3 = all_frames[..., 0].apply(local_positions[..., 0, :])
    o2_frame_to_bb = ribose_o2_frame(c1, c2, c3)
    chi_frame_to_bb = backbone2_atom3_frame_to_bb.compose(chi_frame_to_frame)

    all_frames_to_bb = ru.Rigid.cat(
        [
            all_frames[..., 0].unsqueeze(-1),
            backbone2_atom1_frame_to_bb.unsqueeze(-1),
            backbone2_atom2_frame_to_bb.unsqueeze(-1),
            backbone2_atom3_frame_to_bb.unsqueeze(-1),
            delta_frame_to_bb.unsqueeze(-1),
            gamma_frame_to_bb.unsqueeze(-1),
            beta_frame_to_bb.unsqueeze(-1),
            alpha1_frame_to_bb.unsqueeze(-1),
            alpha2_frame_to_bb.unsqueeze(-1),
            o2_frame_to_bb.unsqueeze(-1),
            chi_frame_to_bb.unsqueeze(-1),
        ],
        dim=-1,
    )

    all_frames_to_global = r[..., None].compose(all_frames_to_bb)
    return all_frames_to_global

def na_frames_to_atom23_pos(r, aatype):
    """
    Params:
        r: All rigid groups. [..., N, 11, 3]
        aatype: Residue types. [..., N]

    Remarks:
        Convert nucleic acid (NA) frames to their idealized all atom representation

    Returns:
        Atom23 coordinates as a torch tensor of shape [..., N, 23, 3]
    """

    # [*, N, 23]
    group_mask = NA_RESIDUE_GROUP_IDX.to(r.device)[aatype, ...]

    # [*, N, 23, 11]
    group_mask = torch.nn.functional.one_hot(
        group_mask,
        num_classes=DEFAULT_NA_RESIDUE_FRAMES.shape[-3],
    ).to(r.device)

    # [*, N, 23, 11]
    t_atoms_to_global = r[..., None, :] * group_mask

    # [*, N, 23]
    t_atoms_to_global = t_atoms_to_global.map_tensor_fn(lambda x: torch.sum(x, dim=-1))

    # [*, N, 23, 1]
    frame_atom_mask = NA_RESIDUE_ATOM23_MASK.to(r.device)[aatype, ...].unsqueeze(-1)

    # [*, N, 23, 3]
    frame_null_pos = IDEALIZED_NA_ATOM_POS23.to(r.device)[aatype, ...]
    pred_positions = t_atoms_to_global.apply(frame_null_pos)
    pred_positions = pred_positions * frame_atom_mask

    return pred_positions

def compute_backbone(bb_rigids, torsions, is_na_residue_mask, aatype):
    """Decode ``[batch, residue]`` sugar frames and torsions into atom23 coordinates.

    ``torsions`` contains either the 8 backbone angles or all 10 NA angles,
    flattened or as ``[sin, cos]`` pairs. In 8-angle mode, the remaining two
    slots are filled with identity angles ``[0, 1]`` and downstream base atoms
    (index >= 13) are not physically placed by this function. ``aatype`` uses
    the 9-type NA table (0..8). Masked positions are decoded with finite
    identity inputs and zeroed in the output.
    """
    shape = bb_rigids.shape
    if len(shape) != 2 or tuple(is_na_residue_mask.shape) != tuple(shape):
        raise ValueError("Frames and residue mask must share [batch, residue] dimensions.")
    if tuple(torsions.shape[:2]) != tuple(shape):
        raise ValueError("Torsions must share the frames' batch and residue dimensions.")
    if torsions.ndim == 3 and torsions.shape[-1] % 2 == 0:
        num_input_torsions = torsions.shape[-1] // 2
    elif torsions.ndim == 4 and torsions.shape[-1] == 2:
        num_input_torsions = torsions.shape[-2]
    else:
        raise ValueError("Torsions must be flattened pairs or [batch, residue, angle, 2].")
    if num_input_torsions not in {NUM_BACKBONE_TORSIONS, NUM_ALL_NA_TORSIONS}:
        raise ValueError(
            f"Expected {NUM_BACKBONE_TORSIONS} or {NUM_ALL_NA_TORSIONS} NA torsions, "
            f"got {num_input_torsions}."
        )
    torsions = torsions.reshape(*shape, num_input_torsions, 2)
    if num_input_torsions == NUM_ALL_NA_TORSIONS:
        torsion_angles = torsions
    else:
        torsion_angles = torsions.new_zeros((*shape, NUM_ALL_NA_TORSIONS, 2))
        torsion_angles[..., 1] = 1.0
        torsion_angles[..., :NUM_BACKBONE_TORSIONS, :] = torsions

    mask = is_na_residue_mask.bool()
    if tuple(aatype.shape) != tuple(shape):
        raise ValueError("Residue types must share the frames' batch and residue dimensions.")
    safe_type = torch.where(mask, aatype.long(), torch.zeros_like(aatype, dtype=torch.long))
    if torch.any((safe_type < 0) | (safe_type >= NA_RESIDUE_ATOM23_MASK.shape[0])):
        raise ValueError("Unmasked residues must use a valid NA residue type.")

    # Decode masked slots with finite identity inputs, then zero them in the output.
    trans = bb_rigids.get_trans()
    rotations = bb_rigids.get_rots().get_rot_mats()
    identity = torch.eye(3, device=rotations.device, dtype=rotations.dtype)
    safe_rigids = ru.Rigid(
        ru.Rotation(rot_mats=torch.where(mask[..., None, None], rotations, identity)),
        torch.where(mask[..., None], trans, torch.zeros_like(trans)),
    )
    zero_angles = torch.zeros_like(torsion_angles)
    zero_angles[..., 1] = 1.0
    safe_angles = torch.where(mask[..., None, None], torsion_angles, zero_angles)
    all_na_frames = of_na_torsion_angles_to_frames(
        r=safe_rigids,
        alpha=safe_angles,
        aatype=safe_type,
        rrgdf=DEFAULT_NA_RESIDUE_FRAMES.to(bb_rigids.device),
    )
    atom23_pos = na_frames_to_atom23_pos(all_na_frames, safe_type)
    return torch.where(mask[..., None, None], atom23_pos, torch.zeros_like(atom23_pos))
