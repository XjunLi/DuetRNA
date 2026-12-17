from __future__ import annotations

from duetrna.chemistry import torsions as atom_torsion_core
from duetrna.geometry.frames import build_dual_frames


def atom27_to_dual_frames(na):
    dual = build_dual_frames(
        na,
        base_origin_mode="connection_atom",
        sugar_origin_mode="c4",
    )
    base_rigid, base_exists = dual["base_frame"]
    sugar_rigid, sugar_exists = dual["sugar_frame"]

    rel_exists = ((base_exists > 0.5) & (sugar_exists > 0.5)).to(base_exists.dtype)
    sugar_rel = base_rigid.invert().compose(sugar_rigid)

    na["base_rigidgroups_gt_frames"] = base_rigid.to_tensor_4x4()
    na["base_rigidgroups_gt_exists"] = base_exists
    na["sugar_rigidgroups_gt_frames"] = sugar_rigid.to_tensor_4x4()
    na["sugar_rigidgroups_gt_exists"] = sugar_exists
    na["base_to_sugar_gt_frames"] = sugar_rel.to_tensor_4x4()
    na["base_to_sugar_gt_exists"] = rel_exists
    return na


def prepare_dual_frame_batch(na):
    feats = dict(na)
    feats = atom_torsion_core.make_atom23_masks(feats)
    atom_torsion_core.atom23_list_to_atom27_list(
        feats,
        ["all_atom_positions", "all_atom_mask"],
        inplace=True,
    )
    feats = atom27_to_dual_frames(feats)
    feats = atom_torsion_core.atom27_to_torsion_angles(feats)
    return feats
