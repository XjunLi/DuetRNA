from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .annotators import EdgeAnnotation, canonical_edges
from .frames import ResidueFrames, relative_pose_vector, rotmat_to_rotvec


@dataclass(frozen=True)
class RelationRecord:
    pdb_name: str
    i: int
    j: int
    base_i: str
    base_j: str
    relation: str
    family: str
    seq_sep: int
    z_base: np.ndarray | None
    stack_features: np.ndarray | None


def stack_features(a: ResidueFrames, b: ResidueFrames) -> np.ndarray | None:
    if a.base_plane is None or b.base_plane is None:
        return None
    center_i = a.base_plane.trans
    center_j = b.base_plane.trans
    normal_i = a.base_plane.rot[:, 2]
    normal_j = b.base_plane.rot[:, 2]
    delta = center_j - center_i
    plane_distance = abs(float(np.dot(delta, normal_i)))
    cos_normal = min(1.0, abs(float(np.dot(normal_i, normal_j))))
    normal_angle = float(np.degrees(np.arccos(cos_normal)))
    inplane = delta - np.dot(delta, normal_i) * normal_i
    inplane_offset = float(np.linalg.norm(inplane))
    rel_rot = a.base_plane.rot.T @ b.base_plane.rot
    rel_vec = rotmat_to_rotvec(rel_rot)
    twist = float(np.degrees(rel_vec[2]))
    center_distance = float(np.linalg.norm(delta))
    return np.array([plane_distance, normal_angle, inplane_offset, twist, center_distance], dtype=np.float64)


def geometry_fallback_edges(frames: list[ResidueFrames]) -> list[EdgeAnnotation]:
    """Generate approximate pair/stack candidates from base-plane geometry when FR3D labels are absent."""
    out: list[EdgeAnnotation] = []
    for i, fi in enumerate(frames):
        for j in range(i + 1, len(frames)):
            fj = frames[j]
            sf = stack_features(fi, fj)
            if sf is None:
                continue
            plane_distance, normal_angle, inplane_offset, _, center_distance = sf.tolist()
            seq_sep = abs(j - i)
            if seq_sep == 1 and plane_distance <= 4.2 and normal_angle <= 35.0 and inplane_offset <= 5.0:
                out.append(EdgeAnnotation(i=i, j=j, relation="stack", source="geometry"))
                continue
            if seq_sep > 3 and center_distance <= 11.0 and normal_angle <= 55.0:
                out.append(EdgeAnnotation(i=i, j=j, relation="pair_candidate", source="geometry"))
    return out


def relation_records_from_edges(
    pdb_name: str,
    frames: list[ResidueFrames],
    edges: list[EdgeAnnotation],
) -> list[RelationRecord]:
    records = []
    for edge in canonical_edges(edges):
        if edge.i < 0 or edge.j < 0 or edge.i >= len(frames) or edge.j >= len(frames):
            continue
        fi, fj = frames[edge.i], frames[edge.j]
        z_base = None
        if fi.base_plane is not None and fj.base_plane is not None:
            z_base = relative_pose_vector(fi.base_plane, fj.base_plane)
        sf = stack_features(fi, fj)
        records.append(
            RelationRecord(
                pdb_name=pdb_name,
                i=edge.i,
                j=edge.j,
                base_i=fi.residue.resname,
                base_j=fj.residue.resname,
                relation=edge.relation,
                family=edge.family,
                seq_sep=abs(edge.j - edge.i),
                z_base=z_base,
                stack_features=sf,
            )
        )
    return records


def records_to_jsonable(records: list[RelationRecord]) -> list[dict]:
    out = []
    for rec in records:
        out.append(
            {
                "pdb_name": rec.pdb_name,
                "i": rec.i,
                "j": rec.j,
                "base_i": rec.base_i,
                "base_j": rec.base_j,
                "relation": rec.relation,
                "family": rec.family,
                "seq_sep": rec.seq_sep,
                "z_base": None if rec.z_base is None else rec.z_base.tolist(),
                "stack_features": None if rec.stack_features is None else rec.stack_features.tolist(),
            }
        )
    return out


def records_from_jsonable(rows: list[dict]) -> list[RelationRecord]:
    records = []
    for row in rows:
        records.append(
            RelationRecord(
                pdb_name=str(row["pdb_name"]),
                i=int(row["i"]),
                j=int(row["j"]),
                base_i=str(row["base_i"]),
                base_j=str(row["base_j"]),
                relation=str(row["relation"]),
                family=str(row["family"]),
                seq_sep=int(row["seq_sep"]),
                z_base=None if row["z_base"] is None else np.asarray(row["z_base"], dtype=np.float64),
                stack_features=(
                    None
                    if row["stack_features"] is None
                    else np.asarray(row["stack_features"], dtype=np.float64)
                ),
            )
        )
    return records
