from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .annotators import infer_annotation_path, load_annotations
from .features import (
    RelationRecord,
    geometry_fallback_edges,
    records_from_jsonable,
    records_to_jsonable,
    relation_records_from_edges,
)
from .frames import build_residue_frames
from .metrics import relation_self_consistency, relation_summary
from benchmark.pdb import iter_pdb_files, read_rna_pdb
from duetrna.sample_run import generated_sample_id


def collect_records(
    pdb_paths: list[str | Path],
    *,
    annotation_dir: str | Path | None = None,
    geometry_fallback: bool = False,
    require_annotations: bool = True,
) -> list[RelationRecord]:
    """Collect relation records from PDB files and FR3D annotations.

    By default, an annotation file is required for every structure. Set
    ``require_annotations=False`` and ``geometry_fallback=True`` to infer
    approximate pair/stack candidates from base-plane geometry when absent.
    """
    records: list[RelationRecord] = []
    sample_paths: dict[str, Path] = {}
    for pdb_path in iter_pdb_files(pdb_paths):
        sample_id = generated_sample_id(pdb_path)
        if sample_id in sample_paths:
            raise ValueError(f"Duplicate sample ID {sample_id}: {sample_paths[sample_id]} and {pdb_path}")
        sample_paths[sample_id] = pdb_path
        residues = read_rna_pdb(pdb_path)
        if not residues:
            raise ValueError(f"No RNA residues in {pdb_path}")
        frames = build_residue_frames(residues)
        annotation_path = infer_annotation_path(pdb_path, annotation_dir)
        if require_annotations and annotation_path is None:
            raise FileNotFoundError(f"Missing annotation for {pdb_path} under {annotation_dir}")
        edges = load_annotations(annotation_path, residues)
        if annotation_path is None and geometry_fallback:
            edges = geometry_fallback_edges(frames)
        records.extend(relation_records_from_edges(sample_id, frames, edges))
    return records


def save_records_jsonl(records: list[RelationRecord], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in records_to_jsonable(records):
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def load_records_jsonl(path: str | Path) -> list[RelationRecord]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return records_from_jsonable(rows)


def evaluate_records(
    records: list[RelationRecord],
    *,
    folded_records: list[RelationRecord] | None = None,
    sample_ids: list[str] | None = None,
) -> dict[str, float]:
    out = relation_summary(records, sample_ids=sample_ids)
    if folded_records is not None:
        out.update(relation_self_consistency(records, folded_records, sample_ids=sample_ids))
    return out
