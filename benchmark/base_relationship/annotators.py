from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmark.pdb import Residue, annotation_key
from duetrna.sample_run import generated_sample_id
from evaluation_analysis.common import sha256_file


_PAIR_CODE = re.compile(r"^([ct])([WHSwhs])-?([WHSwhs])([a-z]?)$")
_STACK_CODE = re.compile(r"^(s)([35])([35])$")


@dataclass(frozen=True)
class EdgeAnnotation:
    i: int
    j: int
    relation: str
    source: str = "annotation"

    @property
    def is_near(self) -> bool:
        relation = self.relation
        return relation.startswith("n") and bool(
            _PAIR_CODE.fullmatch(relation[1:]) or _STACK_CODE.fullmatch(relation[1:])
        )

    @property
    def family(self) -> str:
        rel = self.relation.lower()
        if self.is_near:
            return "near_stack" if _STACK_CODE.fullmatch(self.relation[1:]) else "near_pair"
        if "stack" in rel or _STACK_CODE.fullmatch(self.relation):
            return "stack"
        if "pair" in rel or _PAIR_CODE.fullmatch(self.relation):
            return "pair"
        return rel


def canonical_edges(edges: list[EdgeAnnotation]) -> list[EdgeAnnotation]:
    """Return strict interactions once, oriented by increasing residue index.

    Reversing an oriented base-pair or stacking label also exchanges its two
    interacting edges or faces. Generic pair/stack labels are undirected.
    """
    unique: dict[tuple[int, int, str], EdgeAnnotation] = {}
    for edge in edges:
        if edge.i == edge.j or edge.family not in {"pair", "stack"}:
            continue
        i, j, relation = edge.i, edge.j, edge.relation
        match = _PAIR_CODE.fullmatch(relation) or _STACK_CODE.fullmatch(relation)
        if i > j:
            i, j = j, i
            if match is not None:
                groups = match.groups()
                relation = groups[0] + groups[2] + groups[1] + (groups[3] if len(groups) == 4 else "")
        elif match is not None:
            groups = match.groups()
            relation = groups[0] + groups[1] + groups[2] + (groups[3] if len(groups) == 4 else "")
        key = (i, j, relation)
        unique.setdefault(key, EdgeAnnotation(i, j, relation, edge.source))
    return list(unique.values())


def _residue_lookup(residues: list[Residue]) -> dict[str, int]:
    lookup: dict[str, int] = {}
    for residue in residues:
        insertion = residue.icode.strip()
        number = f"{residue.resseq}{insertion}"
        caret_number = f"{residue.resseq}" + (f"^{insertion}" if insertion else "")
        lookup[str(residue.index + 1)] = residue.index
        lookup[residue.uid] = residue.index
        lookup[f"{residue.chain_id}.{residue.resname}{caret_number}"] = residue.index
        lookup[f"{residue.chain_id}.{number}"] = residue.index
        lookup[f"{residue.chain_id}:{residue.resname}{number}"] = residue.index
        lookup[f"{residue.chain_id}:{number}"] = residue.index
    return lookup


def _parse_nt_id(value: Any, lookup: dict[str, int]) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if text in lookup:
        return lookup[text]
    # FR3D unit fields are pdb/model/chain/component/number/atom/alt/icode/symmetry:
    # https://github.com/BGSU-RNA/fr3d-python/blob/main/fr3d/unit_ids.py
    if "|" in text:
        parts = text.split("|")
        if len(parts) >= 5:
            chain, resseq = parts[2], parts[4]
            insertion = parts[7] if len(parts) > 7 else ""
            return lookup.get(f"{chain}:{resseq}{insertion}")
        return None
    # Match explicit chain:resseq (or chain.resseq^icode) keys strictly against the PDB residue lookup.
    match = re.fullmatch(r"([^.:]+)[.:][A-Za-z]*(-?\d+)(?:\^([^\s]+))?", text)
    if match:
        chain, resseq, insertion = match.group(1), match.group(2), match.group(3) or ""
        return lookup.get(f"{chain}:{resseq}{insertion}")
    return None


def _first_present(row: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip() != "":
            return value
    return None


def _edge_from_mapping(row: dict[str, Any], lookup: dict[str, int], source: str) -> EdgeAnnotation | None:
    nt1 = _first_present(
        row,
        ("nt1", "nt1_id", "nt1_name", "i", "residue_i", "res1", "residue1", "unit_id1", "unit_id_1", "unit1"),
    )
    nt2 = _first_present(
        row,
        ("nt2", "nt2_id", "nt2_name", "j", "residue_j", "res2", "residue2", "unit_id2", "unit_id_2", "unit2"),
    )
    if (nt1 is None or nt2 is None) and row.get("nt_pair"):
        parts = re.split(r"[,;:\s]+", str(row["nt_pair"]).strip())
        if len(parts) >= 2:
            nt1, nt2 = parts[0], parts[1]
    i = _parse_nt_id(nt1, lookup)
    j = _parse_nt_id(nt2, lookup)
    if i is None or j is None:
        raise ValueError(f"Annotation endpoints do not identify residues in this PDB: {nt1!r}, {nt2!r}")
    if i == j:
        return None
    relation = _first_present(
        row,
        ("relation", "type", "LW", "lw", "lw_type", "basepair", "interaction", "name", "family"),
    )
    if relation is None:
        raise ValueError(f"Annotation relation is missing for {nt1!r}, {nt2!r}")
    return EdgeAnnotation(i=i, j=j, relation=str(relation).strip(), source=source)


def _load_json_edges(path: Path, residues: list[Residue]) -> list[EdgeAnnotation]:
    lookup = _residue_lookup(residues)
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        if data.get("error"):
            raise ValueError(f"Annotation error in {path}: {data['error']}")
        keys = [key for key in ("edges", "relations") if key in data]
        if not keys:
            raise ValueError(f"Expected 'edges' or 'relations' in {path}")
        rows = []
        for key in keys:
            values = data[key]
            if not isinstance(values, list):
                raise ValueError(f"Expected an annotation list for {key!r} in {path}")
            rows.extend(values)
    else:
        raise ValueError(f"Expected an annotation object or list in {path}")
    out = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"Expected an annotation record object in {path}")
        edge = _edge_from_mapping(row, lookup, "json")
        if edge is not None:
            out.append(edge)
    return out


def _load_jsonl_edges(path: Path, residues: list[Residue]) -> list[EdgeAnnotation]:
    lookup = _residue_lookup(residues)
    out = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected an annotation record object in {path}")
            edge = _edge_from_mapping(row, lookup, "jsonl")
            if edge is not None:
                out.append(edge)
    return out


def _load_csv_edges(path: Path, residues: list[Residue]) -> list[EdgeAnnotation]:
    lookup = _residue_lookup(residues)
    out = []
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    known_headers = {
        "nt1",
        "nt2",
        "nt1_id",
        "nt2_id",
        "i",
        "j",
        "res1",
        "res2",
        "unit_id1",
        "unit_id2",
        "relation",
        "type",
        "lw",
        "basepair",
        "interaction",
    }
    with path.open("r", encoding="utf-8", newline="") as handle:
        first_line = handle.readline()
        if not first_line:
            return out
        handle.seek(0)
        first_fields = next(csv.reader([first_line], delimiter=delimiter), [])
        has_header = bool({field.strip().lower() for field in first_fields} & known_headers)
        if has_header:
            for row in csv.DictReader(handle, delimiter=delimiter):
                edge = _edge_from_mapping(row, lookup, "csv")
                if edge is not None:
                    out.append(edge)
        else:
            for line_number, fields in enumerate(csv.reader(handle, delimiter=delimiter), 1):
                if not any(field.strip() for field in fields):
                    continue
                if len(fields) < 3 or any(not field.strip() for field in fields[:3]):
                    raise ValueError(f"Incomplete annotation at {path}:{line_number}; expected two residue IDs and a relation")
                row = {"unit_id1": fields[0], "relation": fields[1], "unit_id2": fields[2]}
                edge = _edge_from_mapping(row, lookup, "fr3d")
                if edge is not None:
                    out.append(edge)
    return out


def load_annotations(path: str | Path | None, residues: list[Residue]) -> list[EdgeAnnotation]:
    """Load strict pair/stack interactions with reciprocal records unified."""
    if path is None:
        return []
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        edges = _load_json_edges(path, residues)
    elif suffix in {".jsonl", ".ndjson"}:
        edges = _load_jsonl_edges(path, residues)
    elif suffix in {".csv", ".tsv", ".txt"}:
        edges = _load_csv_edges(path, residues)
    else:
        raise ValueError(f"Unsupported annotation format: {path}")
    return canonical_edges(edges)


def infer_annotation_path(pdb_path: str | Path, annotation_dir: str | Path | None) -> Path | None:
    if annotation_dir is None:
        return None
    annotation_dir = Path(annotation_dir)
    pdb_path = Path(pdb_path)
    key = annotation_key(pdb_path)
    keys = [key]
    if key.parent != Path("."):
        keys.append(Path(generated_sample_id(pdb_path)))
    for key in keys:
        for suffix in (".json", ".jsonl", ".csv", ".tsv", ".txt"):
            for tag in ("", "_annotations", "_fr3d", "_basepairs", "_basepair"):
                candidate = annotation_dir / key.parent / f"{key.name}{tag}{suffix}"
                if candidate.is_file():
                    metadata = candidate.with_suffix(".source.json")
                    if metadata.is_file():
                        saved = json.loads(metadata.read_text(encoding="utf-8"))
                        if (saved["pdb_sha256"] != sha256_file(pdb_path)
                                or saved["annotation_sha256"] != sha256_file(candidate)):
                            raise ValueError(f"Annotation does not match its source PDB: {candidate}")
                    return candidate
    return None
