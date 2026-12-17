"""RNA sequence/PDB I/O and dataset split manifests."""
from __future__ import annotations

import functools as fn
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from duetrna.chemistry.residues import AATYPE4_TO_RESTYPE
from duetrna.chemistry import nucleotide_constants as nc

if TYPE_CHECKING:
    import pandas as pd


def resolve_processed_paths(
    pdb_csv: pd.DataFrame,
    metadata_path: str | Path,
    *,
    base_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Resolve feature paths relative to the CSV directory or base_dir (default CWD).

    If both locations contain different files, require an absolute path.
    """
    if "processed_path" not in pdb_csv:
        raise ValueError(f"Metadata has no processed_path column: {metadata_path}")
    base = Path(metadata_path).expanduser().resolve().parent
    fallback_root = Path.cwd() if base_dir is None else Path(base_dir).expanduser().resolve()
    resolved = []
    for value in pdb_csv["processed_path"]:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Metadata contains an empty processed_path: {metadata_path}")
        path = Path(value).expanduser()
        if path.is_absolute():
            resolved.append(str(path.resolve()))
            continue
        by_csv = (base / path).resolve()
        by_root = (fallback_root / path).resolve()
        if by_csv != by_root and by_csv.exists() and by_root.exists():
            raise ValueError(f"Ambiguous processed_path {value!r}; use an absolute path in {metadata_path}")
        resolved.append(str(by_csv if by_csv.exists() or not by_root.exists() else by_root))
    result = pdb_csv.copy()
    result["processed_path"] = resolved
    return result


def _split_file(split_dir: str | Path, split_name: str) -> Path:
    return Path(split_dir).expanduser().resolve() / f"{split_name}.txt"


@fn.lru_cache(maxsize=32)
def load_split_index(split_dir: str | Path, split_name: str) -> frozenset[str]:
    split_file = _split_file(split_dir, split_name)
    if not split_file.exists():
        raise FileNotFoundError(f"Split manifest not found: {split_file}")
    with split_file.open("r", encoding="utf-8") as handle:
        paths = [line.strip() for line in handle if line.strip()]
    return frozenset(paths)


def filter_metadata_by_split(
    pdb_csv: pd.DataFrame,
    split_dir: str | Path | None,
    split_name: str | None,
    key: str = "processed_path",
) -> pd.DataFrame:
    if not split_dir or not split_name:
        return pdb_csv
    allowed = load_split_index(split_dir, str(split_name))
    return pdb_csv[pdb_csv[key].isin(allowed)].copy()


def sample_output_paths(
    output_dir: str, num_res: int, sample_id: int, *, overwrite: bool = False,
) -> dict[str, str]:
    """Return PDB, trajectory, and FASTA paths for a sample, failing if they exist unless overwrite=True."""
    prefix = Path(output_dir) / f"length_{num_res}" / f"sample_{sample_id}"
    paths = {
        "sample_path": str(prefix) + ".pdb",
        "traj_path": str(prefix) + "_traj.pdb",
        "sequence_path": str(prefix) + ".fasta",
    }
    existing = [path for path in paths.values() if os.path.lexists(path)]
    if existing and not overwrite:
        raise FileExistsError(
            "Sample output already exists: " + ", ".join(existing)
            + ". Set inference.samples.overwrite=true to replace it."
        )
    return paths


PDB_CHAIN_ID = "A"


def _normalize_models(atom23: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(atom23)
    if arr.ndim == 3:
        return arr[None, ...], False
    if arr.ndim == 4:
        return arr, True
    raise ValueError(f"Expected atom tensor with ndim 3 or 4, got {arr.shape}")


def _residue_names_from_aatype4(aatype4: np.ndarray) -> list[str]:
    names = []
    for idx, code in enumerate(np.asarray(aatype4).tolist()):
        if not np.isfinite(code) or int(code) != code:
            raise ValueError(f"Invalid aatype4 code `{code}` at residue {idx + 1}")
        key = int(code)
        if key not in AATYPE4_TO_RESTYPE:
            raise ValueError(f"Unsupported aatype4 code `{code}` at residue {idx + 1} for DuetRNA export.")
        names.append(AATYPE4_TO_RESTYPE[key])
    return names


def write_atom23_to_pdb(
    atom23: np.ndarray,
    aatype4: np.ndarray,
    output_filepath: str,
    *,
    atom_mask: np.ndarray | None = None,
) -> str:
    """Write RNA atom23 coordinates to a PDB file using explicit atom masks.

    ``atom_mask`` may have shape ``(N, 23)`` or ``(models, N, 23)``.
    When omitted, all chemically defined atoms for each nucleotide are written.
    """
    models, is_traj = _normalize_models(atom23)
    if models.shape[-2:] != (23, 3):
        raise ValueError(f"Expected atom23 coordinates ending in (23, 3), got {models.shape}")
    sequence = np.asarray(aatype4)
    if sequence.ndim != 1 or len(sequence) != models.shape[1]:
        raise ValueError("aatype4 must contain one nucleotide code per coordinate residue")
    if not models.shape[0] or not models.shape[1]:
        raise ValueError("Cannot write an empty RNA structure")
    if models.shape[0] > 9999 or models.shape[1] > 9999:
        raise ValueError("PDB model and residue numbers must fit four columns")
    residue_names = _residue_names_from_aatype4(sequence)
    defined_mask = np.array([
        [bool(name) for name in nc.restype_name_to_compact_atom_names[resname]]
        for resname in residue_names
    ], dtype=bool)
    if atom_mask is None:
        present = np.broadcast_to(defined_mask, models.shape[:-1])
    else:
        mask = np.asarray(atom_mask)
        if mask.shape not in (models.shape[1:-1], models.shape[:-1]):
            raise ValueError(f"Atom mask shape {mask.shape} does not match coordinates {models.shape}")
        if not np.isfinite(mask).all() or not np.all((mask == 0) | (mask == 1)):
            raise ValueError("Atom mask must contain only finite zero/one values")
        present = np.broadcast_to(mask.astype(bool), models.shape[:-1]) & defined_mask[None]
    if not np.isfinite(models[present]).all():
        raise ValueError("Present atoms must have finite coordinates")
    if any(int(mask.sum()) + 1 > 99999 for mask in present):
        raise ValueError("PDB atom serial numbers must fit five columns")
    save_path = output_filepath
    if not save_path.endswith(".pdb"):
        save_path += "_traj.pdb" if is_traj else ".pdb"
    save_path = str(Path(save_path))
    os.makedirs(str(Path(save_path).parent), exist_ok=True)

    with open(save_path, "w", encoding="utf-8") as handle:
        for model_idx, model_pos in enumerate(models, start=1):
            atom_index = 1
            handle.write(f"MODEL     {model_idx:4d}\n")
            for res_idx, resname in enumerate(residue_names, start=1):
                atom_names = nc.restype_name_to_compact_atom_names[resname]
                for atom_name_idx, atom_name in enumerate(atom_names):
                    if not atom_name or not present[model_idx - 1, res_idx - 1, atom_name_idx]:
                        continue
                    pos = model_pos[res_idx - 1, atom_name_idx]
                    element = atom_name[0]
                    name = atom_name if len(atom_name) == 4 else f" {atom_name}"
                    handle.write(
                        f"ATOM  {atom_index:5d} {name:<4} {resname:>3} {PDB_CHAIN_ID}{res_idx:4d}    "
                        f"{pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}"
                        f"{1.00:6.2f}{0.00:6.2f}          {element:>2}\n"
                    )
                    atom_index += 1
            handle.write(f"TER   {atom_index:5d}      {residue_names[-1]:>3} {PDB_CHAIN_ID}{len(residue_names):4d}\n")
            atom_index += 1
            handle.write("ENDMDL\n")
        handle.write("END\n")
    return save_path
