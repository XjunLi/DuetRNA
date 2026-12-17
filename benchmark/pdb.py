from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from duetrna.sample_run import generated_sample_id, run_structures
from evaluation_analysis.common import is_final_pdb


RNA_RESNAMES = {
    "A": "A",
    "U": "U",
    "G": "G",
    "C": "C",
    "DA": "A",
    "DT": "U",
    "DG": "G",
    "DC": "C",
    "ADE": "A",
    "URA": "U",
    "GUA": "G",
    "CYT": "C",
}


@dataclass(frozen=True)
class Residue:
    index: int
    chain_id: str
    resseq: int
    icode: str
    resname: str
    atoms: dict[str, np.ndarray]

    @property
    def uid(self) -> str:
        suffix = self.icode.strip()
        return f"{self.chain_id}:{self.resseq}{suffix}"


def _parse_atom_line(line: str) -> tuple[str, str, str, int, str, np.ndarray] | None:
    if not (line.startswith("ATOM") or line.startswith("HETATM")):
        return None
    atom_name = line[12:16].strip()
    altloc = line[16:17].strip()
    if altloc not in {"", "A", "1"}:
        return None
    resname_raw = line[17:20].strip()
    resname = RNA_RESNAMES.get(resname_raw)
    if resname is None:
        return None
    chain_id = line[21:22].strip()
    try:
        resseq = int(line[22:26])
        xyz = np.array(
            [float(line[30:38]), float(line[38:46]), float(line[46:54])],
            dtype=np.float64,
        )
    except ValueError as exc:
        raise ValueError(f"Malformed RNA atom record: {line.rstrip()!r}") from exc
    if not np.isfinite(xyz).all():
        raise ValueError(f"Non-finite RNA atom coordinates: {line.rstrip()!r}")
    icode = line[26:27].strip()
    return atom_name, resname, chain_id, resseq, icode, xyz


def read_rna_pdb(path: str | Path) -> list[Residue]:
    """Read RNA atoms from the first model, retaining chain and residue IDs."""
    path = Path(path)
    residues: dict[tuple[str, int, str], dict[str, object]] = {}
    seen_model = False
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if line.startswith("MODEL"):
                if seen_model:
                    break
                seen_model = True
                continue
            if line.startswith("ENDMDL"):
                break
            parsed = _parse_atom_line(line)
            if parsed is None:
                continue
            atom_name, resname, chain_id, resseq, icode, xyz = parsed
            key = (chain_id, resseq, icode)
            rec = residues.setdefault(
                key,
                {
                    "chain_id": chain_id,
                    "resseq": resseq,
                    "icode": icode,
                    "resname": resname,
                    "atoms": {},
                },
            )
            rec["atoms"][atom_name] = xyz

    out = []
    for idx, key in enumerate(sorted(residues, key=lambda x: (x[0], x[1], x[2]))):
        rec = residues[key]
        out.append(
            Residue(
                index=idx,
                chain_id=str(rec["chain_id"]),
                resseq=int(rec["resseq"]),
                icode=str(rec["icode"]),
                resname=str(rec["resname"]),
                atoms=dict(rec["atoms"]),
            )
        )
    return out


def iter_pdb_files(paths: Iterable[str | Path]) -> list[Path]:
    out: list[Path] = []
    for item in paths:
        path = Path(item).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        if path.is_dir():
            if (path / "samples.json").is_file():
                out.extend(run_structures(path).values())
            else:
                out.extend(iter_pdb_files(sorted(path.iterdir())))
        elif is_final_pdb(path):
            out.append(path)
    return sorted(set(out))


def annotation_key(pdb_path: str | Path) -> Path:
    """Locate annotations by run, length and sample index for generated PDBs."""
    path = Path(pdb_path)
    sample_id = generated_sample_id(path)
    if sample_id != path.stem:
        resolved = path.expanduser().resolve()
        return Path(resolved.parent.parent.name) / sample_id
    return Path(sample_id)
