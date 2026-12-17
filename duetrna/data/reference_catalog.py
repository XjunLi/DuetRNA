"""Build RNA sequence references from deposited mmCIF entries."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path

import gemmi

from duetrna.data.canonical_rna import cif_string
from duetrna.data.process_rnasolo_canonical import extract_entity_taxonomy, numbered_polymer_references, sha


def extract_references(path):
    """Extract deposited database sequences and consistently numbered polymers."""
    path = Path(path).resolve()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        block = gemmi.cif.read_string(handle.read()).sole_block()
    rna = {cif_string(row[0]) for row in block.find("_entity_poly.", ["entity_id", "type"])
           if "ribonucleotide" in cif_string(row[1]).lower()}
    taxa = extract_entity_taxonomy(block, only_entities=rna)
    records = []
    digest = None
    fields = ["id", "entity_id", "db_name", "db_code", "pdbx_seq_one_letter_code"]
    for row in block.find("_struct_ref.", fields):
        entity = cif_string(row[1])
        sequence = "".join(cif_string(row[4]).split()).upper().replace("T", "U")
        if entity not in rna or len(taxa[entity]) != 1 or not sequence or not set(sequence) <= set("ACGU"):
            continue
        if digest is None:
            digest = sha(path)
        records.append(dict(source_path=str(path), source_sha256=digest,
                            source_ref_id=cif_string(row[0]), source_entity_id=entity,
                            db_name=cif_string(row[2]), db_code=cif_string(row[3]),
                            taxonomy_id=next(iter(taxa[entity])), sequence=sequence))
    return records + numbered_polymer_references(path, block)


def build_reference_catalog(entries, output, *, workers=4):
    """Write deterministic references with paths relative to the catalog."""
    entries, output = Path(entries).resolve(), Path(output).resolve()
    paths = sorted(entries.glob("*.cif.gz"))
    if not paths:
        raise ValueError(f"No mmCIF entries found: {entries}")
    if workers < 1:
        raise ValueError("workers must be positive")
    records = []
    if workers == 1:
        for path in paths:
            records.extend(extract_references(path))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for batch in pool.map(extract_references, paths):
                records.extend(batch)
    records.sort(key=lambda row: (row["db_name"].startswith("PDB"),
                                 row.get("source_kind") != "entity_poly_with_consistent_author_numbering",
                                 row["source_path"], row["db_code"]))
    unique = {}
    for record in records:
        unique.setdefault((record["taxonomy_id"], record["sequence"]), record)
    result = list(unique.values())
    for record in result:
        record["source_path"] = Path(os.path.relpath(record["source_path"], output.parent)).as_posix()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    return {"entries": len(paths), "references": len(result),
            "source_files": len({row["source_path"] for row in result}), "output": str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entries", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(build_reference_catalog(args.entries, args.output, workers=args.workers)))


if __name__ == "__main__":
    main()
