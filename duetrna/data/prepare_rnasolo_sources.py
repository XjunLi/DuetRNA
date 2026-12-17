"""Prepare complete PDB source entries and deposited RNA sequence references."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import shutil

import gemmi
import requests

from duetrna.data.canonical_rna import CCD
from duetrna.data.process_rnasolo_canonical import (
    comparisons_for, load_reference_catalog, read_reference, read_selected_polymers,
    require_case_sensitive_directory, sample_selections, selected_rna_chains, sha,
    source_metadata_rows, verify_reference,
)
from duetrna.data.reference_catalog import build_reference_catalog


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def download_cif(url, path, expected_sha256=None):
    """Download a complete mmCIF file, or reuse the same cached input."""
    path = Path(path)
    receipt = path.with_suffix(path.suffix + ".json")
    if path.is_file():
        saved = json.loads(receipt.read_text(encoding="utf-8")) if receipt.is_file() else {}
        if saved and saved["url"] != url:
            raise ValueError(f"Cached source URL differs: {path}")
        payload = path.read_bytes()
    else:
        response = requests.get(url, timeout=(20, 90))
        if response.status_code == 404:
            return None
        response.raise_for_status()
        payload = response.content
    digest = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"Downloaded source differs from the dataset manifest: {url}")
    if not gzip.decompress(payload).lstrip().startswith(b"data_"):
        raise ValueError(f"Source is not a compressed mmCIF file: {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(path.suffix + ".part")
        temporary.write_bytes(payload)
        temporary.replace(path)
    record = {"url": url, "sha256": digest, "bytes": len(payload)}
    write_json(receipt, record)
    return record


def major_versions(path):
    """Read deposited major versions; minor revisions share a coordinate version."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        block = gemmi.cif.read_string(handle.read()).sole_block()
    return sorted({int(row[0]) for row in block.find("_pdbx_audit_revision_history.", ["major_revision"])}, reverse=True)


def source_matches(path, samples, raw_dir, ccd, references=()):
    selections = sample_selections(samples)
    chains = read_selected_polymers(path, selections, ccd=ccd, reference_catalog=references)
    matches = {}
    for sample in samples:
        prepared = selected_rna_chains(chains, sample, ccd)
        matches[sample] = verify_reference(read_reference(Path(raw_dir) / f"{sample}.pdb"),
                                          comparisons_for(prepared, ccd))
    return matches


def check_source_version(path, samples, raw_dir, ccd):
    """Record whether one deposited coordinate version represents the sample."""
    try:
        matches = source_matches(path, samples, raw_dir, ccd)
    except ValueError as exc:
        return {"all_samples_match": False, "source_error": str(exc)}
    return {"all_samples_match": all(match["matched"] for match in matches.values()),
            "mismatching_samples": [sample for sample, match in matches.items() if not match["matched"]]}


def prepare_entry(task):
    entry, samples, raw_dir, output, pinned = task
    output = Path(output)
    cache = output / "downloads" / entry
    ccd = CCD(output / "ccd", download=True)
    attempts = []
    if pinned is not None:
        url = pinned["url"]
        candidate = cache / "source.cif.gz"
        receipt = download_cif(url, candidate, pinned["sha256"])
        if receipt is None:
            raise FileNotFoundError(f"Dataset source is unavailable: {url}")
        chosen = candidate
    else:
        url = f"https://files.rcsb.org/download/{entry}.cif.gz"
        chosen = cache / "current.cif.gz"
        receipt = download_cif(url, chosen)
        if receipt is None:
            raise FileNotFoundError(f"PDB entry is unavailable: {url}")
        current_check = check_source_version(chosen, samples, raw_dir, ccd)
        attempts.append({**receipt, **current_check})
        if not current_check["all_samples_match"]:
            for major in major_versions(chosen):
                version_url = ("https://files-versioned.rcsb.org/pdb_versioned/views/all/coordinates/mmcif/"
                               f"{entry[1:3].lower()}/pdb_0000{entry.lower()}/pdb_0000{entry.lower()}_xyz_v{major}.cif.gz")
                candidate = cache / f"major-{major}.cif.gz"
                candidate_receipt = download_cif(version_url, candidate)
                if candidate_receipt is None:
                    attempts.append({"url": version_url, "http_status": 404})
                    continue
                candidate_check = check_source_version(candidate, samples, raw_dir, ccd)
                attempts.append({**candidate_receipt, **candidate_check})
                if candidate_check["all_samples_match"]:
                    chosen, receipt = candidate, candidate_receipt
                    break
    target = output / "entries" / f"{entry}.cif.gz"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    shutil.copyfile(chosen, temporary)
    temporary.replace(target)
    return {"entry": entry, **receipt, "path": f"entries/{entry}.cif.gz", "version_search": attempts}


def inspect_entry(task):
    """Check source identity only after complete RNA lengths are available."""
    entry, samples, raw_dir, output, references = task
    output = Path(output)
    source = output / "entries" / f"{entry}.cif.gz"
    ccd = CCD(output / "ccd", download=True)
    selections = sample_selections(samples)
    chains = read_selected_polymers(source, selections, ccd=ccd, reference_catalog=references)
    records = []
    for sample in samples:
        prepared = selected_rna_chains(chains, sample, ccd)
        lengths = {f"{entry}_{key[0]}_{key[2]}": len(residues) for key, _, residues, _ in prepared}
        raw = Path(raw_dir) / f"{sample}.pdb"
        record = {"sample": sample, "raw_sha256": sha(raw), "chain_lengths": lengths}
        if not any(40 <= length <= 150 for length in lengths.values()):
            record.update(state="excluded", reason="no_chain_in_training_length_range")
        else:
            match = verify_reference(read_reference(raw), comparisons_for(prepared, ccd))
            record.update(state="matched" if match["matched"] else "source_mismatch", source_match=match)
        records.append(record)
    return records


def prepare_sources(metadata, raw_dir, output, *, workers=4, source_manifest=None):
    """Download matching entries, build references, and check the source cohort."""
    metadata, raw_dir, output = Path(metadata).resolve(), Path(raw_dir).resolve(), Path(output).resolve()
    if workers < 1:
        raise ValueError("workers must be positive")
    rows = source_metadata_rows(metadata)
    if not rows:
        raise ValueError("No source samples are within the training scope")
    require_case_sensitive_directory(raw_dir, existing_name=rows[0]["pdb_name"] + ".pdb")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["pdb_name"].split("_")[0]].append(row["pdb_name"])
    output.mkdir(parents=True, exist_ok=True)
    existing = {path.stem.split(".")[0] for path in (output / "entries").glob("*.cif.gz")}
    if existing - grouped.keys():
        raise ValueError("Source output contains entries outside this cohort; choose a new output directory")
    pinned = {}
    if source_manifest is not None:
        manifest = json.loads(Path(source_manifest).read_text(encoding="utf-8"))
        pinned = {row["entry"]: row for row in manifest["sources"]}
        missing = grouped.keys() - pinned.keys()
        if missing:
            raise ValueError(f"Source manifest omits requested entries: {sorted(missing)}")
    tasks = [(entry, samples, str(raw_dir), str(output), pinned.get(entry))
             for entry, samples in sorted(grouped.items())]
    sources = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, record in enumerate(pool.map(prepare_entry, tasks), 1):
            sources.append(record)
            if index % 50 == 0 or index == len(tasks):
                print(json.dumps({"stage": "complete_sources", "entries": index, "total": len(tasks)}), flush=True)
    write_json(output / "sources.json", {"metadata_sha256": sha(metadata), "sources": sources})
    catalog_path = output / "reference_sequences.json"
    catalog = build_reference_catalog(output / "entries", catalog_path, workers=workers)
    references = load_reference_catalog(catalog_path)
    tasks = [(entry, samples, str(raw_dir), str(output), references) for entry, samples in sorted(grouped.items())]
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(inspect_entry, tasks):
            records.extend(batch)
    failures = [row for row in records if row["state"] == "source_mismatch"]
    report = {"state": "failed" if failures else "complete", "source_entries": len(sources),
              "source_samples": len(rows), "samples_by_state": dict(Counter(row["state"] for row in records)),
              "references": catalog["references"], "samples": records}
    write_json(output / "preparation.json", report)
    if failures:
        raise ValueError(f"{len(failures)} in-scope sources do not match deposited coordinates; see {output / 'preparation.json'}")
    return {key: value for key, value in report.items() if key != "samples"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--source-manifest", type=Path, help="Reproduce sources recorded by an existing prepared dataset")
    args = parser.parse_args()
    print(json.dumps(prepare_sources(args.metadata, args.raw_dir, args.output,
                                    workers=args.workers, source_manifest=args.source_manifest)))


if __name__ == "__main__":
    main()
