"""Fold generated RNA sequences with Boltz and score self-consistency."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

from evaluation_analysis.common import (
    canonical_sample_id,
    discover_pdbs,
    infer_length_from_name,
    parse_tm2_output,
    write_json,
)


def read_sequence(path: Path) -> str:
    lines = path.read_text(encoding="utf-8").splitlines()
    if sum(line.startswith(">") for line in lines) != 1:
        raise ValueError(f"Expected one generated sequence in {path}")
    sequence = "".join(line.strip() for line in lines if not line.startswith(">"))
    if not sequence or set(sequence) - set("ACGU"):
        raise ValueError(f"Expected an A/C/G/U RNA sequence in {path}")
    return sequence


def folded_sequence(path: Path) -> str:
    residues = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and line[12:16].strip() == "C3'":
            key = line[21:27]
            if key in residues:
                raise ValueError(f"Duplicate backbone atom in {path}: {key}")
            residues[key] = line[17:20].strip()
    return "".join(residues.values())


def tm_score(binary: Path, generated: Path, predicted: Path) -> float:
    output = subprocess.check_output([
        str(binary), str(generated), str(predicted),
        "-mol", "RNA", "-outfmt", "2",
    ], text=True)
    return parse_tm2_output(output)


def sample_records(root: Path, expected: int | None = None) -> list[dict]:
    paths = discover_pdbs(root)
    if expected is not None and len(paths) != expected:
        raise ValueError(f"Expected {expected} generated samples, found {len(paths)}")
    records = []
    for path in paths:
        sequence = read_sequence(path.with_suffix(".fasta"))
        length = infer_length_from_name(path)
        if length is not None and length != len(sequence):
            raise ValueError(f"Sequence length disagrees with sample identity: {path}")
        if folded_sequence(path) != sequence:
            raise ValueError(f"Generated PDB and FASTA sequences disagree: {path}")
        sample_id = canonical_sample_id(path)
        records.append(dict(sample_id=sample_id, input_id=sample_id + "__seq0",
                            sequence=sequence, length=len(sequence), generated_pdb=str(path)))
    return sorted(records, key=lambda r: (r["length"], r["sample_id"]))


def score_predictions(records: list[dict], folds: Path, binary: Path) -> tuple[list[dict], list[dict]]:
    scores, failures = [], []
    for record in records:
        input_id = record["input_id"]
        predictions = list(folds.glob(f"**/predictions/{input_id}/{input_id}_model_0.pdb"))
        if len(predictions) != 1:
            failures.append(dict(sample_id=record["sample_id"], reason=f"Found {len(predictions)} predictions"))
            continue
        try:
            if folded_sequence(predictions[0]) != record["sequence"]:
                raise ValueError("Predicted residues do not match the requested sequence")
            value = tm_score(binary, Path(record["generated_pdb"]), predictions[0])
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            failures.append(dict(sample_id=record["sample_id"], reason=str(exc)))
            continue
        scores.append(dict(sample_id=record["sample_id"], length=record["length"],
                           scTM=value, valid=value >= 0.45, prediction=str(predictions[0])))
    return scores, failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tmscore", type=Path, required=True, help="Path to the TMscore binary")
    parser.add_argument("--cache", type=Path, default=Path(".cache/boltz"))
    parser.add_argument("--checkpoint", type=Path, help="Boltz weights; defaults to the model's published weights")
    parser.add_argument("--model", choices=("boltz1", "boltz2"), default="boltz1")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--expected", type=int)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--folds", type=Path, help="Existing Boltz output root for --score-only")
    args = parser.parse_args()
    if args.score_only != (args.folds is not None):
        parser.error("Use --score-only and --folds together for saved predictions")
    records = sample_records(args.samples, args.expected)
    if not args.tmscore.is_file():
        raise FileNotFoundError(args.tmscore)
    try:
        boltz_version = importlib.metadata.version("boltz")
    except importlib.metadata.PackageNotFoundError:
        if not args.score_only:
            raise
        boltz_version = None
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(samples=str(args.samples.resolve()), total_cohort=len(records),
                    normalization="TM2", threshold=0.45,
                    generated_sequences_unchanged=True, score_only=args.score_only)
    if args.score_only:
        protocol["folds"] = str(args.folds.resolve())
    else:
        protocol.update(model=args.model, sampling_steps=200, recycling_steps=3,
                        diffusion_samples=1, GS_candidates=1, folding_seed=args.seed,
                        output_format="pdb", implementation_version=boltz_version,
                        template=False, inverse_design=False,
                        weights=str(args.checkpoint) if args.checkpoint else None)
    write_json(args.output / "protocol.json", protocol)
    write_json(args.output / "samples.json", records)
    folds = args.folds if args.score_only else args.output / "folds"
    fold_returncode = None
    if not args.score_only:
        inputs = args.output / "inputs"
        inputs.mkdir()
        for record in records:
            (inputs / (record["input_id"] + ".yaml")).write_text(
                "version: 1\nsequences:\n  - rna:\n      id: A\n      sequence: "
                + record["sequence"] + "\n", encoding="utf-8")
        command = [sys.executable, "-m", "boltz.main", "predict", str(inputs),
                   "--out_dir", str(folds), "--cache", str(args.cache),
                   "--output_format", "pdb", "--model", args.model,
                   "--sampling_steps", "200", "--recycling_steps", "3",
                   "--diffusion_samples", "1", "--seed", str(args.seed),
                   "--devices", "1", "--num_workers", "2", "--preprocessing-threads", "1", "--no_kernels"]
        if args.checkpoint:
            command.extend(["--checkpoint", str(args.checkpoint)])
        write_json(args.output / "command.json", command)
        write_json(args.output / "status.json", dict(stage="folding", started_utc=datetime.now(timezone.utc).isoformat()))
        fold_returncode = subprocess.run(command).returncode
    scores, failures = score_predictions(records, folds, args.tmscore)
    valid = sum(row["valid"] for row in scores)
    summary = dict(expected=len(records), scored=len(scores), failures=len(failures), valid=valid,
                   validity_including_failures=valid / len(records),
                   mean_scTM_scored=sum(r["scTM"] for r in scores) / len(scores) if scores else None,
                   complete=not failures and fold_returncode in (None, 0),
                   folding_returncode=fold_returncode, protocol=protocol)
    write_json(args.output / "per-sample.json", scores)
    write_json(args.output / "failed-samples.json", failures)
    write_json(args.output / "summary.json", summary)
    write_json(args.output / "status.json", dict(stage="complete" if summary["complete"] else "incomplete", **summary))
    print(json.dumps(summary))
    if not summary["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
