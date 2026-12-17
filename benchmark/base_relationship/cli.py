from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.pdb import iter_pdb_files
from duetrna.sample_run import generated_sample_id
from .fr3d import annotate_pdbs_with_fr3d
from .metrics import normalize_folded_sample_id
from .reference import (
    collect_records,
    evaluate_records,
    load_records_jsonl,
    save_records_jsonl,
)


def _json_float_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_float_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_float_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_float_safe(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(data: dict[str, Any], output: str | Path | None) -> None:
    text = json.dumps(_json_float_safe(data), indent=2, sort_keys=True, allow_nan=False)
    if output is None:
        print(text)
        return
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    print(path)


def _records_from_args(args: argparse.Namespace):
    if args.records:
        return load_records_jsonl(args.records)
    fallback = args.allow_geometry_fallback
    return collect_records(
        args.pdb,
        annotation_dir=args.annotation_dir,
        geometry_fallback=fallback,
        require_annotations=not fallback,
    )


def cmd_annotate_fr3d(args: argparse.Namespace) -> None:
    counts = annotate_pdbs_with_fr3d(
        args.pdb,
        args.output_dir,
        fr3d_root=args.fr3d_root,
        fr3d_script=args.fr3d_script,
        python_cmd=args.python_cmd,
        category=args.category,
        force=args.force,
        workers=args.workers,
        skip_failures=args.skip_failures,
        failure_log=args.failure_log,
    )
    _write_json({"output_dir": str(Path(args.output_dir).expanduser().resolve()), "counts": counts}, args.summary_output)


def cmd_collect(args: argparse.Namespace) -> None:
    records = _records_from_args(args)
    save_records_jsonl(records, args.output)
    print(json.dumps({"output": str(args.output), "n_records": len(records)}, sort_keys=True))


def _rsc_pdb_paths(generated, folded):
    generated_paths = iter_pdb_files(generated)
    folded_paths = iter_pdb_files(folded)
    generated_ids = [generated_sample_id(path) for path in generated_paths]
    folded_ids = [normalize_folded_sample_id(generated_sample_id(path)) for path in folded_paths]
    if not generated_ids or len(generated_ids) != len(set(generated_ids)):
        raise ValueError("RSC requires a nonempty set of uniquely identified generated structures")
    if len(folded_ids) != len(set(folded_ids)):
        raise ValueError("RSC requires one selected folded structure per generated sample")
    missing = sorted(set(generated_ids) - set(folded_ids))
    extra = sorted(set(folded_ids) - set(generated_ids))
    if missing or extra:
        raise ValueError(f"RSC folded cohort differs from generated cohort: missing={missing}, extra={extra}")
    return generated_paths, folded_paths


def cmd_evaluate(args: argparse.Namespace) -> None:
    folded_records = None
    sample_ids = None
    if args.folded_pdb:
        if args.records or not args.pdb:
            raise ValueError("RSC requires --pdb and --folded-pdb, including structures with no interactions")
        generated_paths, folded_paths = _rsc_pdb_paths(args.pdb, args.folded_pdb)
        sample_ids = [generated_sample_id(path) for path in generated_paths]
        fallback = args.allow_geometry_fallback
        records = collect_records(
            generated_paths,
            annotation_dir=args.annotation_dir,
            geometry_fallback=fallback,
            require_annotations=not fallback,
        )
        folded_records = collect_records(
            folded_paths,
            annotation_dir=args.folded_annotation_dir,
            geometry_fallback=fallback,
            require_annotations=not fallback,
        )
    else:
        records = _records_from_args(args)
    out = evaluate_records(records, folded_records=folded_records, sample_ids=sample_ids)
    if folded_records is not None:
        out.update(n_structures=len(generated_paths), n_folded_structures=len(folded_paths))
    _write_json(out, args.output)


def _add_geometry_fallback_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--allow-geometry-fallback",
        action="store_true",
        default=False,
        help="Infer approximate relations from base-plane geometry when annotation files are missing.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmark.base_relationship.cli",
        description="Base relationship evaluation suite for RNA structures.",
    )
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    collect = subparsers.add_parser("collect", help="Convert PDBs plus annotations to relation-record JSONL.")
    collect.add_argument("--pdb", nargs="+", required=True, help="PDB file(s) or directories.")
    collect.add_argument("--annotation-dir", default=None, help="Directory containing FR3D annotations.")
    _add_geometry_fallback_args(collect)
    collect.add_argument("--output", required=True, help="Output JSONL path.")
    collect.set_defaults(func=cmd_collect, records=None)

    annotate = subparsers.add_parser("annotate-fr3d", help="Run FR3D on PDBs and write merged TSV annotations.")
    annotate.add_argument("--pdb", nargs="+", required=True, help="PDB file(s) or directories.")
    annotate.add_argument("--output-dir", required=True, help="Directory for merged *_fr3d.tsv annotations.")
    annotate.add_argument("--fr3d-root", default=None, help="Path to an FR3D checkout (or set FR3D_ROOT).")
    annotate.add_argument("--fr3d-script", default=None, help="Explicit path to NA_pairwise_interactions.py.")
    annotate.add_argument("--python-cmd", default="python", help="Python interpreter for FR3D.")
    annotate.add_argument("--category", default="basepair,stacking", help="Comma-separated FR3D categories.")
    annotate.add_argument("--force", action="store_true", help="Re-run FR3D even when cached annotations match.")
    annotate.add_argument("--workers", type=int, default=1, help="Parallel FR3D worker count.")
    annotate.add_argument("--skip-failures", action="store_true", help="Continue when individual structures fail.")
    annotate.add_argument("--failure-log", default=None, help="Optional TSV path for skipped failures.")
    annotate.add_argument("--summary-output", default=None, help="Optional JSON summary path.")
    annotate.set_defaults(func=cmd_annotate_fr3d)

    evaluate = subparsers.add_parser(
        "evaluate",
        help="Summarize base-pair/stacking interactions and optional relation self-consistency (RSC).",
    )
    evaluate.add_argument("--records", default=None, help="Generated relation-record JSONL.")
    evaluate.add_argument("--pdb", nargs="+", help="Generated PDB file(s) or directories if --records is not used.")
    evaluate.add_argument("--annotation-dir", default=None)
    evaluate.add_argument(
        "--folded-pdb",
        nargs="+",
        help="One selected folded PDB per generated structure for relation self-consistency (RSC); requires --pdb.",
    )
    evaluate.add_argument("--folded-annotation-dir", default=None)
    _add_geometry_fallback_args(evaluate)
    evaluate.add_argument("--output", default=None)
    evaluate.set_defaults(func=cmd_evaluate)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd == "evaluate" and args.records is None and args.pdb is None:
        parser.error("provide either --records or --pdb")
    args.func(args)


if __name__ == "__main__":
    main()
