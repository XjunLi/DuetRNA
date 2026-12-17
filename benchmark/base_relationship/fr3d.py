from __future__ import annotations

import os
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

from filelock import FileLock

from benchmark.pdb import annotation_key, iter_pdb_files
from evaluation_analysis.common import sha256_file


def find_fr3d_script(fr3d_root: str | Path | None = None, fr3d_script: str | Path | None = None) -> Path:
    if fr3d_script is not None:
        path = Path(fr3d_script)
    else:
        root = Path(fr3d_root or os.environ.get("FR3D_ROOT", ""))
        path = root / "fr3d" / "classifiers" / "NA_pairwise_interactions.py"
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(
            "FR3D NA_pairwise_interactions.py not found. Set FR3D_ROOT or provide fr3d_script. "
            f"Tried: {path}"
        )
    return path


def merge_fr3d_outputs(
    stem: str,
    fr3d_output_dir: Path,
    merged_path: Path,
    *,
    categories: Iterable[str] = ("basepair", "stacking"),
) -> int:
    """Merge FR3D interaction outputs into the three-column TSV format we parse.

    FR3D writes separate files such as ``<stem>_basepair.txt`` and
    ``<stem>_stacking.txt``. The base-relationship parser expects one
    three-column file: unit_id1, relation, unit_id2.
    """
    category_list = tuple(categories)
    if not category_list:
        raise ValueError("categories must be non-empty")
    category_paths = [fr3d_output_dir / f"{stem}_{category}.txt" for category in category_list]
    missing = [path for path in category_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"FR3D did not produce required output file(s) for {stem}: "
            + ", ".join(str(path) for path in missing)
        )
    rows: list[tuple[str, str, str]] = []
    for path in category_paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                fields = line.rstrip("\n").split("\t")
                if len(fields) < 3 or any(not field.strip() for field in fields[:3]):
                    raise ValueError(f"Incomplete FR3D annotation at {path}:{line_number}")
                rows.append((fields[0], fields[1], fields[2]))
    merged_path.parent.mkdir(parents=True, exist_ok=True)
    with merged_path.open("w", encoding="utf-8") as handle:
        for unit1, relation, unit2 in rows:
            handle.write(f"{unit1}\t{relation}\t{unit2}\n")
    return len(rows)


def annotate_pdbs_with_fr3d(
    pdb_paths: Iterable[str | Path],
    output_dir: str | Path,
    *,
    fr3d_root: str | Path | None = None,
    fr3d_script: str | Path | None = None,
    python_cmd: str | Path = "python",
    category: str = "basepair,stacking",
    force: bool = False,
    workers: int = 1,
    skip_failures: bool = False,
    failure_log: str | Path | None = None,
) -> dict[str, int]:
    requested_categories = tuple(part.strip() for part in category.split(",") if part.strip())
    if not requested_categories:
        raise ValueError("category must contain at least one FR3D interaction category")
    normalized_category = ",".join(requested_categories)
    script = find_fr3d_script(fr3d_root=fr3d_root, fr3d_script=fr3d_script)
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pdb_paths = list(pdb_paths)
    pdb_files = iter_pdb_files(pdb_paths)
    if not pdb_files:
        raise RuntimeError(f"No PDB files found for FR3D annotation: {list(pdb_paths)}")

    counts: dict[str, int] = {}
    failures: list[tuple[str, str]] = []
    sources = {}
    for path in pdb_files:
        key = annotation_key(path).as_posix()
        if key in sources:
            raise ValueError(f"Duplicate annotation name {key}: {sources[key]} and {path}")
        sources[key] = path
    classifier_sha256 = sha256_file(script)
    env = os.environ.copy()
    fr3d_pkg_root = str(script.parents[2])
    env["PYTHONPATH"] = fr3d_pkg_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    def annotate_one(pdb_path: Path, tmp_dir: Path) -> tuple[str, int]:
        key = annotation_key(pdb_path)
        merged = output_dir / key.parent / f"{key.name}_fr3d.tsv"
        merged.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(merged) + ".lock"):
            return annotate_locked(pdb_path, key, merged, tmp_dir)

    def annotate_locked(pdb_path: Path, key: Path, merged: Path, tmp_dir: Path) -> tuple[str, int]:
        metadata = merged.with_suffix(".source.json")
        source = dict(pdb_sha256=sha256_file(pdb_path), category=normalized_category,
                      classifier_sha256=classifier_sha256)
        if merged.is_file() and metadata.is_file() and not force:
            saved = json.loads(metadata.read_text(encoding="utf-8"))
            if (all(saved.get(name) == value for name, value in source.items())
                    and saved.get("annotation_sha256") == sha256_file(merged)):
                with merged.open("r", encoding="utf-8") as handle:
                    return key.as_posix(), sum(1 for _ in handle)

        run_dir = tmp_dir / key
        run_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(python_cmd),
            str(script),
            "-c",
            normalized_category,
            "-i",
            str(pdb_path.parent),
            "-o",
            str(run_dir),
            str(pdb_path),
        ]
        proc = subprocess.run(cmd, cwd=str(script.parents[2]), env=env, text=True, capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"FR3D failed for {pdb_path} with exit code {proc.returncode}\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        staged = run_dir / "annotations.tsv"
        count = merge_fr3d_outputs(pdb_path.stem, run_dir, staged, categories=requested_categories)
        if sha256_file(pdb_path) != source["pdb_sha256"]:
            raise RuntimeError(f"PDB changed while FR3D was running: {pdb_path}")
        source["annotation_sha256"] = sha256_file(staged)
        staged_metadata = run_dir / "source.json"
        staged_metadata.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
        os.replace(staged, merged)
        os.replace(staged_metadata, metadata)
        return key.as_posix(), count

    def handle_failure(pdb_path: Path, exc: BaseException) -> None:
        if not skip_failures:
            raise exc
        failures.append((str(pdb_path), str(exc).replace("\n", "\\n")))

    with tempfile.TemporaryDirectory(prefix="fr3d_out_", dir=str(output_dir)) as tmp:
        tmp_dir = Path(tmp)
        if workers <= 1:
            for pdb_path in pdb_files:
                try:
                    stem, count = annotate_one(Path(pdb_path), tmp_dir)
                    counts[stem] = count
                except Exception as exc:
                    handle_failure(Path(pdb_path), exc)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(annotate_one, Path(pdb_path), tmp_dir): Path(pdb_path) for pdb_path in pdb_files}
                for future in as_completed(futures):
                    try:
                        stem, count = future.result()
                        counts[stem] = count
                    except Exception as exc:
                        handle_failure(futures[future], exc)
    if failure_log is not None:
        log_path = Path(failure_log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as handle:
            handle.write("pdb_path\terror\n")
            for pdb_path, error in failures:
                handle.write(f"{pdb_path}\t{error}\n")
    if not counts:
        detail = "" if not failures else f"; failures written to {failure_log}"
        raise RuntimeError(f"FR3D produced no usable annotations for {list(pdb_paths)}{detail}")
    return counts
