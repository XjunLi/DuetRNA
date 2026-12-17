"""Shared configuration and artifact helpers for extended evaluation."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import tomllib
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from duetrna.sample_run import generated_sample_id, run_structures


TRAJECTORY_MARKERS = ("traj", "trajectory")


def load_toml(path: str | Path) -> tuple[Path, dict[str, Any]]:
    """Load a TOML file and return its resolved path and contents."""
    config_path = Path(path).expanduser().resolve()
    with config_path.open("rb") as handle:
        return config_path, tomllib.load(handle)


def resolve_path(
    value: str | Path | None,
    *,
    base_dir: Path,
    must_exist: bool = False,
) -> Path | None:
    """Expand environment variables and resolve a config-relative path."""
    if value is None or str(value).strip() == "":
        return None
    expanded = Path(os.path.expandvars(os.path.expanduser(str(value))))
    path = expanded if expanded.is_absolute() else base_dir / expanded
    path = path.resolve()
    if must_exist and not path.exists():
        raise FileNotFoundError(path)
    return path


def resolve_executable(value: str | Path, *, base_dir: Path) -> str:
    """Resolve an executable name or a config-relative executable path."""
    raw = os.path.expandvars(os.path.expanduser(str(value))).strip()
    if not raw:
        raise ValueError("Executable cannot be empty")
    if "/" in raw or os.sep in raw or raw.startswith("."):
        candidate = resolve_path(raw, base_dir=base_dir, must_exist=True)
        assert candidate is not None
        if not candidate.is_file():
            raise FileNotFoundError(f"Executable path is not a file: {candidate}")
        if not os.access(candidate, os.X_OK):
            raise PermissionError(f"Executable is not marked executable: {candidate}")
        return str(candidate)
    resolved = shutil.which(raw)
    if resolved is None:
        raise FileNotFoundError(
            f"Required executable '{raw}' is not on PATH. Configure its absolute path."
        )
    return resolved


def canonical_sample_id(value: str | Path) -> str:
    """Normalize a structure path or name to ``<length>_na_sample_<idx>`` when applicable."""
    raw = str(value).strip().replace("\\", "/")
    parent, _, filename = raw.rpartition("/")
    return generated_sample_id(Path(parent) / filename.split(":", 1)[0])


def is_final_pdb(path: Path, excluded_markers: Sequence[str] = TRAJECTORY_MARKERS) -> bool:
    """Return whether a path is a final PDB rather than a saved trajectory."""
    if path.suffix.lower() != ".pdb":
        return False
    stem_lower = path.stem.lower()
    return not any(marker.lower() in stem_lower for marker in excluded_markers)


def discover_pdbs(
    root: str | Path,
    *,
    pattern: str = "**/*.pdb",
    excluded_markers: Sequence[str] = TRAJECTORY_MARKERS,
) -> list[Path]:
    """Discover final structures, using the sample list for generated runs."""
    root_path = Path(root).expanduser().resolve()
    if not root_path.is_dir():
        raise NotADirectoryError(root_path)
    if (root_path / "samples.json").is_file():
        candidates = (
            path for path in run_structures(root_path).values()
            if path.relative_to(root_path).match(pattern)
        )
    else:
        candidates = root_path.glob(pattern)
    paths = sorted(path.resolve() for path in candidates
                   if path.is_file() and is_final_pdb(path, excluded_markers))
    seen: dict[str, Path] = {}
    for path in paths:
        sample_id = canonical_sample_id(path)
        previous = seen.get(sample_id)
        if previous is not None:
            raise ValueError(
                "Structure sample IDs must be unique: "
                f"'{sample_id}' maps to both {previous} and {path}"
            )
        seen[sample_id] = path
    if not paths:
        raise ValueError(f"No final PDB files matched {pattern!r} under {root_path}")
    return paths


def parse_exclude_markers(value: Any) -> tuple[str, ...]:
    """Normalize exclude_markers from TOML arrays or comma/semicolon-separated CSV strings."""
    if value is None:
        return TRAJECTORY_MARKERS
    if isinstance(value, str):
        parts = tuple(part.strip() for part in re.split(r"[,;]", value) if part.strip())
        return parts or TRAJECTORY_MARKERS
    return tuple(str(item) for item in value)


def infer_length_from_name(value: str | Path) -> int | None:
    """Infer a positive RNA length from a structure filename or immediate length_* parent."""
    path = Path(value)
    labeled_patterns = (
        re.compile(r"(?:^|_)length[_-]?(\d+)(?:_|$)", re.IGNORECASE),
        re.compile(r"(?:^|_)len[_-]?(\d+)(?:_|$)", re.IGNORECASE),
    )
    stem_patterns = (re.compile(r"^(\d+)(?:_|$)"), *labeled_patterns)
    for candidate, patterns in (
        (path.stem, stem_patterns),
        (path.parent.name, labeled_patterns),
    ):
        if not candidate:
            continue
        for pattern in patterns:
            match = pattern.search(candidate)
            if match:
                length = int(match.group(1))
                if length > 0:
                    return length
    return None


def training_reference_id(index: int) -> str:
    """Canonical training-reference identifier for US-align manifests."""
    return f"train_{index:07d}"


def parse_tm2_output(text: str) -> float:
    """Parse a single TMscore/US-align -outfmt 2 row and return finite TM2 in [0, 1]."""
    lines = [
        line
        for line in text.splitlines()
        if line.startswith("#PDBchain") or (line.strip() and not line.startswith("#"))
    ]
    rows = list(csv.DictReader(io.StringIO("\n".join(lines)), delimiter="\t"))
    if len(rows) != 1:
        raise ValueError(f"Expected one alignment row, received: {text}")
    try:
        score = float(rows[0]["TM2"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Alignment output has no numeric TM2 value") from exc
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f"Non-finite or out-of-range TM2: {score}")
    return score


def parse_qtmclust_clusters(path: str | Path) -> list[list[str]]:
    """Parse qTMclust's tab-separated, one-cluster-per-line output."""
    clusters: list[list[str]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            members = [column.strip() for column in stripped.split("\t") if column.strip()]
            clusters.append(members)
    return clusters


def validate_qtmclust_membership(
    clusters: Sequence[Sequence[str]],
    expected_names: Sequence[str],
    *,
    normalize_member: Callable[[str], str],
) -> None:
    """Ensure every expected input appears in qTMclust output exactly once."""
    observed = [normalize_member(member) for cluster in clusters for member in cluster]
    if len(observed) != len(expected_names) or len(set(observed)) != len(expected_names):
        raise ValueError(
            "qTMclust output does not contain every input exactly once: "
            f"expected={len(expected_names)}, entries={len(observed)}, "
            f"unique={len(set(observed))}"
        )
    expected = set(expected_names)
    observed_set = set(observed)
    if observed_set != expected:
        missing = sorted(expected - observed_set)
        unexpected = sorted(observed_set - expected)
        raise ValueError(
            "qTMclust membership differs from the explicit input list: "
            f"missing={missing[:5]}, unexpected={unexpected[:5]}"
        )


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_fingerprint(path: str | Path, *, include_sha256: bool = False) -> dict[str, Any]:
    file_path = Path(path).resolve()
    stat = file_path.stat()
    result: dict[str, Any] = {
        "path": str(file_path),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if include_sha256:
        result["sha256"] = sha256_file(file_path)
    return result


def write_json(path: str | Path, value: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_csv(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        output.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv_rows(path: str | Path, *, delimiter: str | None = None) -> list[dict[str, str]]:
    input_path = Path(path)
    if delimiter is None:
        delimiter = "\t" if input_path.suffix.lower() in {".tsv", ".tab"} else ","
    with input_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def load_cases(config: Mapping[str, Any], *, base_dir: Path, table_name: str) -> list[dict[str, Any]]:
    """Load case dictionaries from inline TOML tables or a CSV/TSV file."""
    inline = config.get("cases")
    cases_file_value = config.get("cases_file")
    if inline is not None and cases_file_value is not None:
        raise ValueError(f"{table_name} must use either cases or cases_file, not both")
    if cases_file_value is not None:
        cases_path = resolve_path(cases_file_value, base_dir=base_dir, must_exist=True)
        assert cases_path is not None
        rows = read_csv_rows(cases_path)
        return [
            {key: value for key, value in row.items() if value not in (None, "")}
            for row in rows
        ]
    if not isinstance(inline, list) or not inline:
        raise ValueError(
            f"{table_name} requires at least one inline cases entry or a non-empty cases_file"
        )
    if not all(isinstance(case, Mapping) for case in inline):
        raise TypeError(f"{table_name} cases must be objects")
    return [dict(case) for case in inline]


def flatten_record_container(value: Any) -> list[dict[str, Any]]:
    """Flatten EvalSuite JSON/PT containers into a list of dictionaries."""
    if isinstance(value, list):
        if not all(isinstance(item, Mapping) for item in value):
            raise TypeError("Metric record lists must contain dictionaries")
        return [dict(item) for item in value]
    if isinstance(value, Mapping):
        if "records" in value:
            return flatten_record_container(value["records"])
        flattened: list[dict[str, Any]] = []
        for item in value.values():
            if isinstance(item, list):
                flattened.extend(flatten_record_container(item))
        if flattened:
            return flattened
    raise TypeError("Could not find a list of metric records in the supplied artifact")


def load_records(path: str | Path) -> list[dict[str, Any]]:
    """Load self-consistency records from JSON, JSONL, CSV/TSV, or PyTorch .pt files."""
    input_path = Path(path).expanduser().resolve()
    suffix = input_path.suffix.lower()
    if suffix == ".json":
        return flatten_record_container(read_json(input_path))
    if suffix == ".jsonl":
        rows = []
        with input_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, Mapping):
                    raise TypeError(f"JSONL row {line_number} is not an object")
                rows.append(dict(value))
        return rows
    if suffix in {".csv", ".tsv", ".tab"}:
        return [dict(row) for row in read_csv_rows(input_path)]
    if suffix in {".pt", ".pth"}:
        import torch

        value = torch.load(input_path, map_location="cpu", weights_only=False)
        return flatten_record_container(value)
    raise ValueError(f"Unsupported metric artifact format: {input_path}")


def parse_json_from_stdout(text: str) -> Any:
    """Parse JSON even when an external tool writes a short banner first."""
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        starts = [index for index in (stripped.find("{"), stripped.find("[")) if index >= 0]
        if not starts:
            raise
        start = min(starts)
        end = max(stripped.rfind("}"), stripped.rfind("]"))
        if end < start:
            raise
        return json.loads(stripped[start : end + 1])


def finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"Expected a numeric value, got bool: {value!r}")
    if isinstance(value, str) and not value.strip():
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def mean(values: Iterable[float | int | None]) -> float | None:
    valid = [float(value) for value in values if value is not None]
    return None if not valid else sum(valid) / len(valid)


def sample_std(values: Iterable[float | int | None]) -> float | None:
    valid = [float(value) for value in values if value is not None]
    if len(valid) < 2:
        return None
    center = sum(valid) / len(valid)
    return (sum((value - center) ** 2 for value in valid) / (len(valid) - 1)) ** 0.5
