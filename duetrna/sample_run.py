"""Manage generation run manifests (samples.json) and validate sampling settings."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from filelock import FileLock
from omegaconf import OmegaConf

from duetrna.data.io import sample_output_paths


def generated_sample_id(path: Path) -> str:
    length = re.fullmatch(r"length_(\d+)", path.parent.name)
    sample = re.fullmatch(r"(?:na_)?sample_(\d+)", path.stem)
    if length and sample:
        return f"{int(length[1])}_na_sample_{int(sample[1])}"
    return path.stem


def _final_structures(root: Path) -> dict[str, Path]:
    structures = {}
    for path in sorted(root.glob("length_*/*.pdb")):
        if not re.fullmatch(r"length_\d+", path.parent.name) or "traj" in path.stem.lower():
            continue
        key = generated_sample_id(path)
        if key == path.stem or key in structures:
            raise ValueError(f"Unrecognized or duplicate generated sample: {path}")
        structures[key] = path
    return structures


def _sample_ids(cfg):
    from duetrna.data.dataset import LengthDataset

    ids = [f"{s['num_res']}_na_sample_{s['sample_id']}" for s in LengthDataset(cfg.inference.samples)]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("A sampling request must contain unique, nonempty sample IDs")
    return sorted(ids)


def _settings(cfg):
    inference = cfg.inference
    return _effective_settings({
        "checkpoint": str(Path(inference.ckpt_path).expanduser().resolve()),
        "ema": bool(inference.use_ema_weights),
        "seed": int(inference.seed),
        "model": OmegaConf.to_container(cfg.model, resolve=True),
        "interpolant": OmegaConf.to_container(inference.interpolant, resolve=True),
    })


def _effective_settings(settings):
    """Represent sampling options by their values after applying defaults."""
    settings = deepcopy(settings)
    settings["checkpoint"] = str(Path(settings["checkpoint"]).expanduser().resolve())
    sampling = settings["interpolant"].setdefault("sampling", {})
    sampling["terminal_glycosidic_projection"] = str(
        sampling.get("terminal_glycosidic_projection", "none")
    ).lower()
    return settings


def _atomic_text(path: Path, contents: str):
    handle = NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(contents)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def generation_run(root: Path, cfg, samples):
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / ".generation.lock", timeout=0):
        manifest = root / "samples.json"
        config = root / "config.yaml"
        ids = _sample_ids(cfg)
        settings = _settings(cfg)
        stat = Path(settings["checkpoint"]).stat()
        request = dict(settings=settings, samples=ids, checkpoint_size=stat.st_size,
                       checkpoint_mtime_ns=stat.st_mtime_ns)
        if manifest.exists():
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            saved["settings"] = _effective_settings(saved["settings"])
            if any(saved.get(key) != value for key, value in request.items()):
                raise FileExistsError(f"Different sampling request in {root}. Choose a new inference.name.")
        elif config.exists() or any(root.glob("length_*")):
            raise FileExistsError(f"Existing generation has no samples.json in {root}. Choose a new inference.name.")
        if set(_final_structures(root)).difference(ids):
            raise FileExistsError(f"Unrelated samples in {root}. Choose a new inference.name.")
        outputs = [sample_output_paths(str(root), s["num_res"], s["sample_id"],
                                       overwrite=bool(cfg.inference.samples.overwrite)) for s in samples]
        _atomic_text(manifest, json.dumps(dict(request, state="generating"), indent=2) + "\n")
        _atomic_text(config, OmegaConf.to_yaml(cfg))
        yield
        for paths in outputs:
            for name in paths.values():
                if not Path(name).is_file() or Path(name).stat().st_size == 0:
                    raise RuntimeError(f"Generation did not produce {name}")
        _atomic_text(manifest, json.dumps(dict(request, state="complete"), indent=2) + "\n")


def _load_completed_manifest(root: Path) -> tuple[dict[str, Path], dict]:
    structures = _final_structures(root)
    saved = json.loads((root / "samples.json").read_text(encoding="utf-8"))
    if saved["state"] != "complete":
        raise ValueError(f"Incomplete generation in {root}")
    expected = saved["samples"]
    if not expected or sorted(expected) != sorted(structures):
        raise ValueError(f"Generated structures disagree with the sample list in {root}")
    return structures, saved


def run_structures(root: Path) -> dict[str, Path]:
    """Read the final structures belonging to a completed generation."""
    structures, _ = _load_completed_manifest(root)
    return structures


def validate_generation_request(root: Path, cfg) -> None:
    """Check that a completed sample collection matches the requested generator."""
    _, saved = _load_completed_manifest(root)
    if saved["samples"] != _sample_ids(cfg):
        raise ValueError(f"Requested sample IDs differ from the completed generation in {root}")
    actual = _effective_settings(saved["settings"])
    expected = _settings(cfg)
    different = [key for key in expected if actual.get(key) != expected[key]]
    if different:
        raise ValueError(f"Requested generation settings differ in {root}: {', '.join(different)}")
