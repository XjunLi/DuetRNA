"""Base-relationship interaction summaries and relation self-consistency (RSC)."""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from .features import RelationRecord


def normalize_folded_sample_id(name: str) -> str:
    """Map RhoFold and Boltz prediction names to generated sample IDs."""
    stem = str(name).removesuffix(".pdb")
    match = re.match(r"^(.+_na_sample_\d+)_(?:seq)?\d+$", stem)
    if match:
        return match.group(1)
    match = re.match(r"^(.+)__seq\d+(?:_model_\d+)?$", stem)
    if match:
        return match.group(1)
    return stem


def relation_summary(
    records: list[RelationRecord],
    *,
    sample_ids: list[str] | None = None,
) -> dict[str, float]:
    """Summarize strict base-pair and stacking interaction counts."""
    pair_count = sum(1 for rec in records if rec.family == "pair")
    stack_count = sum(1 for rec in records if rec.family == "stack")
    out: dict[str, float] = {
        "n_records": float(len(records)),
        "n_pairs": float(pair_count),
        "n_stacks": float(stack_count),
    }
    if sample_ids is not None:
        if not sample_ids or len(set(sample_ids)) != len(sample_ids):
            raise ValueError("sample_ids must be nonempty and unique")
        n_structures = len(sample_ids)
        out["n_structures"] = float(n_structures)
        out["pairs_per_structure"] = pair_count / n_structures
        out["stacks_per_structure"] = stack_count / n_structures
    return out


def relation_self_consistency(
    gen_records: list[RelationRecord],
    folded_records: list[RelationRecord],
    *,
    sample_ids: list[str] | None = None,
) -> dict[str, float]:
    """Compare unordered pair/stack edges using micro precision, recall and F1.

    A complete sample-ID list additionally enables structure counts and macro
    means. Each per-structure metric uses zero for a zero denominator, including
    an empty generated/folded pair; every supplied structure enters the mean.
    """
    folded_sources: dict[str, set[str]] = defaultdict(set)
    for rec in folded_records:
        folded_sources[normalize_folded_sample_id(rec.pdb_name)].add(rec.pdb_name)
    ambiguous = [name for name, sources in folded_sources.items() if len(sources) > 1]
    if ambiguous:
        raise ValueError(
            "Relation self-consistency requires one selected folded structure per generated sample; "
            f"multiple folds supplied for {ambiguous[:5]}"
        )
    cohort = None
    if sample_ids is not None:
        cohort = set(sample_ids)
        if not cohort or len(cohort) != len(sample_ids):
            raise ValueError("RSC sample IDs must be nonempty and unique")
        observed = {normalize_folded_sample_id(rec.pdb_name) for rec in gen_records + folded_records}
        if not observed <= cohort:
            raise ValueError(f"RSC records are outside the supplied cohort: {sorted(observed - cohort)}")

    def keys(records: list[RelationRecord], family: str | None = None) -> set[tuple[str, int, int, str]]:
        out = set()
        for rec in records:
            if rec.family not in {"pair", "stack"}:
                continue
            if family is not None and rec.family != family:
                continue
            a, b = sorted((rec.i, rec.j))
            out.add((normalize_folded_sample_id(rec.pdb_name), a, b, rec.family))
        return out

    metrics = {}
    for family in ("pair", "stack", None):
        a = keys(gen_records, family)
        b = keys(folded_records, family)
        tp = len(a & b)
        precision = tp / max(len(a), 1)
        recall = tp / max(len(b), 1)
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        prefix = "rsc_rel" if family is None else f"rsc_{family}"
        metrics[f"{prefix}_precision"] = float(precision)
        metrics[f"{prefix}_recall"] = float(recall)
        metrics[f"{prefix}_f1"] = float(f1)
        metrics[f"{prefix}_gen_n"] = float(len(a))
        metrics[f"{prefix}_folded_n"] = float(len(b))
        if cohort is not None:
            by_gen: dict[str, set] = defaultdict(set)
            by_fold: dict[str, set] = defaultdict(set)
            for name, i, j, label in a:
                by_gen[name].add((i, j, label))
            for name, i, j, label in b:
                by_fold[name].add((i, j, label))
            per_structure = []
            for name in sorted(cohort):
                generated, folded = by_gen[name], by_fold[name]
                common = len(generated & folded)
                sample_precision = common / max(len(generated), 1)
                sample_recall = common / max(len(folded), 1)
                sample_f1 = 2 * common / max(len(generated) + len(folded), 1)
                per_structure.append((sample_precision, sample_recall, sample_f1))
            means = np.mean(per_structure, axis=0)
            for name, value in zip(("precision", "recall", "f1"), means):
                metrics[f"{prefix}_macro_{name}"] = float(value)
            metrics[f"{prefix}_gen_zero_structures"] = float(sum(not by_gen[name] for name in cohort))
            metrics[f"{prefix}_folded_zero_structures"] = float(sum(not by_fold[name] for name in cohort))
            metrics[f"{prefix}_both_zero_structures"] = float(sum(not by_gen[name] and not by_fold[name] for name in cohort))
            metrics[f"{prefix}_structures"] = float(len(cohort))
    return metrics
