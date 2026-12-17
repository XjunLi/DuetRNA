"""Prepare canonical RNA targets from coordinate-matched mmCIF entries.

The RNAsolo archive is the reference for entry/model/chain selection and source
identity. Complete mmCIF entries supply omitted modifications and polymer indices.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import tempfile
import time

import gemmi
import numpy as np
from scipy.spatial import cKDTree

from duetrna.chemistry.residues import O3_P_BOND_MAX_ANGSTROM, O3_P_BOND_MIN_ANGSTROM
from duetrna.data.canonical_rna import (
    BASES,
    CCD,
    POLICY,
    cif_string,
    normalize_atom_name,
    normalize_observed_atoms,
    pack_chain,
    policy_hash,
    rna_polymer_residues,
)

TAXONOMY_TABLES = (
    ("_entity_src_nat.", "pdbx_ncbi_taxonomy_id"),
    ("_entity_src_gen.", "pdbx_gene_src_ncbi_taxonomy_id"),
    ("_pdbx_entity_src_syn.", "ncbi_taxonomy_id"),
)


def extract_entity_taxonomy(block, *, only_entities=None):
    """Map mmCIF entity IDs to their non-empty NCBI taxonomy IDs."""
    taxa = defaultdict(set)
    for prefix, column in TAXONOMY_TABLES:
        for row in block.find(prefix, ["entity_id", column]):
            entity_id = cif_string(row[0])
            tax_id = cif_string(row[1])
            if tax_id and (only_entities is None or entity_id in only_entities):
                taxa[entity_id].add(tax_id)
    return taxa


def _resolve_parent_base(code, ccd):
    if code in BASES:
        return code
    if ccd is None:
        return None
    return ccd.try_resolve_parent(code)


def sample_selections(samples):
    return {
        (int(sample.split("_")[1]), chain)
        for sample in samples
        for chain in sample.split("_", 2)[2].split("-")
    }


def comparisons_for(prepared, ccd):
    return [
        {
            "residues": [
                dict(
                    residue,
                    atoms=normalize_observed_atoms(residue["comp_id"], residue["atoms"], ccd),
                    source_atoms=normalize_observed_atoms(
                        residue["comp_id"], residue.get("source_atoms", {}), ccd
                    ),
                )
                for residue in chain["residues"]
            ]
        }
        for _, chain, _, _ in prepared
    ]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require_case_sensitive_directory(directory, *, existing_name=None):
    """Verify that directory filenames are case-sensitive (e.g. chain A vs chain a)."""
    directory = Path(directory)
    message = (
        f"Canonical RNA preprocessing requires a case-sensitive filesystem: {directory}. "
        "Use Linux or a case-sensitive WSL volume so chain IDs such as A and a remain distinct."
    )
    if existing_name is not None:
        source = directory / existing_name
        if not source.is_file():
            raise FileNotFoundError(f"Source RNA PDB not found: {source}")
        alternate = source.with_name(source.name.swapcase())
        if alternate.name == source.name:
            raise ValueError(f"Cannot verify filename case sensitivity from {source}")
        if alternate.exists() and alternate.samefile(source):
            raise ValueError(message)
        return
    with tempfile.TemporaryDirectory(
        prefix=".duetrna-case-probe-", dir=directory
    ) as probe:
        marker = Path(probe) / "Aa"
        marker.write_bytes(b"")
        if marker.with_name("aa").exists():
            raise ValueError(message)


def read_reference(path):
    residues = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    if sum(line.startswith("MODEL ") for line in lines) > 1:
        raise ValueError(f"Reference PDB must contain one selected model: {path}")
    for line in lines:
        if line[:6].strip() not in {"ATOM", "HETATM"}:
            continue
        name = normalize_atom_name(line[12:16].strip())
        if name.startswith("H") or name[:1].isdigit():
            continue
        code = line[17:20].strip()
        if code in {"HOH", "WAT", "MG", "NA", "K", "CA", "MN"}:
            continue
        key = (line[21], line[22:26].strip(), line[26], code)
        residue = residues.setdefault(
            key,
            {
                "comp_id": code,
                "atoms": {},
                "occupancies": {},
                "auth_seq_id": key[1],
                "chain": key[0],
            },
        )
        occupancy = float(line[54:60].strip() or 0)
        # Bio.PDB keeps the first alternate location on occupancy ties.
        if name not in residue["atoms"] or occupancy > residue["occupancies"][name]:
            residue["atoms"][name] = np.array(
                [float(line[i : i + 8]) for i in (30, 38, 46)]
            )
            residue["occupancies"][name] = occupancy
    reference = [
        r
        for r in residues.values()
        if "C1'" in r["atoms"]
        or "C4'" in r["atoms"]
        or r["comp_id"] in {"A", "C", "G", "U", "DA", "DC", "DG", "DT"}
    ]
    if not reference:
        raise ValueError(f"Reference PDB contains no RNA coordinates: {path}")
    return reference


def select_chain_conformers(residues):
    """Select one coherent path through deposited residue conformers.

    Rank paths by observed O3'-P connectivity, measured atom coverage,
    conformer consistency, and mean occupancy, in that order.
    """
    ordered = sorted(residues)
    candidates = []
    for seq_id in ordered:
        variants = residues[seq_id]["variants"]
        keys = sorted((code, alt) for code, alt in variants if alt) or sorted(variants)
        options = []
        for code, alt in keys:
            atoms = dict(variants.get((code, ""), {}))
            atoms.update(variants[(code, alt)])
            options.append(
                dict(
                    code=code,
                    alt=alt,
                    atoms=atoms,
                    occupancy=sum(x[0] for x in atoms.values()) / max(1, len(atoms)),
                )
            )
        if not options:
            raise ValueError(f"No conformer at polymer position {seq_id}")
        candidates.append(options)
    if not ordered:
        return {}, dict(method="coherent_deposited_conformer_path", valid_links=0)

    def link(left, right, adjacent):
        if not adjacent or "O3'" not in left["atoms"] or "P" not in right["atoms"]:
            return 0, 0, 0
        d = float(np.linalg.norm(left["atoms"]["O3'"][1] - right["atoms"]["P"][1]))
        switch = bool(left["alt"] and right["alt"] and left["alt"] != right["alt"])
        return int(O3_P_BOND_MIN_ANGSTROM <= d <= O3_P_BOND_MAX_ANGSTROM), 1, -int(switch)

    scores = [(0, 0, len(x["atoms"]), 0, x["occupancy"]) for x in candidates[0]]
    backpointers = []
    for i, options in enumerate(candidates[1:], start=1):
        new_scores = []
        previous = []
        for current in options:
            choices = []
            for j, left in enumerate(candidates[i - 1]):
                valid, measured, switch = link(
                    left, current, ordered[i] == ordered[i - 1] + 1
                )
                s = scores[j]
                choices.append(
                    (
                        s[0] + valid,
                        s[1] + measured,
                        s[2] + len(current["atoms"]),
                        s[3] + switch,
                        s[4] + current["occupancy"],
                    )
                )
            best = max(range(len(choices)), key=choices.__getitem__)
            new_scores.append(choices[best])
            previous.append(best)
        scores = new_scores
        backpointers.append(previous)
    chosen = max(range(len(scores)), key=scores.__getitem__)
    best_score = scores[chosen]
    path = [chosen]
    for previous in reversed(backpointers):
        chosen = previous[chosen]
        path.append(chosen)
    path.reverse()
    selected = {seq_id: candidates[i][path[i]] for i, seq_id in enumerate(ordered)}
    audit = dict(
        method="coherent_deposited_conformer_path",
        valid_links=best_score[0],
        measured_links=best_score[1],
        selected_atoms=best_score[2],
        adjacent_alt_switches=-best_score[3],
        selected_alt_counts=dict(
            Counter(x["alt"] or "shared" for x in selected.values())
        ),
    )
    return selected, audit


def reconcile_known_missing_positions(residues):
    """Reconcile a deposited missing residue inside an identical-base run.

    Use deposited missing-residue records and unique author IDs to order copies
    of the same monomer, preserving observed-residue order and supported bonds.
    Source label IDs stay attached to their source atoms; polymer_seq_id is the
    position in the ordered polymer array.
    """
    result = list(residues)
    changes = []

    def key(row):
        try:
            return int(row["auth_seq_id"]), row.get("insertion_code", "")
        except (KeyError, ValueError, TypeError):
            return None

    def links(rows):
        good, bad = 0, 0
        for left, right in zip(rows, rows[1:]):
            a = left["atoms"].get("O3'")
            b = right["atoms"].get("P")
            if a is None or b is None:
                continue
            d = float(np.linalg.norm(a - b))
            good += int(O3_P_BOND_MIN_ANGSTROM <= d <= O3_P_BOND_MAX_ANGSTROM)
            bad += int(not O3_P_BOND_MIN_ANGSTROM <= d <= O3_P_BOND_MAX_ANGSTROM)
        return good, bad

    start = 0
    while start < len(result):
        end = start + 1
        while end < len(result) and result[end]["comp_id"] == result[start]["comp_id"]:
            end += 1
        group = result[start:end]
        keys = [key(r) for r in group]
        has_missing = any(
            not r["atoms"] and r.get("source_missing_record") for r in group
        )
        if (
            has_missing
            and all(k is not None for k in keys)
            and len(set(keys)) == len(keys)
        ):
            proposed = sorted(group, key=key)
            observed = [r["label_seq_id"] for r in group if r["atoms"]]
            proposed_observed = [r["label_seq_id"] for r in proposed if r["atoms"]]
            before = [r["label_seq_id"] for r in group]
            after = [r["label_seq_id"] for r in proposed]
            if before != after and observed == proposed_observed:
                lo = max(0, start - 1)
                hi = min(len(result), end + 1)
                candidate = result[:start] + proposed + result[end:]
                old_good, old_bad = links(result[lo:hi])
                new_good, new_bad = links(candidate[lo:hi])
                if new_good >= old_good and new_bad < old_bad:
                    changes.append(
                        dict(
                            method="explicit_missing_residue_within_identical_monomer_run",
                            first_array_index=start,
                            last_array_index=end - 1,
                            comp_id=group[0]["comp_id"],
                            source_label_order_before=before,
                            source_label_order_after=after,
                            supported_links_before=old_good,
                            supported_links_after=new_good,
                            outlier_links_before=old_bad,
                            outlier_links_after=new_bad,
                            missing_evidence=[
                                r["source_missing_record"]
                                for r in group
                                if not r["atoms"]
                            ],
                        )
                    )
                    result = candidate
        start = end
    for i, residue in enumerate(result):
        residue["polymer_seq_id"] = i + 1
    return result, changes


def _restore_by_author_offset(residues, references, ccd=None):
    """Insert missing sequence positions when a reference matches at one unique constant author-number offset.

    Inserted positions carry empty atom dicts (zero masks). Returns unchanged
    residues if author IDs are missing/have insertion codes or if the alignment
    is not unique across references.
    """
    if not references:
        return residues, dict(state="no_reference_sequence")
    numbered = []
    for row in residues:
        if row.get("insertion_code") or row.get("auth_seq_id") is None:
            return residues, dict(
                state="not_resolved",
                reason="Insertion codes or unknown author IDs need an explicit sequence alignment",
            )
        try:
            number = int(row["auth_seq_id"])
        except (ValueError, TypeError):
            return residues, dict(
                state="not_resolved",
                reason="Insertion codes or unknown author IDs need an explicit sequence alignment",
            )
        parent = _resolve_parent_base(row["comp_id"], ccd)
        if parent not in BASES:
            return residues, dict(
                state="not_resolved",
                reason="A deposited monomer has no unambiguous canonical parent",
            )
        numbered.append((number, parent, row))
    if len({x[0] for x in numbered}) != len(numbered):
        return residues, dict(
            state="not_resolved",
            reason="Repeated author numbers require insertion-aware mapping",
        )
    if sum(bool(x[2]["atoms"]) for x in numbered) < 20:
        return residues, dict(
            state="not_resolved",
            reason="Fewer than 20 observed residues support the reference mapping",
        )
    first, last = min(x[0] for x in numbered), max(x[0] for x in numbered)
    if last - first + 1 <= len(residues):
        return residues, dict(state="no_missing_reference_span")
    candidates = {}
    for reference in references:
        sequence = "".join(reference["sequence"].split()).upper().replace("T", "U")
        if not sequence or not set(sequence) <= {"A", "C", "G", "U"}:
            continue
        matches = []
        for offset in range(last - len(sequence), first):
            if all(sequence[n - offset - 1] == parent for n, parent, _ in numbered):
                matches.append((sequence[first - offset - 1 : last - offset], offset))
        for span, offset in matches:
            candidates.setdefault(span, []).append(
                dict(
                    reference,
                    matched_author_offset=offset,
                    unique_alignment_within_reference=len(matches) == 1,
                )
            )
    if len(candidates) != 1:
        return residues, dict(
            state="not_resolved",
            reason="No unique exact reference completion",
            candidate_completions=len(candidates),
        )
    span, sources = next(iter(candidates.items()))
    unique_sources = [r for r in sources if r["unique_alignment_within_reference"]]
    if not unique_sources:
        return residues, dict(
            state="not_resolved",
            reason="Repeated sequence permits multiple mappings within every reference",
        )
    # Different flanking sequences can shift the numbering of the same RNA span.
    selected_reference = min(
        unique_sources,
        key=lambda r: (
            r.get("origin") != "same_entry_struct_ref",
            r.get("db_name", "PDB").startswith("PDB"),
            r.get("source_path", ""),
            r["matched_author_offset"],
        ),
    )
    offset = selected_reference["matched_author_offset"]
    for (left_n, _, left), (right_n, _, right) in zip(numbered, numbered[1:]):
        if right_n <= left_n:
            return residues, dict(
                state="not_resolved", reason="Observed author order is not monotone"
            )
        if right_n == left_n + 1:
            continue
        la = (
            normalize_observed_atoms(left["comp_id"], left["atoms"], ccd)
            if ccd
            else left["atoms"]
        )
        ra = (
            normalize_observed_atoms(right["comp_id"], right["atoms"], ccd)
            if ccd
            else right["atoms"]
        )
        if (
            "O3'" in la
            and "P" in ra
            and O3_P_BOND_MIN_ANGSTROM <= np.linalg.norm(la["O3'"] - ra["P"]) <= O3_P_BOND_MAX_ANGSTROM
        ):
            return residues, dict(
                state="not_resolved",
                reason="Observed covalent link contradicts reference-gap interpretation",
            )
    by_number = {n: row for n, _, row in numbered}
    result = []
    inserted = []
    for number, code in zip(range(first, last + 1), span):
        if number in by_number:
            row = dict(by_number[number])
        else:
            row = dict(
                label_seq_id=-1,
                comp_id=code,
                atoms={},
                auth_seq_id=None,
                insertion_code="",
                source_missing_record=None,
                position_origin="unobserved_reference_sequence_position",
            )
            inserted.append(
                dict(
                    polymer_seq_id=len(result) + 1,
                    reference_seq_id=number - offset,
                    comp_id=code,
                )
            )
        row["polymer_seq_id"] = len(result) + 1
        row["reference_seq_id"] = number - offset
        result.append(row)
    audit = dict(
        state="restored",
        method="unique_reference_sequence_and_author_offset",
        author_offset=offset,
        all_deposited_residues_matched=len(numbered),
        observed_residues_matched=sum(bool(x[2]["atoms"]) for x in numbered),
        old_positions=len(residues),
        new_positions=len(result),
        inserted_positions=inserted,
        references=sources,
        selected_reference=selected_reference,
        coordinate_policy="All deposited coordinates preserved; inserted positions have zero atom/frame masks",
    )
    return result, audit


def _restore_by_sequence_blocks(residues, references, ccd=None):
    """Align continuous observed blocks split at long O3'-P gaps when author numbering is unsuitable.

    Requires a unique exact completed sequence and relative residue placement
    across all eligible references; ambiguous alignments leave residues unchanged.
    """
    sequence = []
    atoms = []
    for row in residues:
        code = row["comp_id"]
        parent = _resolve_parent_base(code, ccd)
        if parent not in BASES:
            return residues, dict(
                state="not_resolved",
                reason="Unknown monomer prevents exact block alignment",
            )
        sequence.append(parent)
        atoms.append(
            normalize_observed_atoms(code, row["atoms"], ccd) if ccd else row["atoms"]
        )
    if sum(bool(x) for x in atoms) < 20:
        return residues, dict(
            state="not_resolved", reason="Fewer than 20 observed residues"
        )
    cuts = [0]
    for i, (left, right) in enumerate(zip(atoms, atoms[1:])):
        if (
            "O3'" in left
            and "P" in right
            and np.linalg.norm(left["O3'"] - right["P"]) > O3_P_BOND_MAX_ANGSTROM
        ):
            cuts.append(i + 1)
    if len(cuts) == 1:
        return residues, dict(
            state="not_resolved",
            reason="No measured long contact supports an unobserved gap",
        )
    cuts.append(len(residues))
    blocks = ["".join(sequence[a:b]) for a, b in zip(cuts, cuts[1:])]
    completions = {}
    for reference in references:
        # PDB self-references may omit unmodeled residues.
        if (
            reference.get("db_name", "PDB").startswith("PDB")
            and reference.get("source_kind")
            != "entity_poly_with_consistent_author_numbering"
        ):
            continue
        text = "".join(reference["sequence"].split()).upper().replace("T", "U")
        if not text or not set(text) <= {"A", "C", "G", "U"}:
            continue
        locations = []
        for block in blocks:
            hits = []
            start = 0
            while True:
                pos = text.find(block, start)
                if pos < 0:
                    break
                hits.append(pos)
                start = pos + 1
            if not hits:
                break
            locations.append(hits)
        if len(locations) != len(blocks):
            continue
        paths = []
        failed = set()

        def visit(i, minimum, path):
            if len(paths) > 1:
                return
            if i == len(blocks):
                paths.append(path)
                return
            if (i, minimum) in failed:
                return
            before = len(paths)
            remaining = sum(len(b) for b in blocks[i:])
            for pos in locations[i]:
                if pos < minimum:
                    continue
                if pos + remaining > len(text):
                    break
                visit(i + 1, pos + len(blocks[i]), path + [pos])
                if len(paths) > 1:
                    return
            if len(paths) == before:
                failed.add((i, minimum))

        visit(0, 0, [])
        if len(paths) > 1:
            return residues, dict(
                state="not_resolved",
                reason="Multiple exact placements of continuous blocks in a verified reference",
                ambiguous_reference=reference,
            )
        if not paths:
            continue
        path = paths[0]
        start = path[0]
        end = path[-1] + len(blocks[-1])
        placement = tuple(
            pos - start + j
            for pos, block in zip(path, blocks)
            for j in range(len(block))
        )
        key = (text[start:end], placement)
        completions.setdefault(key, []).append(
            dict(
                reference,
                reference_start=start + 1,
                source_residue_reference_positions=[x + start + 1 for x in placement],
            )
        )
    if len(completions) != 1:
        return residues, dict(
            state="not_resolved",
            reason="No unique exact block completion",
            candidate_completions=len(completions),
        )
    (span, placement), sources = next(iter(completions.items()))
    if len(span) == len(residues):
        return residues, dict(
            state="not_resolved",
            reason="Exact references contain no missing internal sequence",
        )
    selected = sources[0]
    by_position = {p: row for p, row in zip(placement, residues)}
    result = []
    inserted = []
    for i, code in enumerate(span):
        if i in by_position:
            row = dict(by_position[i])
        else:
            row = dict(
                label_seq_id=-1,
                comp_id=code,
                atoms={},
                auth_seq_id=None,
                insertion_code="",
                source_missing_record=None,
                position_origin="unobserved_reference_sequence_position",
            )
            inserted.append(
                dict(
                    polymer_seq_id=i + 1,
                    reference_seq_id=selected["reference_start"] + i,
                    comp_id=code,
                )
            )
        row["polymer_seq_id"] = i + 1
        row["reference_seq_id"] = selected["reference_start"] + i
        result.append(row)
    return result, dict(
        state="restored",
        method="unique_exact_continuous_sequence_block_alignment",
        old_positions=len(residues),
        new_positions=len(result),
        all_deposited_residues_matched=len(residues),
        observed_residues_matched=sum(bool(r["atoms"]) for r in residues),
        source_block_boundaries=cuts,
        source_residue_new_positions=[p + 1 for p in placement],
        inserted_positions=inserted,
        references=sources,
        selected_reference=selected,
        coordinate_policy="All deposited coordinates and normal covalent adjacencies preserved; inserted positions have zero masks",
    )


def restore_reference_positions(residues, references, ccd=None):
    restored, audit = _restore_by_author_offset(residues, references, ccd)
    if audit["state"] == "restored" or not references:
        return restored, audit
    aligned, alignment_audit = _restore_by_sequence_blocks(residues, references, ccd)
    if alignment_audit["state"] == "restored":
        alignment_audit["author_alignment"] = audit
        return aligned, alignment_audit
    audit["block_alignment"] = alignment_audit
    return residues, audit


def share_entity_reference_completions(chains, ccd=None):
    """Share a sequence placement between copies of the same deposited entity.

    Match all source labels and monomer identities to a unique placement,
    retaining each copy's observed coordinates and supported bonds.
    """
    donors = [
        (key, chain)
        for key, chain in chains.items()
        if chain["reference_restoration"]["state"] == "restored"
    ]

    def parent(row):
        return _resolve_parent_base(row["comp_id"], ccd)

    for key, target in chains.items():
        if target["reference_restoration"]["state"] == "restored":
            continue
        rows = target["residues"]
        labels = [r["label_seq_id"] for r in rows]
        proposals = {}
        for donor_key, donor in donors:
            if donor["entity_id"] != target["entity_id"]:
                continue
            source = donor["residues"]
            lookup = {
                r["label_seq_id"]: i
                for i, r in enumerate(source)
                if r["label_seq_id"] >= 0
            }
            if any(label not in lookup for label in labels):
                continue
            positions = [lookup[label] for label in labels]
            if any(a >= b for a, b in zip(positions, positions[1:])):
                continue
            if any(
                parent(row) is None or parent(row) != parent(source[pos])
                for row, pos in zip(rows, positions)
            ):
                continue
            conflict = False
            for i, (left, right) in enumerate(zip(rows, rows[1:])):
                if positions[i + 1] == positions[i] + 1:
                    continue
                la = (
                    normalize_observed_atoms(left["comp_id"], left["atoms"], ccd)
                    if ccd
                    else left["atoms"]
                )
                ra = (
                    normalize_observed_atoms(right["comp_id"], right["atoms"], ccd)
                    if ccd
                    else right["atoms"]
                )
                if (
                    "O3'" in la
                    and "P" in ra
                    and O3_P_BOND_MIN_ANGSTROM <= np.linalg.norm(la["O3'"] - ra["P"]) <= O3_P_BOND_MAX_ANGSTROM
                ):
                    conflict = True
                    break
            if conflict:
                continue
            start, end = positions[0], positions[-1] + 1
            placement = tuple(p - start for p in positions)
            span = source[start:end]
            if len(span) == len(rows):
                continue
            if any(
                r["label_seq_id"] >= 0 and r["label_seq_id"] not in labels for r in span
            ):
                continue
            signature = (tuple(parent(r) for r in span), placement)
            proposals.setdefault(signature, (donor_key, donor, span, placement))
        if len(proposals) != 1:
            continue
        donor_key, donor, span, placement = next(iter(proposals.values()))
        by_position = {p: r for p, r in zip(placement, rows)}
        result = []
        inserted = []
        for i, reference_residue in enumerate(span):
            if i in by_position:
                row = dict(by_position[i])
            else:
                row = dict(
                    label_seq_id=-1,
                    comp_id=reference_residue["comp_id"],
                    atoms={},
                    auth_seq_id=None,
                    insertion_code="",
                    source_missing_record=None,
                    position_origin="unobserved_reference_sequence_position",
                )
                inserted.append(
                    dict(
                        polymer_seq_id=i + 1,
                        reference_seq_id=reference_residue.get("reference_seq_id"),
                        comp_id=row["comp_id"],
                    )
                )
            row.update(
                polymer_seq_id=i + 1, reference_seq_id=reference_residue.get("reference_seq_id")
            )
            result.append(row)
        target["residues"] = result
        target["reference_restoration"] = dict(
            state="restored",
            method="same_entity_unique_reference_completion",
            donor_model_author_label_chain=list(donor_key),
            donor_reference_restoration=donor["reference_restoration"],
            target_prior_attempt=target["reference_restoration"],
            old_positions=len(rows),
            new_positions=len(result),
            observed_residues_matched=sum(bool(r["atoms"]) for r in rows),
            all_deposited_residues_matched=len(rows),
            inserted_positions=inserted,
            source_residue_new_positions=[p + 1 for p in placement],
            references=donor["reference_restoration"]["references"],
            selected_reference=donor["reference_restoration"]["selected_reference"],
            coordinate_policy="Same-entity sequence evidence only; every target coordinate and normal covalent adjacency preserved",
        )


def numbered_polymer_references(path, block):
    """Extract sequence references with a constant author-to-polymer index offset."""
    rna = {
        cif_string(r[0]): "".join(cif_string(r[2]).split()).upper().replace("T", "U")
        for r in block.find(
            "_entity_poly.", ["entity_id", "type", "pdbx_seq_one_letter_code_can"]
        )
        if "ribonucleotide" in cif_string(r[1]).lower()
    }
    taxa = extract_entity_taxonomy(block)
    schemes = defaultdict(list)
    for row in block.find(
        "_pdbx_poly_seq_scheme.",
        ["asym_id", "entity_id", "seq_id", "auth_seq_num", "pdb_ins_code"],
    ):
        if cif_string(row[1]) in rna:
            schemes[(cif_string(row[1]), cif_string(row[0]))].append(
                [cif_string(x) for x in row]
            )
    records = []
    digest = None
    seen = set()
    for (eid, chain), rows in schemes.items():
        sequence = rna[eid]
        if (
            eid in seen
            or len(sequence) < 20
            or not set(sequence) <= {"A", "C", "G", "U"}
            or len(taxa[eid]) != 1
        ):
            continue
        if sorted(int(r[2]) for r in rows) != list(range(1, len(sequence) + 1)):
            continue
        if any(r[4] for r in rows):
            continue
        known = []
        for r in rows:
            try:
                known.append((int(r[2]), int(r[3])))
            except ValueError:
                pass
        if len(known) < 20 or len({b - a for a, b in known}) != 1:
            continue
        if digest is None:
            digest = sha(path)
        records.append(
            dict(
                source_path=str(path),
                source_sha256=digest,
                source_entity_id=eid,
                source_label_chain=chain,
                source_kind="entity_poly_with_consistent_author_numbering",
                taxonomy_id=next(iter(taxa[eid])),
                sequence=sequence,
                source_author_offset=known[0][1] - known[0][0],
                numbered_positions=len(known),
                db_name="PDB_ENTITY",
                db_code=f"{Path(path).name.split('.')[0]}/{eid}",
            )
        )
        seen.add(eid)
    return records


def load_reference_catalog(path):
    if path is None:
        return []
    path = Path(path).resolve()
    records = json.loads(path.read_text(encoding="utf-8"))
    for record in records:
        source = Path(record["source_path"])
        if not source.is_absolute():
            source = path.parent / source
        record["source_path"] = str(source.resolve())
    polymer_sources = {
        Path(r["source_path"])
        for r in records
        if r.get("source_kind") == "entity_poly_with_consistent_author_numbering"
    }
    sources = {}
    for record in records:
        source = Path(record["source_path"])
        if source not in sources:
            with gzip.open(source, "rt", encoding="utf-8") as handle:
                block = gemmi.cif.read_string(handle.read()).sole_block()
            refs = [
                [cif_string(x) for x in row]
                for row in block.find(
                    "_struct_ref.",
                    [
                        "id",
                        "entity_id",
                        "db_name",
                        "db_code",
                        "pdbx_seq_one_letter_code",
                    ],
                )
            ]
            taxa = extract_entity_taxonomy(block)
            sources[source] = (
                sha(source),
                refs,
                taxa,
                numbered_polymer_references(source, block)
                if source in polymer_sources
                else [],
            )
        digest, refs, taxa, polymers = sources[source]
        if digest != record["source_sha256"]:
            raise ValueError(f"Reference source changed: {source}")
        if record.get("source_kind") == "entity_poly_with_consistent_author_numbering":
            if record not in polymers:
                raise ValueError(
                    "Polymer reference sequence or numbering evidence does not match source"
                )
            continue
        matches = [
            r
            for r in refs
            if r[0] == record["source_ref_id"] and r[1] == record["source_entity_id"]
        ]
        if len(matches) != 1:
            raise ValueError("Reference catalog does not identify one source reference")
        row = matches[0]
        if row[2] != record["db_name"] or row[3] != record["db_code"]:
            raise ValueError("Reference accession does not match source")
        if "".join(row[4].split()).upper().replace("T", "U") != record["sequence"]:
            raise ValueError("Reference sequence does not match source")
        if str(record["taxonomy_id"]) not in taxa[record["source_entity_id"]]:
            raise ValueError("Reference taxonomy does not match source")
    return records


def read_selected_polymers(path, selections, *, ccd=None, reference_catalog=()):
    """Read selected author chains/models while retaining label_seq_id gaps."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        block = gemmi.cif.read_string(handle.read()).sole_block()
    source_sha256 = sha(path)
    entity_types = {
        cif_string(r[0]): cif_string(r[1]).lower()
        for r in block.find("_entity_poly.", ["entity_id", "type"])
    }
    sequences = defaultdict(dict)
    for row in block.find("_entity_poly_seq.", ["entity_id", "num", "mon_id"]):
        entity, number, code = cif_string(row[0]), int(row[1]), cif_string(row[2])
        sequences[entity].setdefault(number, set()).add(code)
    references = defaultdict(list)
    for row in block.find(
        "_struct_ref.",
        ["id", "entity_id", "db_name", "db_code", "pdbx_seq_one_letter_code"],
    ):
        if "ribonucleotide" not in entity_types.get(cif_string(row[1]), ""):
            continue
        sequence = cif_string(row[4])
        if sequence:
            references[cif_string(row[1])].append(
                dict(
                    origin="same_entry_struct_ref",
                    source_ref_id=cif_string(row[0]),
                    source_path=str(path),
                    source_sha256=source_sha256,
                    db_name=cif_string(row[2]),
                    db_code=cif_string(row[3]),
                    sequence=sequence,
                )
            )
    taxa = extract_entity_taxonomy(block)
    for entity, tax_ids in taxa.items():
        if len(tax_ids) == 1:
            references[entity].extend(
                dict(record, origin="verified_same_taxonomy_reference_catalog")
                for record in reference_catalog
                if str(record["taxonomy_id"]) in tax_ids
            )
    missing_records = {}
    missing_columns = [
        "PDB_model_num",
        "auth_asym_id",
        "label_asym_id",
        "label_seq_id",
        "label_comp_id",
        "auth_seq_id",
        "PDB_ins_code",
    ]
    for row in block.find("_pdbx_unobs_or_zero_occ_residues.", missing_columns):
        values = [cif_string(x) for x in row]
        if not values[0] or not values[3]:
            continue
        if (int(values[0]), values[1]) not in selections:
            continue
        missing_key = (int(values[0]), values[1], values[2], int(values[3]))
        if missing_key in missing_records:
            raise ValueError(f"Duplicate missing-residue record: {missing_key}")
        missing_records[missing_key] = dict(zip(missing_columns, values))
    columns = [
        "auth_asym_id",
        "pdbx_PDB_model_num",
        "label_asym_id",
        "label_entity_id",
        "label_seq_id",
        "label_comp_id",
        "auth_seq_id",
        "pdbx_PDB_ins_code",
        "label_atom_id",
        "label_alt_id",
        "occupancy",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
        "type_symbol",
    ]
    chains = {}
    for row in block.find("_atom_site.", columns):
        auth_chain, model = cif_string(row[0]), int(row[1])
        if (model, auth_chain) not in selections or row[4] in {".", "?"}:
            continue
        entity = cif_string(row[3])
        if "ribonucleotide" not in entity_types.get(entity, ""):
            continue
        label_chain, seq_id = cif_string(row[2]), int(row[4])
        chain = chains.setdefault(
            (model, auth_chain, label_chain),
            {"entity_id": entity, "residues": {}, "sequence": sequences[entity]},
        )
        residue = chain["residues"].setdefault(
            seq_id,
            {
                "label_seq_id": seq_id,
                "auth_seq_id": cif_string(row[6]),
                "insertion_code": cif_string(row[7]),
                "variants": defaultdict(dict),
                "source_atoms": defaultdict(list),
            },
        )
        atom, code, alt = (
            normalize_atom_name(cif_string(row[8])),
            cif_string(row[5]),
            cif_string(row[9]),
        )
        if cif_string(row[14]) in {"H", "D"}:
            continue
        occupancy = float(row[10]) if row[10] not in {"?", "."} else 1.0
        coord = np.array([float(row[i]) for i in (11, 12, 13)], dtype=np.float64)
        if not np.isfinite(coord).all():
            continue
        # Keep zero-occupancy finite coordinates (some cryo-EM entries report occupancy=0.0).
        residue["source_atoms"][atom].append(coord)
        residue["variants"][(code, alt)][atom] = (occupancy, coord)
    for key, chain in chains.items():
        for seq_id, residue in chain["residues"].items():
            if not residue["variants"]:
                codes = chain["sequence"].get(seq_id, set())
                if len(codes) != 1:
                    raise ValueError(
                        f"No usable heavy atoms and ambiguous sequence at {key}/{seq_id}"
                    )
                residue["variants"][(next(iter(codes)), "")] = {}
        selected_conformers, chain["conformer_selection"] = select_chain_conformers(
            chain["residues"]
        )
        final = []
        for seq_id in range(min(chain["residues"]), max(chain["residues"]) + 1):
            if seq_id not in chain["residues"]:
                codes = chain["sequence"].get(seq_id, set())
                if len(codes) != 1:
                    raise ValueError(
                        f"Ambiguous or absent sequence identity at {key}/{seq_id}: {codes}"
                    )
                missing = missing_records.get((*key, seq_id))
                code = next(iter(codes))
                if missing and missing["label_comp_id"] != code:
                    raise ValueError(
                        f"Missing-residue identity conflicts with sequence at {key}/{seq_id}"
                    )
                final.append(
                    {
                        "label_seq_id": seq_id,
                        "comp_id": code,
                        "atoms": {},
                        "auth_seq_id": missing["auth_seq_id"] if missing else None,
                        "insertion_code": missing["PDB_ins_code"] if missing else "",
                        "source_missing_record": missing,
                    }
                )
                continue
            residue = chain["residues"][seq_id]
            residue.pop("variants")
            selected = selected_conformers[seq_id]
            code, alt, chosen = selected["code"], selected["alt"], selected["atoms"]
            residue.update(
                comp_id=code,
                atoms={name: value[1] for name, value in chosen.items()},
                selected_alt_id=alt,
            )
            final.append(residue)
        chain["residues"], chain["sequence_reconciliation"] = (
            reconcile_known_missing_positions(final)
        )
        chain["residues"], chain["reference_restoration"] = restore_reference_positions(
            chain["residues"], references[chain["entity_id"]], ccd
        )
    share_entity_reference_completions(chains, ccd)
    return chains


def verify_reference(reference, chains, tolerance=0.011):
    """Verify that every coordinate in the RNAsolo reference PDB matches a coordinate in the mmCIF entry."""
    if not reference:
        return {
            "matched": False,
            "reference_residues": 0,
            "matched_residues": 0,
            "matched_atoms": 0,
            "max_coordinate_delta_A": 0.0,
            "errors": [{"reason": "empty_reference"}],
        }
    originals = [
        r
        for chain in chains
        for r in chain["residues"]
        if r.get("source_atoms", r["atoms"])
    ]
    source_atoms = [
        r.get("source_atoms", {a: [xyz] for a, xyz in r["atoms"].items()})
        for r in originals
    ]
    indices = {}
    for atom in {a for r in reference for a in r["atoms"]}:
        candidates = [
            (i, xyz)
            for i, atoms in enumerate(source_atoms)
            for xyz in atoms.get(atom, [])
        ]
        if candidates:
            indices[atom] = (
                [i for i, xyz in candidates],
                cKDTree(np.array([xyz for i, xyz in candidates])),
            )
    candidates_by_reference, errors, max_delta, atom_count = {}, [], 0.0, 0
    for i, residue in enumerate(reference):
        anchors = [
            a
            for a in ("C4'", "C3'", "C1'", "P", "N9", "N1")
            if a in residue["atoms"] and a in indices
        ]
        if not anchors:
            anchors = [a for a in residue["atoms"] if a in indices]
        if not anchors:
            errors.append({"reference_index": i, "reason": "no_coordinate_anchor"})
            continue
        atom = anchors[0]
        ids, tree = indices[atom]
        candidate_indices = tree.query_ball_point(residue["atoms"][atom], tolerance)
        valid = []
        for candidate_index in set(ids[index] for index in candidate_indices):
            candidate = source_atoms[candidate_index]
            missing = [a for a in residue["atoms"] if a not in candidate]
            common = [a for a in residue["atoms"] if a in candidate]
            difference = max(
                (
                    float(
                        np.min(
                            np.linalg.norm(
                                residue["atoms"][a] - np.asarray(candidate[a]), axis=-1
                            )
                        )
                    )
                    for a in common
                ),
                default=float("inf"),
            )
            if not missing and difference <= tolerance:
                valid.append((difference, candidate_index, len(common)))
        if not valid:
            errors.append(
                {
                    "reference_index": i,
                    "reason": "coordinate_mismatch",
                    "comp_id": residue["comp_id"],
                    "auth_seq_id": residue["auth_seq_id"],
                    "nearby_anchors": len(candidate_indices),
                }
            )
            continue
        candidates_by_reference[i] = sorted(valid)

    # Match reference and mmCIF residues one-to-one using augmenting paths
    # so duplicate chain copies do not collide.
    assigned_source = {}
    selected_matches = {}

    def assign(reference_index, visited):
        for match in candidates_by_reference[reference_index]:
            source_index = match[1]
            if source_index in visited:
                continue
            visited.add(source_index)
            previous = assigned_source.get(source_index)
            if previous is None or assign(previous, visited):
                assigned_source[source_index] = reference_index
                selected_matches[reference_index] = match
                return True
        return False

    for reference_index in candidates_by_reference:
        if not assign(reference_index, set()):
            errors.append(
                {"reference_index": reference_index, "reason": "reused_source_residue"}
            )
    for difference, _, count in selected_matches.values():
        max_delta = max(max_delta, difference)
        atom_count += count
    return {
        "matched": not errors,
        "reference_residues": len(reference),
        "matched_residues": len(selected_matches),
        "matched_atoms": atom_count,
        "max_coordinate_delta_A": max_delta,
        "errors": errors,
    }


def selected_rna_chains(chains, sample, ccd):
    """Select complete model/author chains and determine their RNA spans."""
    _, model, authors = sample.split("_", 2)
    requested = {(int(model), author) for author in authors.split("-")}
    selected = [
        (key, chain) for key, chain in chains.items() if (key[0], key[1]) in requested
    ]
    present = {(key[0], key[1]) for key, chain in selected}
    if not requested <= present:
        raise ValueError(
            f"Source entry is missing requested chains for {sample}: {sorted(requested - present)}"
        )
    return [
        (key, chain, *rna_polymer_residues(chain["residues"], ccd))
        for key, chain in selected
    ]


def source_metadata_rows(path):
    """Read the RNAsolo source cohort within the model's sampling scope."""
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [
        row
        for row in rows
        if 40 <= int(row["modeled_na_seq_len"]) <= 150
        and row["quaternary_category"] == "homomer"
        and int(row["num_protein_chains"]) == 0
    ]


def process_entry(task):
    pdb_id, samples, original_root, raw_root, output, ccd_root, reference_catalog = task
    original = Path(original_root) / "entries" / f"{pdb_id}.cif.gz"
    original_sha256 = sha(original)
    selections = sample_selections(samples)
    ccd = CCD(Path(ccd_root), download=True)
    chains = read_selected_polymers(
        original, selections, ccd=ccd, reference_catalog=reference_catalog
    )
    results = []
    written = set()
    for sample in samples:
        prepared = selected_rna_chains(chains, sample, ccd)
        raw = Path(raw_root) / (sample + ".pdb")
        audit = {
            "sample": sample,
            "raw_path": str(raw),
            "raw_sha256": sha(raw),
            "original_path": str(original),
            "original_sha256": original_sha256,
            "policy": POLICY,
            "policy_sha256": policy_hash(),
            "chains": [],
        }
        if not any(40 <= len(residues) <= 150 for _, _, residues, _ in prepared):
            lengths = {
                f"{pdb_id}_{key[0]}_{key[2]}": len(residues)
                for key, _, residues, _ in prepared
            }
            reason = "no_chain_in_training_length_range"
            audit.update(
                state="excluded",
                reason=reason,
                chain_lengths=lengths,
                length_range=[40, 150],
                source_match=None,
            )
            results.append(
                {
                    "sample": sample,
                    "state": "excluded",
                    "record": {
                        "reason": reason,
                        "chain_lengths": lengths,
                        "length_range": [40, 150],
                    },
                }
            )
            (Path(output) / "audit" / f"{sample}.json").write_text(
                json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            continue
        reference = read_reference(raw)
        comparisons = comparisons_for(prepared, ccd)
        match = verify_reference(reference, comparisons)
        audit["source_match"] = match
        if not match["matched"]:
            audit["state"] = "source_mismatch"
            results.append(
                {"sample": sample, "state": "source_mismatch", "details": match}
            )
        else:
            audit["state"] = "processed"
            for (model, auth, label), chain, residues, conjugates in prepared:
                name = f"{pdb_id}_{model}_{label}"
                record = {
                    "name": name,
                    "author_chain": auth,
                    "label_chain": label,
                    "conformer_selection": chain["conformer_selection"],
                    "sequence_reconciliation": chain["sequence_reconciliation"],
                    "reference_restoration": chain["reference_restoration"],
                    "positions": len(residues),
                    "observed_positions": sum(bool(r["atoms"]) for r in residues),
                    "terminal_peptide_conjugates": conjugates,
                    "original_comp_ids": dict(
                        Counter(r["comp_id"] for r in chain["residues"])
                    ),
                }
                try:
                    parsed, residue_audit = pack_chain(residues, ccd)
                    record["residues"] = residue_audit
                    n = len(parsed["aatype"])
                    path = Path(output) / "pickles" / f"{name}.pkl"
                    if name not in written:
                        with path.open("wb") as handle:
                            pickle.dump(parsed, handle, protocol=4)
                        written.add(name)
                    record.update(
                        state="processed",
                        processed_path=str(path),
                        processed_sha256=sha(path),
                    )
                    row = {
                        "pdb_name": name,
                        "source_sample": sample,
                        "processed_path": str(path),
                        "raw_path": str(raw),
                        "num_chains": 1,
                        "num_na_chains": 1,
                        "num_protein_chains": 0,
                        "quaternary_category": "homomer",
                        "seq_len": n,
                        "na_seq_len": n,
                        "modeled_seq_len": n,
                        "modeled_na_seq_len": n,
                        "modeled_protein_seq_len": 0,
                        "source_author_chain": auth,
                        "source_label_chain": label,
                        "source_sha256": audit["original_sha256"],
                        "policy_sha256": policy_hash(),
                    }
                    results.append(
                        {
                            "sample": sample,
                            "state": "processed",
                            "row": row,
                            "record": record,
                        }
                    )
                except ValueError as exc:
                    record.update(state="excluded", reason=str(exc))
                    results.append(
                        {"sample": sample, "state": "excluded", "record": record}
                    )
                audit["chains"].append(record)
        (Path(output) / "audit" / f"{sample}.json").write_text(
            json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--originals", type=Path, required=True)
    p.add_argument("--ccd", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--samples", nargs="+")
    p.add_argument(
        "--reference-catalog",
        type=Path,
        help="Sequence and residue-number references extracted from source mmCIF files",
    )
    args = p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(
            f"Processing output is not empty: {args.output}. Choose an empty directory."
        )
    rows = source_metadata_rows(args.metadata)
    if args.samples:
        rows = [r for r in rows if r["pdb_name"] in args.samples]
    if not rows:
        raise ValueError(
            "No source samples match the cohort filters and requested sample names"
        )
    require_case_sensitive_directory(
        args.raw_dir, existing_name=rows[0]["pdb_name"] + ".pdb"
    )
    args.output.mkdir(parents=True, exist_ok=True)
    require_case_sensitive_directory(args.output)
    for folder in ("pickles", "audit"):
        (args.output / folder).mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["pdb_name"].split("_")[0]].append(row["pdb_name"])
    reference_catalog = load_reference_catalog(args.reference_catalog)
    tasks = [
        (
            pdb_id,
            names,
            args.originals.resolve(),
            args.raw_dir.resolve(),
            args.output.resolve(),
            args.ccd.resolve(),
            reference_catalog,
        )
        for pdb_id, names in sorted(grouped.items())
    ]
    results, completed = [], 0
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_entry, task): task[0] for task in tasks}
        for future in as_completed(futures):
            # Collect entry errors and return a nonzero exit status after all entries finish.
            try:
                results.extend(future.result())
            except Exception as exc:
                results.append(
                    {
                        "sample": futures[future],
                        "state": "processing_error",
                        "reason": f"{type(exc).__name__}: {exc}",
                    }
                )
            completed += 1
            if completed % 50 == 0 or completed == len(tasks):
                print(
                    json.dumps(
                        {
                            "entries": completed,
                            "total": len(tasks),
                            "elapsed_s": round(time.monotonic() - started),
                        }
                    ),
                    flush=True,
                )
    records = [r["row"] for r in results if r["state"] == "processed"]
    # A source chain can occur in multiple RNAsolo complexes; keep the original
    # sample multiplicity in metadata while sharing the identical chain pickle.
    if records:
        with (args.output / "metadata.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(
                sorted(records, key=lambda x: (x["source_sample"], x["pdb_name"]))
            )
    failures = [r for r in results if r["state"] != "processed"]
    status = Counter(
        a["status"]
        for r in results
        if r["state"] == "processed"
        for a in r["record"]["residues"]
    )
    hard_failures = [
        r for r in failures if r["state"] in {"source_mismatch", "processing_error"}
    ]
    summary = {
        "state": "failed" if hard_failures else "processed",
        "source_files": len(rows),
        "processed_rows": len(records),
        "processed_rows_40_to_150": sum(
            40 <= r["modeled_na_seq_len"] <= 150 for r in records
        ),
        "polymer_positions": sum(r["modeled_na_seq_len"] for r in records),
        "residue_status_counts": dict(status),
        "exclusions": failures,
        "policy": POLICY,
        "policy_sha256": policy_hash(),
        "metadata_source_sha256": sha(args.metadata),
        "elapsed_s": round(time.monotonic() - started, 2),
    }
    (args.output / "SUMMARY.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps({k: v if k != "exclusions" else len(v) for k, v in summary.items()}),
        flush=True,
    )
    if hard_failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
