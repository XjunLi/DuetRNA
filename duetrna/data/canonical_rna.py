"""Canonical RNA targets retaining modified polymer positions.

The CCD determines sequence parents and glycosidic connectivity. Canonical
residues keep their observed coordinates; modified bases are projected onto the
parent-base template with the observed sugar/backbone and glycosidic attachment
point fixed. Atom masks and per-residue metadata distinguish projected targets
from experimentally observed coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re

import gemmi
import numpy as np
import requests

from duetrna.chemistry import nucleotide_constants as nc, vocabulary
from duetrna.chemistry.residues import O3_P_BOND_MAX_ANGSTROM, O3_P_BOND_MIN_ANGSTROM

BASES = frozenset("ACGU")
DNA_PARENTS = {"DA": "A", "DC": "C", "DG": "G", "DT": "U", "DU": "U"}
BASE_DIAGNOSTIC_ATOMS = {"A": "N6", "G": "O6", "C": "N4", "U": "O4"}
ATOM_ALIASES = {"O1P": "OP1", "O2P": "OP2", "O3P": "OP3"}


def normalize_atom_name(name: str) -> str:
    normalized = name.replace("*", "'")
    return ATOM_ALIASES.get(normalized, normalized)
BACKBONE = (
    "P",
    "OP1",
    "OP2",
    "O5'",
    "C5'",
    "C4'",
    "O4'",
    "C3'",
    "O3'",
    "C2'",
    "O2'",
    "C1'",
)
POLICY = {
    "schema": 7,
    "atom_layout": "canonical RNA atom23; source deoxy chemistry recorded separately",
    "parents": "CCD parent, standard DNA base, or unique base-core graph; renamed atoms use a unique ribose-plus-base mapping",
    "canonical_atoms": "preserve all observed standard heavy-atom coordinates",
    "modified_atoms": "proper-rotation fit of parent-base ring atoms with a fixed glycosidic anchor",
    "sugar_backbone": "preserve observed coordinates and missing-atom masks",
    "conformers": "deposited conformer path maximizing observed O3'-P contacts in [1.2,2.5] A; ties use atom coverage, alt-ID consistency and occupancy",
    "missing_positions": "preserve internal label_seq_id positions with zero coordinate masks",
    "sequence_reconciliation": "place deposited missing residues within identical-monomer runs using unique author IDs, observed order and O3'-P contacts",
    "reference_restoration": "unique exact sequence matches from hash-verified same-taxonomy or numbering-consistent references; align by author offset or continuous blocks at long contacts; same-entity copies share supported sequence placement; retain observed coordinates, monomers and normal bonds",
    "edge_annotation": "use observed adjacent O3'-P contacts in [1.2,2.5] A for bond supervision; record excluded edges and reasons",
    "sample": "one original polymer chain",
    "unresolved_parent": "retain position and observed backbone; mask unknown base targets from frame and sequence losses",
    "psu_correspondence": {
        "N1": "C5",
        "C2": "C4",
        "N3": "N3",
        "C4": "C2",
        "C5": "N1",
        "C6": "C6",
    },
    "psu_note": "C5-anchored ring correspondence for constructing the uracil target",
}


def policy_hash():
    return hashlib.sha256(json.dumps(POLICY, sort_keys=True).encode()).hexdigest()


def cif_string(value):
    return gemmi.cif.as_string(value) if value not in (None, "?", ".") else ""


@dataclass
class Component:
    code: str
    parent_ids: tuple[str, ...]
    elements: dict[str, str]
    bonds: tuple[tuple[str, str], ...]
    sha256: str
    type: str
    backbone_sources: dict[str, str]


class CCD:
    def __init__(self, root: Path, download: bool = False):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.download = download
        self.components = {}
        self.parents = {}
        self.parent_origins = {}
        self.atom_mappings = {}

    def component(self, code):
        code = code.strip().upper()
        if code in self.components:
            return self.components[code]
        if not re.fullmatch(r"[A-Z0-9]{1,8}", code):
            raise ValueError(f"Invalid CCD component identifier {code!r}")
        path = self.root / f"{code}.cif"
        if not path.exists():
            if not self.download:
                raise FileNotFoundError(f"CCD component not staged: {code}")
            response = requests.get(
                f"https://files.rcsb.org/ligands/download/{code}.cif", timeout=(15, 45)
            )
            response.raise_for_status()
            data = response.content
            block = gemmi.cif.read_string(data.decode()).sole_block()
            if cif_string(block.find_value("_chem_comp.id")) != code:
                raise ValueError(f"CCD response identity mismatch for {code}")
            # Distinct entry workers can request the same component. Atomic
            # replacement prevents another worker reading an incomplete file.
            temp = path.with_suffix(f".{os.getpid()}.tmp")
            temp.write_bytes(data)
            temp.replace(path)
        data = path.read_bytes()
        block = gemmi.cif.read_string(data.decode()).sole_block()
        parent = cif_string(block.find_value("_chem_comp.mon_nstd_parent_comp_id"))

        def atom_name(name):
            return normalize_atom_name(cif_string(name))

        atom_rows = list(
            block.find("_chem_comp_atom.", ["atom_id", "alt_atom_id", "type_symbol"])
        )
        backbone_sources = {
            atom_name(r[0]): atom_name(r[0])
            for r in atom_rows
            if atom_name(r[0]) in BACKBONE
        }
        # RIA has two riboses. Its primary adenosine sugar is C1A/C2A/...;
        # CCD alternative names C1*/C2*/... identify that sugar, not the added ribose.
        for row in atom_rows:
            if "*" in cif_string(row[1]) and atom_name(row[1]) in BACKBONE:
                backbone_sources[atom_name(row[1])] = atom_name(row[0])
        result = Component(
            code,
            tuple(x.strip() for x in parent.split(",") if x.strip()),
            {atom_name(r[0]): cif_string(r[2]) for r in atom_rows},
            tuple(
                (atom_name(r[0]), atom_name(r[1]))
                for r in block.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2"])
            ),
            hashlib.sha256(data).hexdigest(),
            cif_string(block.find_value("_chem_comp.type")),
            backbone_sources,
        )
        self.components[code] = result
        self.map_alpha_phosphate(result)
        return result

    def map_alpha_phosphate(self, component):
        """Terminal nucleotide phosphates may be PA/PBK instead of P."""
        o5 = component.backbone_sources.get("O5'")
        if o5 and "P" not in component.backbone_sources:
            neighbors = {
                b if a == o5 else a for a, b in component.bonds if o5 in (a, b)
            }
            phosphorus = [a for a in neighbors if component.elements.get(a) == "P"]
            if len(phosphorus) == 1:
                component.backbone_sources["P"] = phosphorus[0]

    def parent(self, code, visiting=()):
        if code in BASES:
            return code
        if code in DNA_PARENTS:
            self.parent_origins[code] = "standard DNA base identity"
            return DNA_PARENTS[code]
        if code in self.parents:
            return self.parents[code]
        if code in visiting:
            raise ValueError(f"CCD parent cycle: {visiting + (code,)}")
        component = self.component(code)
        if not component.parent_ids:
            try:
                parent = self.infer_named_core(component)
                origin = "CCD named base-core atom elements and connectivity"
            except ValueError:
                parent = self.infer_renamed_core(component)
                origin = "CCD unique element/connectivity ribose-plus-base subgraph"
            self.parents[code] = parent
            self.parent_origins[code] = origin
            return parent
        parents = {self.parent(p, visiting + (code,)) for p in component.parent_ids}
        if len(parents) != 1:
            raise ValueError(
                f"CCD {code} has multiple canonical parents: {sorted(parents)}"
            )
        self.parents[code] = parents.pop()
        self.parent_origins[code] = "CCD mon_nstd_parent_comp_id"
        return self.parents[code]

    def try_resolve_parent(self, code):
        """Return the canonical A/C/G/U parent (populating alias maps), or None."""
        try:
            return self.parent(code)
        except ValueError:
            return None

    def infer_named_core(self, component):
        """Match the base ring by atom name, element, and bond connectivity.

        N6/O6 distinguishes A/G and N4/O4 distinguishes C/U.
        """
        matches = []
        source_bonds = {frozenset(pair) for pair in component.bonds}
        for parent in sorted(BASES):
            standard = self.component(parent)
            required = set(base_ring_atoms(parent)) | {BASE_DIAGNOSTIC_ATOMS[parent]}
            if any(
                component.elements.get(a) != standard.elements.get(a) for a in required
            ):
                continue
            bonds = {
                frozenset(pair) for pair in standard.bonds if set(pair) <= required
            }
            if bonds <= source_bonds:
                matches.append(parent)
        if len(matches) != 1:
            raise ValueError(
                f"CCD {component.code} lacks a unique canonical base core: {matches}"
            )
        return matches[0]

    def infer_renamed_core(self, component):
        """Recover arbitrary atom names only when the chemical graph is unique.

        An intact ribose connected to the diagnostic base ring is required;
        extra substituents are allowed. Element identity and every core bond
        must match. Multiple parents or atom correspondences remain unresolved.
        """
        import networkx as nx

        graph = nx.Graph()
        graph.add_nodes_from(
            (a, {"element": e})
            for a, e in component.elements.items()
            if e not in {"H", "D"}
        )
        graph.add_edges_from(
            (a, b) for a, b in component.bonds if a in graph and b in graph
        )
        matches = []
        for parent in sorted(BASES):
            standard = self.component(parent)
            required = set(base_ring_atoms(parent)) | (
                set(BACKBONE) - {"P", "OP1", "OP2"}
            )
            required.add(BASE_DIAGNOSTIC_ATOMS[parent])
            template = nx.Graph()
            template.add_nodes_from(
                (a, {"element": standard.elements[a]}) for a in required
            )
            template.add_edges_from(
                (a, b) for a, b in standard.bonds if a in template and b in template
            )
            matcher = nx.algorithms.isomorphism.GraphMatcher(
                graph, template, node_match=lambda a, b: a["element"] == b["element"]
            )
            for mapping in matcher.subgraph_monomorphisms_iter():
                matches.append(
                    (
                        parent,
                        {
                            canonical: original
                            for original, canonical in mapping.items()
                        },
                    )
                )
                if len(matches) > 1:
                    raise ValueError(
                        f"CCD {component.code} has ambiguous canonical graph mappings"
                    )
        if len(matches) != 1:
            raise ValueError(
                f"CCD {component.code} lacks a unique canonical ribose/base graph"
            )
        parent, mapping = matches[0]
        self.atom_mappings[component.code] = mapping
        component.backbone_sources.update(
            {a: b for a, b in mapping.items() if a in BACKBONE}
        )
        self.map_alpha_phosphate(component)
        return parent

    def glycosidic_atom(self, code):
        c = self.component(code)
        c1 = c.backbone_sources.get("C1'", "C1'")
        neighbors = {b if a == c1 else a for a, b in c.bonds if c1 in (a, b)}
        candidates = sorted(
            a
            for a in neighbors
            if a not in set(c.backbone_sources.values())
            and c.elements.get(a) in {"C", "N"}
        )
        if len(candidates) != 1:
            raise ValueError(f"CCD {code} has no unique C1'-base bond: {candidates}")
        return candidates[0]


@lru_cache(maxsize=4)
def base_ring_atoms(parent):
    return frozenset(
        (
            "N9 C8 N7 C5 C6 N1 C2 N3 C4" if parent in "AG" else "N1 C2 N3 C4 C5 C6"
        ).split()
    )


@lru_cache(maxsize=4)
def parent_base_template(parent):
    # Group 10 is expressed relative to the glycosidic nitrogen, at the origin.
    coords = {
        name: np.asarray(xyz, dtype=np.float64)
        for name, group, xyz in nc.rigid_group_atom_positions[parent]
        if group == 10
    }
    coords["N9" if parent in "AG" else "N1"] = np.zeros(3, dtype=np.float64)
    return coords


def normalize_observed_atoms(code, atoms, ccd):
    """Rename observed primary-sugar atoms using CCD aliases, without moving them."""
    result = {
        normalize_atom_name(name): np.asarray(xyz, dtype=np.float64)
        for name, xyz in atoms.items()
        if np.isfinite(xyz).all()
    }
    if code not in BASES:
        ccd.try_resolve_parent(code)
        source = dict(result)
        for canonical, original in ccd.component(code).backbone_sources.items():
            if original in source:
                result[canonical] = source[original]
    return result


def fit_anchored_template(template, observed, correspondence, anchor, source_anchor):
    origin = np.asarray(observed[source_anchor], dtype=np.float64)
    names = [
        name
        for name in template
        if name != anchor and correspondence.get(name) in observed
    ]
    if len(names) < 2:
        raise ValueError(
            "Fewer than two base directions available for canonicalization"
        )
    x = np.array([template[n] - template[anchor] for n in names])
    y = np.array([observed[correspondence[n]] - origin for n in names])
    if np.linalg.matrix_rank(x, tol=1e-6) < 2 or np.linalg.matrix_rank(y, tol=1e-6) < 2:
        raise ValueError("Degenerate base plane in canonicalization")
    u, singular_values, vt = np.linalg.svd(x.T @ y)
    correction = np.eye(3)
    correction[-1, -1] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    if (
        not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8)
        or np.linalg.det(rotation) < 0.99999
    ):
        raise ValueError("Canonicalization did not produce a proper rotation")
    fitted = {
        name: (coord - template[anchor]) @ rotation + origin
        for name, coord in template.items()
    }
    rmsd = float(np.sqrt(np.mean(np.sum((x @ rotation - y) ** 2, axis=1))))
    return fitted, {
        "anchor": source_anchor,
        "matched_atoms": correspondence,
        "fit_rmsd_A": rmsd,
        "rotation_det": float(np.linalg.det(rotation)),
        "singular_values": singular_values.tolist(),
    }


def canonicalize_residue(code, atoms, ccd):
    """Return parent base, standard atom targets, and a per-residue metadata record."""
    atoms = normalize_observed_atoms(code, atoms, ccd)
    component = None if code in BASES else ccd.component(code)
    try:
        parent = ccd.parent(code)
    except ValueError as exc:
        # A fills the sequence tensor at masked positions with no assigned parent.
        backbone = {name: xyz.copy() for name, xyz in atoms.items() if name in BACKBONE}
        return (
            "A",
            backbone,
            {
                "original_comp_id": code,
                "parent": None,
                "status": "untyped_masked_position",
                "reason": str(exc),
                "numeric_padding_type": "A",
                "projected_atom_names": [],
                "policy_sha256": policy_hash(),
                "ccd_sha256": component.sha256,
                "backbone_source_atoms": component.backbone_sources,
                "deoxy": component.type.upper().startswith("DNA"),
            },
        )
    allowed = nc.restype_name_to_compact_atom_order[parent]
    observed = {name: xyz.copy() for name, xyz in atoms.items() if name in allowed}
    record = {
        "original_comp_id": code,
        "parent": parent,
        "policy_sha256": policy_hash(),
        "parent_source": ccd.parent_origins.get(code, "standard RNA identity"),
        "deoxy": code in DNA_PARENTS
        or (component is not None and component.type.upper().startswith("DNA")),
    }
    if not atoms:
        record.update(status="unobserved_position", projected_atom_names=[])
        return parent, {}, record
    if code == parent or code in DNA_PARENTS:
        record.update(status="observed_canonical", projected_atom_names=[])
        return parent, observed, record
    backbone = {
        name: xyz.copy()
        for name, xyz in atoms.items()
        if name in BACKBONE and name in allowed
    }
    try:
        source_anchor = ccd.glycosidic_atom(code)
    except ValueError as exc:
        record.update(
            status="unresolved_base_correspondence",
            reason=str(exc),
            projected_atom_names=[],
            ccd_sha256=component.sha256,
        )
        return parent, backbone, record
    anchor = "N9" if parent in "AG" else "N1"
    record.update(
        ccd_sha256=component.sha256,
        ccd_parent_ids=list(component.parent_ids),
        source_glycosidic_atom=source_anchor,
        backbone_source_atoms=component.backbone_sources,
    )
    # Keep the observed backbone atoms when the base anchor is missing.
    if source_anchor not in atoms or "C1'" not in atoms:
        record.update(status="missing_base_anchor", projected_atom_names=[])
        return parent, backbone, record
    link = float(np.linalg.norm(atoms[source_anchor] - atoms["C1'"]))
    if not 1.1 < link < 2.0:
        record.update(
            status="invalid_observed_glycosidic_bond",
            glycosidic_length_A=link,
            projected_atom_names=[],
        )
        return parent, backbone, record
    template = parent_base_template(parent)
    if code in ccd.atom_mappings:
        correspondence = {
            name: ccd.atom_mappings[code][name] for name in base_ring_atoms(parent)
        }
        if correspondence[anchor] != source_anchor:
            raise ValueError(f"CCD {code} graph mapping and glycosidic bond disagree")
        record["canonical_atom_correspondence"] = ccd.atom_mappings[code]
    elif source_anchor == anchor:
        # Fit the shared ring with matching elements and parent-ring bonds.
        # The parent template supplies the exocyclic target atoms.
        standard = ccd.component(parent)
        ring = {
            a
            for a in base_ring_atoms(parent)
            if component.elements.get(a) == standard.elements[a]
        }
        bonds = {frozenset(pair) for pair in component.bonds}
        if (
            anchor not in ring
            or len(ring) < 3
            or any(
                frozenset(pair) not in bonds
                for pair in standard.bonds
                if set(pair) <= ring
            )
        ):
            record.update(
                status="unresolved_base_correspondence",
                reason="No verified shared parent-ring geometry",
                projected_atom_names=[],
            )
            return parent, backbone, record
        correspondence = {name: name for name in ring}
    elif source_anchor == "C5" and parent in "CU":
        # Anchor the pseudouridine ring at C5 and project onto the parent pyrimidine template.
        correspondence = dict(POLICY["psu_correspondence"])
    else:
        record.update(
            status="unresolved_base_correspondence",
            reason=f"No verified base correspondence for {source_anchor}",
            projected_atom_names=[],
        )
        return parent, backbone, record
    try:
        projected, fit = fit_anchored_template(
            template, atoms, correspondence, anchor, source_anchor
        )
    except ValueError as exc:
        record.update(
            status="missing_base_geometry", reason=str(exc), projected_atom_names=[]
        )
        return parent, backbone, record
    output = dict(backbone, **projected)
    record.update(
        status="canonical_template_projection",
        projected_atom_names=sorted(projected),
        glycosidic_length_A=link,
        **fit,
    )
    return parent, output, record


def rna_polymer_residues(residues, ccd):
    """Separate terminal peptide conjugates from an RNA polymer.

    Internal positions remain in order, including unknown monomers and missing
    coordinates. Only terminal components identified as peptides by the CCD
    are removed from the RNA span.
    """
    residues = list(residues)
    conjugates = []

    def peptide(row):
        return (
            row["comp_id"] not in {"A", "C", "G", "U"}
            and "PEPTIDE" in ccd.component(row["comp_id"]).type.upper()
        )

    while residues and peptide(residues[0]):
        conjugates.append(residues.pop(0)["comp_id"])
    while residues and peptide(residues[-1]):
        conjugates.append(residues.pop()["comp_id"])
    return residues, conjugates


def pack_chain(residues, ccd):
    """Pack a polymer span into atom23 coordinates, masks, and per-residue metadata.

    Each input row has ``comp_id`` and ``atoms``; unobserved positions have an
    empty ``atoms`` mapping and receive zero atom/frame masks.
    """
    n = len(residues)
    positions = np.zeros((n, nc.compact_atom_type_num, 3), dtype=np.float64)
    masks = np.zeros(positions.shape[:2], dtype=np.float64)
    aatype, audit, deoxy = [], [], []
    projected = np.zeros_like(masks, dtype=bool)
    for i, residue in enumerate(residues):
        parent, coords, record = canonicalize_residue(
            residue["comp_id"], residue["atoms"], ccd
        )
        record.update(
            label_seq_id=residue["label_seq_id"],
            auth_seq_id=residue.get("auth_seq_id"),
            insertion_code=residue.get("insertion_code", ""),
            selected_alt_id=residue.get("selected_alt_id", ""),
            polymer_seq_id=residue.get("polymer_seq_id", i + 1),
            source_missing_record=residue.get("source_missing_record"),
        )
        record.update(
            reference_seq_id=residue.get("reference_seq_id"),
            position_origin=residue.get(
                "position_origin", "deposited_polymer_position"
            ),
        )
        aatype.append(vocabulary.restype_order[vocabulary.restype_3to1[parent]])
        for name, xyz in coords.items():
            index = nc.restype_name_to_compact_atom_order[parent][name]
            positions[i, index] = xyz
            masks[i, index] = 1
            projected[i, index] = name in record["projected_atom_names"]
        audit.append(record)
        deoxy.append(record.get("deoxy", False))
    c4 = nc.restype_name_to_compact_atom_order["A"]["C4'"]
    weights = masks[:, c4]
    if weights.sum() == 0:
        raise ValueError("Chain has no observed C4' coordinate")
    center = (positions[:, c4] * weights[:, None]).sum(0) / weights.sum()
    positions = (positions - center) * masks[..., None]
    o3 = nc.restype_name_to_compact_atom_order["A"]["O3'"]
    pidx = nc.restype_name_to_compact_atom_order["A"]["P"]
    edge_mask = np.zeros(n, dtype=np.float64)
    edge_distance = np.zeros(n, dtype=np.float64)
    for i in range(n - 1):
        measured = bool(masks[i, o3] and masks[i + 1, pidx])
        if not measured:
            audit[i].update(
                next_edge_status="unobserved_endpoint", next_edge_distance_A=None
            )
            continue
        distance = float(np.linalg.norm(positions[i, o3] - positions[i + 1, pidx]))
        edge_distance[i] = distance
        valid = O3_P_BOND_MIN_ANGSTROM <= distance <= O3_P_BOND_MAX_ANGSTROM
        edge_mask[i] = float(valid)
        audit[i].update(
            next_edge_status="observed_covalent_geometry"
            if valid
            else "unreliable_short_contact"
            if distance < O3_P_BOND_MIN_ANGSTROM
            else "unresolved_long_contact",
            next_edge_distance_A=distance,
        )
    audit[-1].update(next_edge_status="chain_end", next_edge_distance_A=None)
    parsed = {
        "atom_positions": positions,
        "atom_mask": masks,
        "aatype": np.array(aatype, dtype=np.int64),
        "atom_chain_indices": np.zeros(n, dtype=np.int64),
        "atom_deoxy": np.zeros(n, dtype=bool),
        "source_atom_deoxy": np.array(deoxy, dtype=bool),
        "canonical_schema_version": np.full(n, POLICY["schema"], dtype=np.int64),
        "molecule_type_encoding": np.tile(np.array([0, 0, 1, 0]), (n, 1)),
        "bb_positions": positions[:, c4],
        "bb_mask": weights,
        "modeled_idx": np.arange(n),
        "na_modeled_idx": np.arange(n),
        "source_label_seq_id": np.array(
            [r["label_seq_id"] for r in residues], dtype=np.int64
        ),
        "polymer_seq_id": np.array(
            [r.get("polymer_seq_id", i + 1) for i, r in enumerate(residues)],
            dtype=np.int64,
        ),
        "canonical_projection_mask": projected,
        "covalent_edge_mask": edge_mask,
        "source_edge_distance_A": edge_distance,
    }
    return parsed, audit
