"""RNA residue encodings, base atom helpers, and compact atom23 indexing."""
from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from . import nucleotide_constants as nc

if TYPE_CHECKING:
    import torch

AATYPE4_TO_RESTYPE = {
    0: "A",
    1: "U",
    2: "G",
    3: "C",
}
AATYPE4_TO_AATYPE9 = {
    0: 4,  # A
    1: 7,  # U
    2: 6,  # G
    3: 5,  # C
}
AATYPE9_TO_AATYPE4 = {
    0: 0,  # DA -> A
    1: 3,  # DC -> C
    2: 2,  # DG -> G
    3: 1,  # DT -> U
    4: 0,  # A
    5: 3,  # C
    6: 2,  # G
    7: 1,  # U
}

_AATYPE9_TO_4_TABLE = tuple(AATYPE9_TO_AATYPE4[i] for i in range(len(AATYPE9_TO_AATYPE4)))
_AATYPE4_TO_9_TABLE = tuple(AATYPE4_TO_AATYPE9[i] for i in range(len(AATYPE4_TO_AATYPE9)))

GLYCOSIDIC_ATOM_INDEX = 11
O2_PRIME_ATOM_INDEX = 12
O3_P_BOND_MIN_ANGSTROM = 1.2
O3_P_BOND_MAX_ANGSTROM = 2.5

PURINE_RESTYPES = frozenset({"A", "G", "DA", "DG"})
FAMILY_TO_NLINK = {"purine": "N9", "pyrimidine": "N1"}


def is_purine(restype: str) -> bool:
    return restype in PURINE_RESTYPES


def residue_family(restype: str) -> str:
    return "purine" if restype in PURINE_RESTYPES else "pyrimidine"


@lru_cache(maxsize=None)
def base_atom_names(restype: str) -> tuple[str, ...]:
    return tuple(
        atom_name
        for idx, atom_name in enumerate(nc.restype_name_to_compact_atom_names[restype])
        if idx >= GLYCOSIDIC_ATOM_INDEX and atom_name and atom_name != "O2'"
    )


def _map_codes(codes: torch.Tensor, table: tuple[int, ...], label: str) -> torch.Tensor:
    import torch

    if codes.is_floating_point():
        is_int = torch.isfinite(codes) & (codes == torch.trunc(codes))
        if not is_int.all():
            bad = torch.unique(codes[~is_int]).detach().cpu().tolist()
            raise ValueError(f"Unsupported {label}: {bad}")
    codes_long = codes.long()
    valid = (codes_long >= 0) & (codes_long < len(table))
    if not valid.all():
        bad = torch.unique(codes[~valid]).detach().cpu().tolist()
        raise ValueError(f"Unsupported {label}: {bad}")
    lut = torch.tensor(table, dtype=torch.long, device=codes.device)
    return lut[codes_long]


def aatype9_to_aatype4(aatype9: torch.Tensor) -> torch.Tensor:
    return _map_codes(aatype9, _AATYPE9_TO_4_TABLE, "aatype9 codes for 4-class RNA mapping")


def aatype4_to_aatype9(aatype4: torch.Tensor) -> torch.Tensor:
    return _map_codes(aatype4, _AATYPE4_TO_9_TABLE, "aatype4 codes for RNA mapping")


def aatype4_to_sequence(aatype4: torch.Tensor) -> str:
    import math

    seq = []
    for idx, code in enumerate(aatype4.detach().cpu().tolist()):
        if isinstance(code, bool) or (isinstance(code, float) and (not math.isfinite(code) or int(code) != code)):
            raise ValueError(f"Unsupported aatype4 code `{code}` at residue {idx + 1}.")
        key = int(code)
        if key not in AATYPE4_TO_RESTYPE:
            raise ValueError(f"Unsupported aatype4 code `{code}` at residue {idx + 1}.")
        seq.append(AATYPE4_TO_RESTYPE[key])
    return "".join(seq)


@lru_cache(maxsize=None)
def compact_atom_order(restype: str) -> dict[str, int]:
    return {
        atom_name: idx
        for idx, atom_name in enumerate(nc.restype_name_to_compact_atom_names[restype])
        if atom_name
    }


def compact_atom_index(restype: str, atom_name: str) -> int:
    return compact_atom_order(restype)[atom_name]


COMMON_ATOM_ORDER = compact_atom_order("A")
