"""
Feature pickle I/O, residue padding, and coordinate centering.

Code adapted from
https://github.com/Profluent-Internships/MMDiff/blob/main/src/data/components/pdb/data_utils.py
"""
from __future__ import annotations

import collections
import pickle
import string
from typing import Any, Dict, List

import numpy as np
import torch.nn.functional as F

from duetrna.chemistry import nucleotide_constants, protein_constants
from duetrna.chemistry.residues import COMMON_ATOM_ORDER

ALPHANUMERIC = string.ascii_letters + string.digits + " "
CHAIN_TO_INT = {chain_char: i for i, chain_char in enumerate(ALPHANUMERIC)}

UNPADDED_FEATS = frozenset({"t", "sample_length"})


def pad(x, max_len: int, pad_idx: int = 0, use_torch: bool = False):
    """Right-pad dimension ``pad_idx`` of an array or tensor to ``max_len``."""
    seq_len = x.shape[pad_idx]
    pad_amt = max_len - seq_len
    if pad_amt < 0:
        raise ValueError(f"Invalid pad amount {pad_amt}")
    pad_widths = [(0, 0)] * x.ndim
    pad_widths[pad_idx] = (0, pad_amt)
    if use_torch:
        flat_pad = []
        for before, after in reversed(pad_widths):
            flat_pad.extend([before, after])
        return F.pad(x, tuple(flat_pad))
    return np.pad(x, pad_widths)


def pad_feats(raw_feats, max_len: int, use_torch: bool = False):
    return {
        feat_name: (feat if feat_name in UNPADDED_FEATS else pad(feat, max_len, use_torch=use_torch))
        for feat_name, feat in raw_feats.items()
    }


def write_pkl(save_path: str, pkl_data: Any) -> None:
    """Serialize data into a pickle file."""
    with open(save_path, "wb") as handle:
        pickle.dump(pkl_data, handle, protocol=pickle.HIGHEST_PROTOCOL)


def read_pkl(read_path: str) -> Any:
    """Read data from a pickle file."""
    with open(read_path, "rb") as handle:
        return pickle.load(handle)


def int_id_to_str_id(num: int) -> str:
    """Encode a positive integer in reverse spreadsheet order (1=A, 27=AA, 28=BA)."""
    if num <= 0:
        raise ValueError(f"Only positive integers allowed, got {num}.")
    num = num - 1
    output = []
    while num >= 0:
        output.append(chr(num % 26 + ord("A")))
        num = num // 26 - 1
    return "".join(output)


def chain_str_to_int(chain_str: str) -> int:
    """Encode a case-sensitive chain ID without multi-character collisions."""
    if not chain_str or any(char not in CHAIN_TO_INT for char in chain_str):
        raise ValueError(f"Unsupported chain identifier {chain_str!r}")
    chain_int = 0
    for chain_char in chain_str:
        chain_int = chain_int * len(ALPHANUMERIC) + CHAIN_TO_INT[chain_char] + 1
    return chain_int - 1


def _backbone_atom_index(atom_count: int, molecule_constants, atom_name: str) -> int:
    if (
        hasattr(molecule_constants, "compact_atom_type_num")
        and atom_count == molecule_constants.compact_atom_type_num
    ):
        first_order = next(iter(molecule_constants.restype_name_to_compact_atom_order.values()))
        return first_order[atom_name]
    return molecule_constants.atom_order[atom_name]


def _center_positions(atom_positions: np.ndarray, atom_mask: np.ndarray, bb_pos: np.ndarray, bb_mask: np.ndarray) -> np.ndarray:
    count = float(np.sum(bb_mask))
    if count <= 0.0:
        return atom_positions * atom_mask[..., None]
    bb_center = np.sum(bb_pos * bb_mask[:, None], axis=0) / (count + 1e-5)
    return (atom_positions - bb_center[None, None, :]) * atom_mask[..., None]


def parse_chain_feats_pdb(chain_feats, molecule_constants, molecule_backbone_atom_name):
    core_atom_idx = _backbone_atom_index(
        chain_feats["atom_positions"].shape[1],
        molecule_constants,
        molecule_backbone_atom_name,
    )
    chain_feats["bb_mask"] = chain_feats["atom_mask"][:, core_atom_idx]
    bb_pos = chain_feats["atom_positions"][:, core_atom_idx]
    chain_feats["atom_positions"] = _center_positions(
        chain_feats["atom_positions"],
        chain_feats["atom_mask"],
        bb_pos,
        chain_feats["bb_mask"],
    )
    chain_feats["bb_positions"] = chain_feats["atom_positions"][:, core_atom_idx]
    return chain_feats


def get_complex_is_ca_mask(complex_feats):
    is_protein_residue_mask = complex_feats["molecule_type_encoding"][:, 0] == 1
    is_na_residue_mask = (complex_feats["molecule_type_encoding"][:, 1] == 1) | (
        complex_feats["molecule_type_encoding"][:, 2] == 1
    )
    atom_count = complex_feats["atom_mask"].shape[1]
    na_idx = (
        COMMON_ATOM_ORDER["C2'"]
        if atom_count == nucleotide_constants.compact_atom_type_num
        else nucleotide_constants.atom_order["C4'"]
    )
    complex_is_ca_mask = np.zeros_like(complex_feats["atom_mask"], dtype=np.bool_)
    complex_is_ca_mask[is_protein_residue_mask, protein_constants.atom_order["CA"]] = True
    complex_is_ca_mask[is_na_residue_mask, na_idx] = True
    return complex_is_ca_mask


def parse_complex_feats(complex_feats):
    complex_is_ca_mask = get_complex_is_ca_mask(complex_feats)
    complex_feats["bb_mask"] = complex_feats["atom_mask"][complex_is_ca_mask]
    bb_pos = complex_feats["atom_positions"][complex_is_ca_mask]
    complex_feats["atom_positions"] = _center_positions(
        complex_feats["atom_positions"],
        complex_feats["atom_mask"],
        bb_pos,
        complex_feats["bb_mask"],
    )
    complex_feats["bb_positions"] = complex_feats["atom_positions"][complex_is_ca_mask]
    return complex_feats


def concat_np_features(np_dicts: List[Dict[str, np.ndarray]], add_batch_dim: bool):
    """Concatenate matching NumPy feature dicts along axis 0."""
    combined_dict = collections.defaultdict(list)
    for chain_dict in np_dicts:
        for feat_name, feat_val in chain_dict.items():
            if add_batch_dim:
                feat_val = feat_val[None]
            combined_dict[feat_name].append(feat_val)
    return {
        feat_name: np.concatenate(feat_vals, axis=0)
        for feat_name, feat_vals in combined_dict.items()
    }
