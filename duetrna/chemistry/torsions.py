# -------------------------------------------------------------------------------------------------------------------------------------
# Following code adapted from openfold (https://github.com/aqlaboratory/openfold):
# -------------------------------------------------------------------------------------------------------------------------------------

# Copyright 2021 AlQuraishi Laboratory
# Copyright 2021 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
from duetrna.geometry.rigid import Rigid

from duetrna.chemistry import nucleotide_constants as nc
from duetrna.chemistry import vocabulary
from duetrna.chemistry.complex_constants import NUM_ALL_NA_TORSIONS

def batched_gather(data, inds, dim=0, no_batch_dims=0):
    ranges = []
    for i, s in enumerate(data.shape[:no_batch_dims]):
        r = torch.arange(s)
        r = r.view(*(*((1,) * i), -1, *((1,) * (len(inds.shape) - i - 1))))
        ranges.append(r)

    remaining_dims = [
        slice(None) for _ in range(len(data.shape) - no_batch_dims)
    ]
    remaining_dims[dim - no_batch_dims if dim >= 0 else dim] = inds
    ranges.extend(remaining_dims)
    return data[ranges]

def atom23_list_to_atom27_list(batch, atom23_data_names, inplace=False):
    aatype = batch["aatype"].to(torch.long)
    assert (
        21 <= aatype.min() <= aatype.max() <= 26
    ), "Only nucleic acid residue inputs are allowed in `atom23_list_to_atom27_list()`."

    atom27_data_list = []
    for data_name in atom23_data_names:
        atom23 = batch[data_name]
        atom23 = atom23.view(
            *atom23.shape[:2], -1
        )  # note: must be of shape [batch_size, num_nodes, -1]
        atom27_data = batched_gather(
            atom23,
            batch["residx_atom27_to_atom23"],
            dim=-2,
            no_batch_dims=len(atom23.shape[:-2]),
        )

        atom27_data = (atom27_data * batch["atom27_atom_exists"][..., None]).squeeze(-1)
        if inplace:
            batch[data_name] = atom27_data
        atom27_data_list.append(atom27_data)

    return atom27_data_list

def construct_aatype9_non_deoxy_offsets(aatype):
    # Map non-deoxy nucleic acid aatype6 indices to their RNA slots in aatype9.
    non_deoxy_offsets = torch.zeros_like(aatype)
    non_deoxy_offsets[aatype == 0] = 4
    non_deoxy_offsets[aatype == 1] = 5
    non_deoxy_offsets[aatype == 2] = 6
    non_deoxy_offsets[aatype == 3] = 7
    non_deoxy_offsets[aatype == 4] = 7
    non_deoxy_offsets[aatype == 8] = 8
    return non_deoxy_offsets


def convert_na_aatype6_to_aatype9(aatype, deoxy_offset_mask=None):
    aatype = aatype.clone()
    aatype_inputs_present = aatype.numel() > 0
    if aatype_inputs_present and aatype.min() > vocabulary.protein_restype_num:
        aatype -= vocabulary.protein_restype_num + 1
    if aatype_inputs_present:
        assert (
            0 <= aatype.min() <= aatype.max() <= 5
        ), "Only nucleic acid residue inputs are allowed in `convert_na_aatype6_to_aatype9()`."
    aatype[
        aatype == nc.NA_AATYPE6_MASK_RESIDUE_INDEX
    ] = nc.NA_AATYPE9_MASK_RESIDUE_INDEX
    if deoxy_offset_mask is not None:
        non_deoxy_offsets = construct_aatype9_non_deoxy_offsets(aatype)
        aatype[~deoxy_offset_mask] = non_deoxy_offsets[~deoxy_offset_mask]
    if aatype_inputs_present:
        assert 0 <= aatype.min() <= aatype.max() <= 8
    return aatype

def make_atom23_masks(na):
    """Construct denser atom positions (23 dimensions instead of 27)."""
    restype_atom23_to_atom27 = []
    restype_atom27_to_atom23 = []
    restype_atom23_mask = []

    na_aatype = na["aatype"].to(torch.long).clone()
    na_deoxy = na["atom_deoxy"].to(torch.bool)
    assert (
        21 <= na_aatype.min() <= na_aatype.max() <= 26
    ), "Only nucleic acid residue inputs are allowed in `make_atom23_masks()`."

    for nt in nc.restypes:
        atom_names = nc.restype_name_to_compact_atom_names[nt]
        restype_atom23_to_atom27.append(
            [(nc.atom_order[name] if name else 0) for name in atom_names]
        )
        atom_name_to_idx23 = {name: i for i, name in enumerate(atom_names)}
        restype_atom27_to_atom23.append(
            [
                (atom_name_to_idx23[name] if name in atom_name_to_idx23 else 0)
                for name in nc.atom_types
            ]
        )

        restype_atom23_mask.append([(1.0 if name else 0.0) for name in atom_names])

    # Add dummy mapping for restype 'UNK'
    restype_atom23_to_atom27.append([0] * 23)
    restype_atom27_to_atom23.append([0] * 27)
    restype_atom23_mask.append([0.0] * 23)

    restype_atom23_to_atom27 = torch.tensor(
        restype_atom23_to_atom27,
        dtype=torch.int32,
        device=na["aatype"].device,
    )
    restype_atom27_to_atom23 = torch.tensor(
        restype_atom27_to_atom23,
        dtype=torch.int32,
        device=na["aatype"].device,
    )
    restype_atom23_mask = torch.tensor(
        restype_atom23_mask,
        dtype=torch.float32,
        device=na["aatype"].device,
    )

    na_aatype = convert_na_aatype6_to_aatype9(na_aatype, deoxy_offset_mask=na_deoxy)

    residx_atom23_to_atom27 = restype_atom23_to_atom27[na_aatype]
    residx_atom23_mask = restype_atom23_mask[na_aatype]

    na["atom23_atom_exists"] = residx_atom23_mask
    na["residx_atom23_to_atom27"] = residx_atom23_to_atom27.long()

    # create the gather indices for mapping back
    residx_atom27_to_atom23 = restype_atom27_to_atom23[na_aatype]
    na["residx_atom27_to_atom23"] = residx_atom27_to_atom23.long()

    # create the corresponding mask
    restype_atom27_mask = torch.zeros([9, 27], dtype=torch.float32, device=na["aatype"].device)
    for restype, restype_letter in enumerate(nc.restypes):
        restype_name = restype_letter
        atom_names = nc.residue_atoms[restype_name]
        for atom_name in atom_names:
            atom_type = nc.atom_order[atom_name]
            restype_atom27_mask[restype, atom_type] = 1

    residx_atom27_mask = restype_atom27_mask[na_aatype]
    na["atom27_atom_exists"] = residx_atom27_mask

    return na

def get_chi_atom_indices():
    """Return atom27 index quadruples [9, 10, 4] for all NA torsion angles."""
    chi_atom_indices = []
    for residue_name in nc.restypes:
        residue_chi_angles = nc.chi_angles_atoms[residue_name]
        atom_indices = []
        for chi_angle in residue_chi_angles:
            if chi_angle is None:
                atom_indices.append([0, 0, 0, 0])
            else:
                atom_indices.append([nc.atom_order[atom] for atom in chi_angle])
        for _ in range(NUM_ALL_NA_TORSIONS - len(atom_indices)):
            atom_indices.append([0, 0, 0, 0])
        chi_atom_indices.append(atom_indices)

    chi_atom_indices.append([[0, 0, 0, 0]] * NUM_ALL_NA_TORSIONS)
    return chi_atom_indices


def atom27_to_torsion_angles(na):
    """Compute [sin, cos] pairs and validity masks for all 10 NA torsion angles."""
    aatype = na["aatype"]
    all_atom_positions = na["all_atom_positions"]
    all_atom_mask = na["all_atom_mask"]
    na_deoxy = na["atom_deoxy"]

    assert (
        21 <= aatype.max() <= 26
    ), "Only nucleic acid residue inputs are allowed in `atom27_to_torsion_angles()`."
    aatype = convert_na_aatype6_to_aatype9(aatype, deoxy_offset_mask=na_deoxy)

    chi_atom_indices = torch.as_tensor(get_chi_atom_indices(), device=aatype.device)

    atom_indices = chi_atom_indices[..., aatype, :, :]
    torsions_atom_pos = batched_gather(
        all_atom_positions, atom_indices, -2, len(atom_indices.shape[:-2])
    )

    chi_angles_mask = list(nc.chi_angles_mask.values())
    chi_angles_mask.append([0.0 for _ in range(NUM_ALL_NA_TORSIONS)])
    chi_angles_mask = all_atom_mask.new_tensor(chi_angles_mask)

    torsion_angles_mask = chi_angles_mask[aatype, :]

    chi_angle_atoms_mask = batched_gather(
        all_atom_mask,
        atom_indices,
        dim=-1,
        no_batch_dims=len(atom_indices.shape[:-2]),
    )
    chi_angle_atoms_mask = torch.prod(
        chi_angle_atoms_mask, dim=-1, dtype=chi_angle_atoms_mask.dtype
    )
    torsion_angles_mask = torsion_angles_mask * chi_angle_atoms_mask

    torsion_frames = Rigid.from_3_points(
        torsions_atom_pos[..., 1, :],
        torsions_atom_pos[..., 2, :],
        torsions_atom_pos[..., 0, :],
        eps=1e-8,
    )

    fourth_atom_rel_pos = torsion_frames.invert().apply(torsions_atom_pos[..., 3, :])
    torsion_angles_sin_cos = torch.stack(
        [fourth_atom_rel_pos[..., 2], fourth_atom_rel_pos[..., 1]], dim=-1
    )

    denom = torch.sqrt(
        torch.sum(
            torch.square(torsion_angles_sin_cos),
            dim=-1,
            dtype=torsion_angles_sin_cos.dtype,
            keepdims=True,
        )
        + 1e-8
    )
    torsion_angles_sin_cos = torsion_angles_sin_cos / denom

    na["torsion_angles_sin_cos"] = torsion_angles_sin_cos
    na["torsion_angles_mask"] = torsion_angles_mask

    return na
