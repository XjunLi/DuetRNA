"""Coordinate alignment and structural metrics for the RNA benchmark."""

from collections import namedtuple
from collections.abc import Sequence
from typing import Optional

import torch
from einops import einsum, rearrange, reduce
from jaxtyping import Float
from torch import Tensor

KabschResult = namedtuple("KabschResult", ["rot_mats", "trans_vecs"])


def safe_divide(a: Tensor, b: Tensor, eps: float = 1e-10) -> Tensor:
    return a / (b + eps)


def masked_mean(x: Tensor, mask: Tensor, dim: Optional[int] = None, keepdim: bool = False) -> Tensor:
    assert x.shape == mask.shape
    x_masked = x * mask
    num_valid = mask.sum(dim=dim, keepdim=keepdim)
    return safe_divide(x_masked.sum(dim=dim, keepdim=keepdim), num_valid)


def rmsd(x: Tensor, y: Tensor, mask: Optional[Tensor] = None, eps: float = 1e-10) -> Tensor:
    """Compute RMSD (root mean square distance) between two sets of coordinates, with optional masking."""
    if mask is None:
        mask = torch.ones_like(x[..., 0])
    sq_dist = (x - y).pow(2).sum(dim=-1) * mask  # [B, N]
    mean_sq_dist = sq_dist.sum(dim=-1) / (mask.sum(dim=-1) + eps)  # [B]
    return mean_sq_dist.sqrt()  # [B]


def center_of_mass(x: Tensor, mask: Optional[Tensor] = None, keepdim: bool = True) -> Float[Tensor, "B 1 3"]:
    if mask is None:
        mask = torch.ones_like(x[..., 0], dtype=torch.bool)
    x_masked = x * rearrange(mask, "B N -> B N 1")
    x_mean = reduce(x_masked, "B N C -> B 1 C", "sum") / reduce(mask, "B N -> B 1 1", "sum")
    return x_mean if keepdim else x_mean.squeeze(1)


def masked_cov(x: Tensor, y: Tensor, mask: Optional[Tensor] = None) -> Float[Tensor, "B 3 3"]:
    if mask is None:
        mask = torch.ones_like(x[..., 0], dtype=torch.bool)
    x_masked = x * rearrange(mask, "B N -> B N 1")
    y_masked = y * rearrange(mask, "B N -> B N 1")
    return einsum(x_masked, y_masked, "B N i, B N j -> B i j")


def kabsch(
    fixed: Tensor, mobile: Tensor, mask: Optional[Tensor] = None
) -> tuple[Float[Tensor, "B 3 3"], Float[Tensor, "B 3"]]:
    """
    Applies the Kabsch algorithm to align two batches (possibly with masks) of 3D point clouds.

    Args:
        fixed (Tensor): A tensor of shape (B, N, 3) representing the first set of points.
        mobile (Tensor): A tensor of shape (B, N, 3) representing the second set of points.
        mask (Tensor): A tensor of shape (B, N) representing the mask of valid points.

    Returns:
        A tuple containing two tensors:
        - rot_mats (Float[Tensor, "B 3 3"]): A tensor of shape (B, 3, 3) representing the rotation matrices that
            align `mobile` with `fixed`.
        - trans_vecs (Float[Tensor, "B 3"]): A tensor of shape (B, 3) representing the translation vectors that
            align `mobile` with `fixed`.
    """
    B, N, _ = fixed.shape  # [B, N, 3]
    device = fixed.device
    assert fixed.shape == mobile.shape
    if mask is None:
        mask = torch.ones_like(fixed[..., 0], dtype=torch.bool)
    assert torch.all(mask.sum(dim=1) >= 3), "At least 3 points are required to compute the Kabsch algorithm."

    fixed_com = center_of_mass(fixed, mask)  # [B, 1, 3]
    mobile_com = center_of_mass(mobile, mask)  # [B, 1, 3]

    cov = masked_cov(fixed - fixed_com, mobile - mobile_com, mask)  # [B, 3, 3]
    assert not torch.isnan(cov).any(), "Covariance matrix contains NaN values."

    U, _, Vt = torch.linalg.svd(cov, full_matrices=True)  # [B, 3, 3]

    # Ensure det(R) = +1 (proper rotation, no reflection).
    flip_mat = torch.eye(3, device=device, dtype=cov.dtype).repeat(B, 1, 1)  # [B, 3, 3]
    flip_mat[:, -1, -1] = torch.linalg.det(U @ Vt).sign()
    rot_mats = U @ flip_mat @ Vt  # [B, 3, 3]
    trans_vecs = fixed_com.squeeze(1) - einsum(rot_mats, mobile_com.squeeze(1), "B i j, B j -> B i")  # [B, 3]

    return KabschResult(rot_mats, trans_vecs)


def rototranslate(
    p: Tensor,
    rot_mat: Float[Tensor, "*B 3 3"],
    trans_vec: Float[Tensor, "*B 3"],
    inverse: bool = False,
    validate: bool = False,
) -> torch.Tensor:
    """
    Apply batched rototranslation to a batch of 3D point clouds.
        p' = R @ p + t
    (First rotate, then translate.)

    Args:
        p (Tensor): A tensor of shape (B, N, 3) representing the batch of point clouds.
        rot_mat (Tensor): A tensor of shape (B, 3, 3) representing the rotation matrices.
        trans_vec (Tensor): A tensor of shape (B, 3) representing the translation vectors.
        inverse (bool): If True, apply the inverse transform R^T @ (p - t).
        validate (bool): Whether to validate the input.

    Returns:
        A tensor of shape (B, N, 3) representing the set of points after rototranslation.
    """
    if validate:
        B, N, C = p.shape
        assert rot_mat.shape == (B, C, C)
        assert trans_vec.shape == (B, C)
    trans_vec = rearrange(trans_vec, "B i -> B 1 i")  # [B, 1, 3]
    if inverse:
        return einsum((p - trans_vec), rot_mat, "B N i, B i j -> B N j")
    return einsum(p, rot_mat, "B N i, B j i -> B N j") + trans_vec  # [B, N, 3]


def superimpose(fixed: Tensor, mobile: Tensor, mask: Optional[Tensor] = None) -> Tensor:
    """
    Superimpose two sets of coordinates using the Kabsch algorithm.

    Args:
        fixed (Tensor): A tensor of shape (B, N, 3) representing the fixed set of points.
        mobile (Tensor): A tensor of shape (B, N, 3) representing the mobile set of points.
        mask (Tensor): A tensor of shape (B, N) representing the mask of valid points.

    Returns:
        A tensor of shape (B, N, 3) representing the mobile set of points after superimposition.
    """
    rots, trans = kabsch(fixed, mobile, mask)
    return rototranslate(mobile, rots, trans)


def gdt_score(
    x: Tensor,
    y: Tensor,
    mask: Optional[Tensor] = None,
    thresholds: Sequence[float] = (1.0, 2.0, 4.0, 8.0),
    apply_superimpose: bool = True,
) -> Tensor:
    """
    Average distance-threshold coverage after one global least-squares fit.

    This retains RNA-FrameFlow's scGDT convention. A full GDT search would
    optimize separate subset alignments for each threshold.
    """
    if mask is None:
        mask = torch.ones_like(x[..., 0], dtype=torch.bool)

    if apply_superimpose:
        y = superimpose(x, y, mask)

    squared_distances = (x - y).pow(2).sum(dim=-1)
    scores = [
        masked_mean((squared_distances <= threshold**2).float(), mask, dim=-1)
        for threshold in thresholds
    ]
    return torch.stack(scores, dim=-1).mean(dim=-1)


def calc_rna_c4_c4_metrics(c4_pos, bond_tol=0.1, clash_tol=1.0):
    """Compute adjacent C4'-C4' distance validity and clash metrics."""
    from duetrna.models.metrics import calc_rna_c4_c4_metrics as trace_metrics

    return trace_metrics(c4_pos, bond_tol=bond_tol, clash_tol=clash_tol)
