"""Time sampling, priors, and joint dual-frame geodesic integration."""
from __future__ import annotations

import torch
from scipy.spatial.transform import Rotation

from duetrna.geometry import so3 as so3_utils
from duetrna.geometry.coordinates import NM_TO_ANG_SCALE
from duetrna.geometry.rigid import create_rigid
from duetrna.models.reconstruction import (
    glycosidic_base_translation,
    reconstruct_atom23_trajectory,
)


def _derive_rel_from_absolute(base_trans, base_rotmats, sugar_trans, sugar_rotmats):
    base_rigids = create_rigid(base_rotmats, base_trans)
    sugar_rigids = create_rigid(sugar_rotmats, sugar_trans)
    rel_rigids = base_rigids.invert().compose(sugar_rigids)
    return rel_rigids.get_trans(), rel_rigids.get_rots().get_rot_mats()


def _centered_gaussian(num_batch, num_res, device, res_mask=None):
    """Sample zero-centered 3D Gaussian noise over active residues."""
    noise = torch.randn(num_batch, num_res, 3, device=device)
    if res_mask is None:
        return noise - torch.mean(noise, dim=-2, keepdims=True)
    mask = res_mask.to(device=noise.device, dtype=noise.dtype)[..., None]
    center = (noise * mask).sum(dim=-2, keepdim=True) / mask.sum(dim=-2, keepdim=True).clamp(min=1)
    return (noise - center) * mask


def _uniform_so3(num_batch, num_res, device):
    """Sample uniformly distributed 3x3 rotation matrices from SO(3)."""
    return torch.tensor(
        Rotation.random(num_batch * num_res).as_matrix(),
        device=device,
        dtype=torch.float32,
    ).reshape(num_batch, num_res, 3, 3)


class Interpolant:
    def __init__(self, cfg):
        self._cfg = cfg
        self._rots_cfg = cfg.rots
        self._sample_cfg = cfg.sampling
        if not 0 <= float(cfg.min_t) < 0.5:
            raise ValueError("interpolant.min_t must lie in [0, 0.5).")
        steps = self._sample_cfg.num_timesteps
        if int(steps) != steps or int(steps) < 2:
            raise ValueError("sampling.num_timesteps must be an integer of at least 2.")

    def set_device(self, device):
        self._device = device

    def sample_t(self, num_batch):
        """Sample training time inside the configured endpoint margin."""
        t = torch.rand(num_batch, device=self._device)
        return t * (1 - 2 * self._cfg.min_t) + self._cfg.min_t

    def _trans_euler_step(self, d_t, t, trans_1, trans_t):
        trans_vf = (trans_1 - trans_t) / (1 - t)
        return trans_t + trans_vf * d_t

    def _rots_euler_step(self, d_t, t, rotmats_1, rotmats_t):
        if self._rots_cfg.sample_schedule == "linear":
            scaling = 1 / (1 - t)
        elif self._rots_cfg.sample_schedule == "exp":
            scaling = self._rots_cfg.exp_rate
        else:
            raise ValueError(f"Unknown sample schedule {self._rots_cfg.sample_schedule}")
        return so3_utils.geodesic_t(scaling * d_t, rotmats_1, rotmats_t)


class DuetRNAInterpolant(Interpolant):
    def _sample_absolute_trans_prior(self, res_mask):
        return _centered_gaussian(*res_mask.shape, self._device, res_mask=res_mask) * NM_TO_ANG_SCALE

    def _sample_absolute_rot_prior(self, rotmats_1, res_mask):
        num_batch, num_res = res_mask.shape
        rotmats_0 = _uniform_so3(num_batch, num_res, self._device)
        return torch.where(res_mask[..., None, None].bool(), rotmats_0, rotmats_1)

    def _interpolate_absolute_trans(self, trans_0, trans_1, t, res_mask):
        trans_t = (1 - t[..., None]) * trans_0 + t[..., None] * trans_1
        return trans_t * res_mask[..., None]

    def _interpolate_absolute_rotmats(self, rotmats_0, rotmats_1, t, res_mask):
        rotmats_t = so3_utils.geodesic_t(t[..., None], rotmats_1, rotmats_0)
        return torch.where(res_mask[..., None, None].bool(), rotmats_t, rotmats_1)

    def corrupt_batch(self, batch):
        noisy_batch = dict(batch)
        res_mask = batch["res_mask"]
        num_batch, _ = res_mask.shape
        t = self.sample_t(num_batch)[:, None]
        noisy_batch["t"] = t
        base_trans_0 = self._sample_absolute_trans_prior(res_mask)
        base_rotmats_0 = self._sample_absolute_rot_prior(batch["base_rotmats_1"], res_mask)
        sugar_trans_0 = self._sample_absolute_trans_prior(res_mask)
        sugar_rotmats_0 = self._sample_absolute_rot_prior(batch["sugar_rotmats_1"], res_mask)
        noisy_batch["base_trans_t"] = self._interpolate_absolute_trans(
            base_trans_0, batch["base_trans_1"], t, res_mask
        )
        noisy_batch["base_rotmats_t"] = self._interpolate_absolute_rotmats(
            base_rotmats_0, batch["base_rotmats_1"], t, res_mask
        )
        noisy_batch["sugar_trans_t"] = self._interpolate_absolute_trans(
            sugar_trans_0, batch["sugar_trans_1"], t, res_mask
        )
        noisy_batch["sugar_rotmats_t"] = self._interpolate_absolute_rotmats(
            sugar_rotmats_0, batch["sugar_rotmats_1"], t, res_mask
        )
        return noisy_batch

    def sample_joint(self, num_batch, num_res, model):
        terminal_projection = str(self._sample_cfg.terminal_glycosidic_projection).lower()
        if terminal_projection not in {"none", "sugar_anchor"}:
            raise ValueError(f"Unknown terminal_glycosidic_projection: {terminal_projection!r}")
        res_mask = torch.ones(num_batch, num_res, device=self._device)
        batch = {"res_mask": res_mask}
        base_trans_0 = _centered_gaussian(num_batch, num_res, self._device) * NM_TO_ANG_SCALE
        base_rotmats_0 = _uniform_so3(num_batch, num_res, self._device)
        sugar_trans_0 = _centered_gaussian(num_batch, num_res, self._device) * NM_TO_ANG_SCALE
        sugar_rotmats_0 = _uniform_so3(num_batch, num_res, self._device)

        ts = torch.linspace(self._cfg.min_t, 1.0, self._sample_cfg.num_timesteps, device=self._device)
        t_1 = ts[0]
        base_traj = [(base_trans_0, base_rotmats_0)]
        sugar_traj = [(sugar_trans_0, sugar_rotmats_0)]

        for t_2 in ts[1:]:
            base_trans_t_1, base_rotmats_t_1 = base_traj[-1]
            sugar_trans_t_1, sugar_rotmats_t_1 = sugar_traj[-1]
            batch["base_trans_t"] = base_trans_t_1
            batch["base_rotmats_t"] = base_rotmats_t_1
            batch["sugar_trans_t"] = sugar_trans_t_1
            batch["sugar_rotmats_t"] = sugar_rotmats_t_1
            batch["t"] = torch.ones((num_batch, 1), device=self._device) * t_1
            with torch.no_grad():
                model_out = model(batch)

            pred_base_trans = model_out["pred_base_trans"]
            pred_base_rotmats = model_out["pred_base_rotmats"]
            pred_sugar_trans = model_out["pred_sugar_trans"]
            pred_sugar_rotmats = model_out["pred_sugar_rotmats"]
            if self._cfg.self_condition:
                batch["base_trans_sc"] = pred_base_trans
                batch["sugar_trans_sc"] = pred_sugar_trans

            d_t = t_2 - t_1
            base_traj.append((
                self._trans_euler_step(d_t, t_1, pred_base_trans, base_trans_t_1),
                self._rots_euler_step(d_t, t_1, pred_base_rotmats, base_rotmats_t_1),
            ))
            sugar_traj.append((
                self._trans_euler_step(d_t, t_1, pred_sugar_trans, sugar_trans_t_1),
                self._rots_euler_step(d_t, t_1, pred_sugar_rotmats, sugar_rotmats_t_1),
            ))
            t_1 = t_2

        base_trans_t_1, base_rotmats_t_1 = base_traj[-1]
        sugar_trans_t_1, sugar_rotmats_t_1 = sugar_traj[-1]
        batch["base_trans_t"] = base_trans_t_1
        batch["base_rotmats_t"] = base_rotmats_t_1
        batch["sugar_trans_t"] = sugar_trans_t_1
        batch["sugar_rotmats_t"] = sugar_rotmats_t_1
        batch["t"] = torch.ones((num_batch, 1), device=self._device) * ts[-1]
        with torch.no_grad():
            model_out = model(batch)

        pred_base_trans = model_out["pred_base_trans"]
        pred_base_rotmats = model_out["pred_base_rotmats"]
        pred_sugar_trans = model_out["pred_sugar_trans"]
        pred_sugar_rotmats = model_out["pred_sugar_rotmats"]
        pred_torsions = model_out["pred_torsions"]
        pred_aatype4 = torch.argmax(model_out["pred_base_logits"], dim=-1)
        if terminal_projection == "sugar_anchor":
            pred_base_trans = glycosidic_base_translation(
                pred_sugar_trans, pred_sugar_rotmats, pred_torsions,
                res_mask.bool(), pred_aatype4,
            )
        base_traj.append((pred_base_trans, pred_base_rotmats))
        sugar_traj.append((pred_sugar_trans, pred_sugar_rotmats))

        atom23_traj = reconstruct_atom23_trajectory(
            base_traj,
            sugar_traj,
            pred_torsions,
            torch.ones(num_batch, num_res, device=self._device, dtype=torch.bool),
            pred_aatype4,
        )
        return atom23_traj, pred_aatype4
