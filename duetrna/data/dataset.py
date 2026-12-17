from __future__ import annotations

import functools as fn
import hashlib
import math
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import tree
import warnings
from pytorch_lightning import LightningDataModule
from torch.utils.data import Dataset, DataLoader
from torch.utils.data._utils.collate import default_collate
from torch.utils.data.distributed import DistributedSampler, dist

from duetrna.chemistry.residues import (
    COMMON_ATOM_ORDER,
    O3_P_BOND_MAX_ANGSTROM,
    O3_P_BOND_MIN_ANGSTROM,
    aatype9_to_aatype4,
)
from duetrna.chemistry.torsions import convert_na_aatype6_to_aatype9
from duetrna.data.features import pad_feats, parse_complex_feats, read_pkl
from duetrna.data.io import resolve_processed_paths
from duetrna.geometry.rigid import Rigid
from duetrna.data import data_transforms


NUM_NA_RESIDUE_ATOMS = 23
FILTER_CACHE_VERSION = 6


def _dist_available_and_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def _select_na_window(processed_feats: dict) -> dict:
    modeled_idx = processed_feats["modeled_idx"]
    min_idx = int(np.min(modeled_idx))
    max_idx = int(np.max(modeled_idx))
    del processed_feats["modeled_idx"]
    if processed_feats.get("na_modeled_idx") is None:
        processed_feats.pop("na_modeled_idx", None)
    return tree.map_structure(lambda x: x[min_idx : (max_idx + 1)], processed_feats)


class UnresolvedCovalentGeometry(ValueError):
    """An observed adjacent O3'-P contact is outside the accepted bond range."""


def load_chain_features(processed_file_path, data_conf):
    """Build masked dual-frame targets for one processed RNA chain."""
    processed_feats = parse_complex_feats(read_pkl(processed_file_path))
    require_clean_covalent = bool(data_conf.get("require_clean_covalent_targets", False))
    if require_clean_covalent and "covalent_edge_mask" not in processed_feats:
        raise ValueError(f"Missing required covalent supervision metadata: {processed_file_path}")
    if ("canonical_projection_mask" in processed_feats
            and np.asarray(processed_feats["atom_deoxy"]).any()):
        raise ValueError(
            f"Canonical RNA atom23 cache contains DNA-layout flags: {processed_file_path}. "
            "Rebuild this cache with process_rnasolo_canonical; source deoxy chemistry "
            "belongs in source_atom_deoxy, while canonical target atoms use RNA indexing."
        )
    processed_feats["is_na_residue_mask"] = (
        processed_feats["molecule_type_encoding"][:, 1] == 1
    ) | (processed_feats["molecule_type_encoding"][:, 2] == 1)
    processed_feats = _select_na_window(processed_feats)

    chain_feats = {
        "aatype": torch.tensor(processed_feats["aatype"]).long(),
        "all_atom_positions": torch.tensor(processed_feats["atom_positions"]).double(),
        "all_atom_mask": torch.tensor(processed_feats["atom_mask"]).double(),
        "atom_deoxy": torch.tensor(processed_feats["atom_deoxy"]).bool(),
    }
    na_mask = torch.as_tensor(processed_feats["is_na_residue_mask"]).bool()
    atom23_pos = chain_feats["all_atom_positions"][na_mask][:, :NUM_NA_RESIDUE_ATOMS]
    atom23_mask = chain_feats["all_atom_mask"][na_mask][:, :NUM_NA_RESIDUE_ATOMS]
    atom_deoxy = chain_feats["atom_deoxy"][na_mask]
    aatype = chain_feats["aatype"][na_mask]
    aatype9 = convert_na_aatype6_to_aatype9(aatype.clone(), deoxy_offset_mask=atom_deoxy)
    aatype4 = aatype9_to_aatype4(aatype9)

    na_chain_feats = {
        "aatype": aatype,
        "all_atom_positions": atom23_pos,
        "all_atom_mask": atom23_mask,
        "atom_deoxy": atom_deoxy,
    }
    na_chain_feats = data_transforms.prepare_dual_frame_batch(na_chain_feats)

    base_rigids = Rigid.from_tensor_4x4(na_chain_feats["base_rigidgroups_gt_frames"])
    sugar_rigids = Rigid.from_tensor_4x4(na_chain_feats["sugar_rigidgroups_gt_frames"])
    rel_rigids = Rigid.from_tensor_4x4(na_chain_feats["base_to_sugar_gt_frames"])

    final_feats = {
        "aatype4": aatype4,
        "aatype9": aatype9,
        "torsion_angles_sin_cos": na_chain_feats["torsion_angles_sin_cos"],
        "torsion_angles_mask": na_chain_feats["torsion_angles_mask"],
        "base_rotmats_1": base_rigids.get_rots().get_rot_mats(),
        "base_trans_1": base_rigids.get_trans(),
        "rel_rotmats_1": rel_rigids.get_rots().get_rot_mats(),
        "rel_trans_1": rel_rigids.get_trans(),
        "sugar_rotmats_1": sugar_rigids.get_rots().get_rot_mats(),
        "sugar_trans_1": sugar_rigids.get_trans(),
        "res_mask": na_chain_feats["base_to_sugar_gt_exists"].int(),
        "is_na_residue_mask": torch.ones_like(aatype9, dtype=torch.int32),
        "atom23_gt_positions": atom23_pos,
        "atom23_gt_mask": atom23_mask,
        "base_exists": na_chain_feats["base_rigidgroups_gt_exists"],
        "sugar_exists": na_chain_feats["sugar_rigidgroups_gt_exists"],
        "rel_exists": na_chain_feats["base_to_sugar_gt_exists"],
    }
    if require_clean_covalent:
        edge_validity = torch.as_tensor(processed_feats["covalent_edge_mask"]).double()
        if edge_validity.shape != na_mask.shape or not torch.all((edge_validity == 0) | (edge_validity == 1)):
            raise ValueError(f"Invalid covalent supervision metadata: {processed_file_path}")
        if not bool(na_mask.all()):
            raise ValueError(f"Expected an RNA-only canonical chain: {processed_file_path}")
        o3, phosphorus = COMMON_ATOM_ORDER["O3'"], COMMON_ATOM_ORDER["P"]
        measured = (atom23_mask[:-1, o3] > 0) & (atom23_mask[1:, phosphorus] > 0)
        distances = (atom23_pos[:-1, o3] - atom23_pos[1:, phosphorus]).norm(dim=-1)
        normal = (
            torch.isfinite(distances)
            & (distances >= O3_P_BOND_MIN_ANGSTROM)
            & (distances <= O3_P_BOND_MAX_ANGSTROM)
        )
        expected = torch.zeros_like(edge_validity, dtype=torch.bool)
        expected[:-1] = measured & normal
        if not torch.equal(edge_validity.bool(), expected):
            raise ValueError(f"Inconsistent covalent supervision metadata: {processed_file_path}")
        if bool((measured & ~normal).any()):
            raise UnresolvedCovalentGeometry(f"Unresolved covalent geometry in canonical training sample: {processed_file_path}")
    return final_feats


class PDBNABaseDataset(Dataset):
    def __init__(
        self,
        data_conf,
        is_training: bool,
        *,
        csv_path: str | Path | None = None,
        base_dir: str | Path | None = None,
    ):
        self._data_conf = data_conf
        self._is_training = is_training
        self._full_validation = not is_training and csv_path is not None
        self._csv_path = Path(csv_path or data_conf.csv_path).expanduser().resolve()
        self._base_dir = None if base_dir is None else Path(base_dir).expanduser().resolve()
        self._init_metadata_and_splits()

    @property
    def data_conf(self):
        return self._data_conf

    @property
    def is_training(self):
        return self._is_training

    def _init_metadata_and_splits(self):
        pdb_csv = resolve_processed_paths(
            pd.read_csv(self._csv_path), self._csv_path, base_dir=self._base_dir
        )
        required = {"modeled_na_seq_len", "quaternary_category", "num_protein_chains"}
        if missing := required - set(pdb_csv.columns):
            raise ValueError(f"Metadata {self._csv_path} is missing columns: {sorted(missing)}")
        lengths = pd.to_numeric(pdb_csv["modeled_na_seq_len"], errors="raise")
        if not np.isfinite(lengths).all() or ((lengths <= 0) | (lengths != np.floor(lengths))).any():
            raise ValueError(f"Metadata lengths must be positive integers: {self._csv_path}")
        pdb_csv["modeled_na_seq_len"] = lengths.astype(np.int64)
        filt = self.data_conf.filtering
        pdb_csv = pdb_csv[pdb_csv.modeled_na_seq_len <= filt.max_len]
        pdb_csv = pdb_csv[pdb_csv.modeled_na_seq_len >= filt.min_len]
        pdb_csv = pdb_csv[pdb_csv.quaternary_category == "homomer"]
        pdb_csv = pdb_csv[pdb_csv.num_protein_chains == 0]
        pdb_csv = pdb_csv.sort_values("modeled_na_seq_len", ascending=False)
        pdb_csv = self._filter_zero_mask_rows(pdb_csv)
        if pdb_csv.empty:
            raise ValueError(f"No usable RNA chains remain in {self._csv_path}")
        self.eligible_csv = pdb_csv.copy()

        if self.is_training:
            frac = float(self.data_conf.get("train_subset_fraction", 1.0))
            seed = int(self.data_conf.get("train_subset_seed", 123))
            if 0.0 < frac < 1.0:
                sample_n = max(1, int(round(len(pdb_csv) * frac)))
                pdb_csv = pdb_csv.sample(n=sample_n, random_state=seed, replace=False)
                pdb_csv = pdb_csv.sort_values("modeled_na_seq_len", ascending=False)
            self.csv = pdb_csv
        elif self._full_validation:
            self.csv = pdb_csv
        else:
            eval_csv = pdb_csv
            all_lengths = pdb_csv["modeled_na_seq_len"].unique()
            length_indices = (len(all_lengths) - 1) * np.linspace(0.0, 1.0, self.data_conf.num_eval_lengths)
            length_indices = length_indices.astype(int)
            eval_lengths = all_lengths[length_indices]
            eval_csv = eval_csv[eval_csv.modeled_na_seq_len.isin(eval_lengths)]
            eval_csv = eval_csv.groupby("modeled_na_seq_len").sample(
                self.data_conf.samples_per_eval_length,
                replace=True,
                random_state=int(self.data_conf.eval_seed),
            )
            self.csv = eval_csv.sort_values(["modeled_na_seq_len"], ascending=False)

    def _filter_cache_path(self, pdb_csv: pd.DataFrame) -> Path:
        csv_path = self._csv_path
        cache_dir = Path.cwd() / ".cache" / "duetrna_filter"
        cache_dir.mkdir(parents=True, exist_ok=True)
        processed_digest = hashlib.sha256()
        for raw_path in pdb_csv["processed_path"].astype(str):
            stat = Path(raw_path).stat()
            fingerprint = f"{raw_path}\0{stat.st_size}\0{stat.st_mtime_ns}\n"
            processed_digest.update(fingerprint.encode("utf-8"))
        signature = {
            "cache_version": FILTER_CACHE_VERSION,
            "require_clean_covalent_targets": bool(self.data_conf.get("require_clean_covalent_targets", False)),
            "csv_path": str(csv_path),
            "csv_mtime_ns": csv_path.stat().st_mtime_ns,
            "num_rows": int(len(pdb_csv)),
            "processed_files": processed_digest.hexdigest(),
        }
        digest = hashlib.md5(repr(signature).encode("utf-8")).hexdigest()
        return cache_dir / f"{digest}.pt"

    def _filter_zero_mask_rows(self, pdb_csv: pd.DataFrame) -> pd.DataFrame:
        cache_path = self._filter_cache_path(pdb_csv)
        if cache_path.exists():
            cache_payload = torch.load(cache_path, map_location="cpu", weights_only=True)
            valid_paths = set(cache_payload["valid_paths"])
            invalid_rows = cache_payload["invalid_rows"]
            keep_rows = pdb_csv["processed_path"].isin(valid_paths)
            if invalid_rows:
                warnings.warn(
                    f"Loaded cached DuetRNA zero-mask filtering with {len(invalid_rows)} dropped samples: "
                    + ", ".join(path for path, _ in invalid_rows[:5]),
                    RuntimeWarning,
                )
            return pdb_csv.loc[keep_rows].copy()

        keep_rows = []
        dropped_rows = []
        for row in pdb_csv.itertuples(index=False):
            feats = self._process_csv_row(row.processed_path)
            actual_length = int(feats["res_mask"].shape[0])
            if actual_length != int(row.modeled_na_seq_len):
                raise ValueError(
                    f"Metadata length {row.modeled_na_seq_len} does not match "
                    f"{actual_length} polymer positions in {row.processed_path}"
                )
            valid_res_count = int(torch.sum(feats["res_mask"]).item())
            keep = valid_res_count > 0
            keep_rows.append(keep)
            if not keep:
                dropped_rows.append((row.processed_path, int(row.modeled_na_seq_len)))

        if dropped_rows:
            warnings.warn(
                f"Filtered {len(dropped_rows)} DuetRNA samples with zero valid dual-frame residues: "
                + ", ".join(path for path, _ in dropped_rows[:5]),
                RuntimeWarning,
            )
        cache_payload = {
            "valid_paths": pdb_csv.loc[keep_rows, "processed_path"].tolist(),
            "invalid_rows": dropped_rows,
        }
        # DDP ranks can write the same cache concurrently.
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=cache_path.parent,
                prefix=f".{cache_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
            torch.save(cache_payload, temporary_path)
            os.replace(temporary_path, cache_path)
            temporary_path = None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        return pdb_csv.loc[keep_rows].copy()

    @fn.lru_cache(maxsize=100)
    def _process_csv_row(self, processed_file_path):
        return load_chain_features(processed_file_path, self.data_conf)

    def __getitem__(self, idx):
        row = self.csv.iloc[idx]
        final_feats = self._process_csv_row(row["processed_path"])
        sample_length = int(final_feats["res_mask"].shape[0])
        if sample_length != int(row["modeled_na_seq_len"]):
            raise ValueError(f"Metadata length does not match feature length in {row['processed_path']}")
        if int(torch.sum(final_feats["res_mask"]).item()) <= 0:
            raise ValueError(
                f"DuetRNA dataset produced a zero-mask sample after filtering: {row['processed_path']}"
            )
        out = {
            k: (v.float() if torch.is_tensor(v) and v.dtype == torch.float64 else v.clone() if torch.is_tensor(v) else torch.tensor(v))
            for k, v in final_feats.items()
        }
        out["sample_length"] = torch.tensor(sample_length, dtype=torch.long)
        return out

    def __len__(self):
        return len(self.csv)


class LengthDataset(torch.utils.data.Dataset):
    def __init__(self, samples_cfg):
        all_sample_lengths = range(
            samples_cfg.min_length,
            samples_cfg.max_length + 1,
            samples_cfg.length_step,
        )
        if samples_cfg.length_subset is not None:
            all_sample_lengths = [int(x) for x in samples_cfg.length_subset]
        all_sample_ids = []
        for length in all_sample_lengths:
            for sample_id in range(samples_cfg.samples_per_length):
                all_sample_ids.append((length, sample_id))
        self._all_sample_ids = all_sample_ids

    def __len__(self):
        return len(self._all_sample_ids)

    def __getitem__(self, idx):
        num_res, sample_id = self._all_sample_ids[idx]
        return {"num_res": num_res, "sample_id": sample_id}


class RNALengthBatcher:
    def __init__(
        self,
        sampler_cfg,
        metadata_csv,
        seed=123,
        shuffle=True,
        num_replicas=None,
        rank=None,
    ):
        self._sampler_cfg = sampler_cfg
        self._data_csv = metadata_csv.copy()
        self._data_csv["index"] = list(range(len(self._data_csv)))
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0
        self.max_batch_size = sampler_cfg.max_batch_size
        self.length_bucket_size = int(sampler_cfg.length_bucket_size)
        if self.length_bucket_size < 1:
            raise ValueError(f"length_bucket_size must be positive, got {self.length_bucket_size}")
        self._length_by_index = self._data_csv["modeled_na_seq_len"].to_numpy(dtype=np.int64)
        if num_replicas is None or rank is None:
            if _dist_available_and_initialized():
                auto_num_replicas = dist.get_world_size()
                auto_rank = dist.get_rank()
            else:
                auto_num_replicas = 1
                auto_rank = 0
        if num_replicas is None:
            self.num_replicas = auto_num_replicas
        else:
            self.num_replicas = num_replicas
        if rank is None:
            self.rank = auto_rank
        else:
            self.rank = rank
        if self.num_replicas < 1 or not 0 <= self.rank < self.num_replicas:
            raise ValueError("Distributed sampler requires 0 <= rank < num_replicas")
        if self._data_csv.empty:
            raise ValueError("Cannot batch an empty RNA dataset")
        if self.max_batch_size < 1 or self._sampler_cfg.max_num_res_squared < 1:
            raise ValueError("Batch size and residue budget must be positive")
        # Expose set_epoch through DataLoader.batch_sampler.sampler for Lightning.
        self.sampler = self

    def _epoch_indices(self):
        rng = torch.Generator()
        rng.manual_seed(self.seed + self.epoch)
        if self.shuffle:
            return torch.randperm(len(self._data_csv), generator=rng).tolist()
        return list(range(len(self._data_csv)))

    def _replica_csv_from_indices(self, indices, rank):
        if len(self._data_csv) >= self.num_replicas:
            return self._data_csv.iloc[indices[rank :: self.num_replicas]]
        return self._data_csv.iloc[[indices[rank % len(indices)]]]

    def _length_bucket_id(self, seq_len):
        return (int(seq_len) - 1) // self.length_bucket_size

    def _bucketed_groups(self, replica_csv):
        bucket_ids = replica_csv["modeled_na_seq_len"].map(self._length_bucket_id)
        bucketed_csv = replica_csv.assign(length_bucket=bucket_ids)
        return bucketed_csv.groupby("length_bucket", sort=True)

    def _bucket_max_batch_size(self, bucket_df):
        seq_len = int(bucket_df["modeled_na_seq_len"].max())
        work_per_sample = seq_len**2
        return min(self.max_batch_size, max(1, self._sampler_cfg.max_num_res_squared // work_per_sample))

    def _build_sample_order(self, replica_csv):
        sample_order = []
        for _, bucket_df in self._bucketed_groups(replica_csv):
            bucket_df = bucket_df.sort_values("modeled_na_seq_len", ascending=False, kind="mergesort")
            max_batch_size = self._bucket_max_batch_size(bucket_df)
            num_batches = math.ceil(len(bucket_df) / max_batch_size)
            for i in range(num_batches):
                batch_df = bucket_df.iloc[i * max_batch_size : (i + 1) * max_batch_size]
                sample_order.append(batch_df["index"].tolist())
        return sample_order

    def _batch_alignment_key(self, batch_indices):
        """Approximate padded pairwise work for cross-rank step alignment."""
        lengths = self._length_by_index[np.asarray(batch_indices, dtype=np.int64)]
        padded_len = int(lengths.max())
        return len(batch_indices) * padded_len**2, padded_len, len(batch_indices)

    def _aligned_replica_batches(self):
        """Build equal-count batches whose work quantiles line up across ranks."""
        indices = self._epoch_indices()
        target_batches = self._replica_batch_target()
        batches_by_rank = []

        for replica_rank in range(self.num_replicas):
            replica_csv = self._replica_csv_from_indices(indices, replica_rank)
            replica_batches = self._build_sample_order(replica_csv)
            if not replica_batches:
                raise ValueError(f"Replica {replica_rank} produced no batches.")

            # Repeat batches with a deterministic rank-local permutation before
            # cost alignment so the same sample is not always duplicated.
            padded_batches = list(replica_batches)
            pad_rng = torch.Generator()
            pad_rng.manual_seed(self.seed + self.epoch + 1_000_003 * replica_rank)
            while len(padded_batches) < target_batches:
                pad_order = (torch.randperm(len(replica_batches), generator=pad_rng).tolist()
                             if self.shuffle else list(range(len(replica_batches))))
                padded_batches.extend(replica_batches[i] for i in pad_order)
            padded_batches = padded_batches[:target_batches]
            padded_batches.sort(key=self._batch_alignment_key, reverse=True)
            batches_by_rank.append(padded_batches)

        shared_rng = torch.Generator()
        shared_rng.manual_seed(self.seed + self.epoch + 2_000_003)
        shared_order = (torch.randperm(target_batches, generator=shared_rng).tolist()
                        if self.shuffle else list(range(target_batches)))
        return [
            [replica_batches[i] for i in shared_order]
            for replica_batches in batches_by_rank
        ]

    def _count_batches_for_csv(self, replica_csv):
        total_batches = 0
        for _, bucket_df in self._bucketed_groups(replica_csv):
            max_batch_size = self._bucket_max_batch_size(bucket_df)
            total_batches += math.ceil(len(bucket_df) / max_batch_size)
        return total_batches

    def _replica_batch_target(self):
        indices = self._epoch_indices()
        return max(
            self._count_batches_for_csv(self._replica_csv_from_indices(indices, replica_rank))
            for replica_rank in range(self.num_replicas)
        )

    def _create_batches(self):
        self.sample_order = self._aligned_replica_batches()[self.rank]

    def __iter__(self):
        # Build batches on first next() so Lightning can call set_epoch() after iter().
        self._create_batches()
        self.epoch += 1
        yield from self.sample_order

    def set_epoch(self, epoch):
        """Standard distributed-sampler hook, including checkpoint resumes."""
        self.epoch = int(epoch)
        if hasattr(self, "sample_order"):
            del self.sample_order

    def __len__(self):
        if hasattr(self, "sample_order"):
            return len(self.sample_order)
        # Match the equalized per-rank batch count before iteration begins.
        return self._replica_batch_target()


def _pad_collate(batch):
    max_len = max(int(sample["res_mask"].shape[0]) for sample in batch)
    collated = default_collate([pad_feats(sample, max_len, use_torch=True) for sample in batch])
    return collated


def validate_disjoint_metadata(train_csv, validation_csv, *, group_column=None):
    """Reject reuse of feature files, deposited entries, or configured groups.

    Entry checks keep different chains/models of one PDB entry on one side.
    A supplied cluster column extends this check to homologous RNA groups.
    """
    overlap = set(train_csv["processed_path"]) & set(validation_csv["processed_path"])
    if overlap:
        raise ValueError(f"Training/validation feature files overlap: {sorted(overlap)[:5]}")

    def entry_ids(frame):
        entries = set()
        for column in ("pdb_name", "source_sample", "pdb_id", "source_entry_id"):
            if column not in frame:
                continue
            for value in frame[column].dropna().astype(str):
                match = re.match(r"^([0-9][a-zA-Z0-9]{3})(?:[_./:-]|$)", value.strip())
                if match:
                    entries.add(match.group(1).lower())
        return entries

    entry_overlap = entry_ids(train_csv) & entry_ids(validation_csv)
    if entry_overlap:
        raise ValueError(f"Training/validation PDB entries overlap: {sorted(entry_overlap)[:5]}")
    groups = [group_column] if group_column else []
    if not groups and "rna3db_component" in train_csv and "rna3db_component" in validation_csv:
        groups = ["rna3db_component"]
    for column in groups:
        if column not in train_csv or column not in validation_csv:
            raise ValueError(f"Validation group column {column!r} must exist in both metadata CSVs")
        values = []
        for frame in (train_csv, validation_csv):
            normalized = frame[column].fillna("").astype(str).str.strip()
            if group_column and normalized.eq("").any():
                raise ValueError(f"Validation group column {column!r} contains missing group identities")
            values.append(set(normalized[normalized.ne("")]))
        group_overlap = values[0] & values[1]
        if group_overlap:
            raise ValueError(f"Training/validation {column} groups overlap: {sorted(group_overlap)[:5]}")


class PDBNABaseDataModule(LightningDataModule):
    def __init__(self, data_cfg):
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.data_cfg = data_cfg
        self.data_train = None
        self.data_val = None
        self._train_loader = None
        self._val_loader = None

    def setup(self, stage=None):
        del stage
        self.data_train = PDBNABaseDataset(self.data_cfg, is_training=True)
        validation_path = self.data_cfg.validation_csv_path
        self.data_val = PDBNABaseDataset(
            self.data_cfg, is_training=False, csv_path=validation_path,
        )
        if validation_path:
            validate_disjoint_metadata(
                self.data_train.eligible_csv,
                self.data_val.eligible_csv,
                group_column=self.data_cfg.validation_group_column,
            )
        self._train_loader = None
        self._val_loader = None

    def train_dataloader(self, rank=None, num_replicas=None):
        if self._train_loader is None:
            num_workers = self.data_cfg.num_workers
            lb = RNALengthBatcher(
                self.data_cfg,
                self.data_train.csv,
                seed=int(self.data_cfg.seed),
                rank=rank,
                num_replicas=num_replicas,
            )
            # Reuse the length-bucket sampler with persistent spawn workers.
            self._train_loader = DataLoader(
                self.data_train,
                batch_sampler=lb,
                collate_fn=_pad_collate,
                num_workers=num_workers,
                multiprocessing_context="spawn" if num_workers > 0 else None,
                persistent_workers=num_workers > 0,
                prefetch_factor=None if num_workers == 0 else self.data_cfg.prefetch_factor,
                pin_memory=bool(self.data_cfg.pin_memory),
            )
        # Set the epoch before Lightning computes this loader's batch count.
        self._train_loader.batch_sampler.set_epoch(
            int(self.trainer.current_epoch) if self.trainer is not None else 0
        )
        return self._train_loader

    def val_dataloader(self):
        if self._val_loader is None:
            num_workers = int(self.data_cfg.val_num_workers)
            if _dist_available_and_initialized():
                val_samp = DistributedSampler(self.data_val, shuffle=False)
            else:
                val_samp = None
            self._val_loader = DataLoader(
                self.data_val,
                sampler=val_samp,
                shuffle=False,
                batch_size=int(self.data_cfg.eval_batch_size),
                collate_fn=_pad_collate,
                num_workers=num_workers,
                multiprocessing_context="spawn" if num_workers > 0 else None,
                persistent_workers=num_workers > 0,
                prefetch_factor=None if num_workers == 0 else int(self.data_cfg.val_prefetch_factor),
                pin_memory=bool(self.data_cfg.pin_memory),
            )
        return self._val_loader


__all__ = ["LengthDataset", "PDBNABaseDataset", "RNALengthBatcher", "PDBNABaseDataModule"]
