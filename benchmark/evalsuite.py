"""
RNA evaluation adapted from RNA-FrameFlow.

Some helper methods for angle computation have been taken from `graphein`:
https://github.com/a-r-j/graphein/blob/master/graphein/protein/tensor/angles.py#L448
Credits: Arian R. Jamasb
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import MDAnalysis as mda
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from Bio import SeqIO
from MDAnalysis.analysis import rms
from filelock import FileLock
from tqdm import tqdm

from benchmark import metrics
from duetrna.data.io import filter_metadata_by_split
from duetrna.sample_run import run_structures
from evaluation_analysis.common import (
    canonical_sample_id,
    is_final_pdb,
    parse_qtmclust_clusters,
    parse_tm2_output,
    training_reference_id,
    validate_qtmclust_membership,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKBONE_ATOMS = ("C3'",)


class EvalSuite:
    def __init__(self,
            save_dir,
            paths=None,
            constants=None,
            gpu_id1=0,
            gpu_id2=1,
            use_invfold=True,
            prefer_generated_fasta=False,
            load_models=True,
            seed=123,
            use_gpu=True,
        ):

        """
        Params:
            save_dir (str) : target directory to save temp files and metrics in torch's .pt format

            paths (cfg) : sub-config containing the following paths:
                - usalign_path (str) : filepath to ./USalign to compute TM-scores between generated samples and ground truth samples (novelty)
                - qtmclust_path (str) : filepath to ./qTMclust to compute TM-scores among generated samples (diversity)
                - tmscore_path (str) : filepath to ./TMscore to compute TM-scores between generated samples and predicted structures from structure predictor (scTM)
                - training_manifest (str, optional) : exported training-reference CSV for novelty evaluation
                - training_data_dir (str, optional) : directory containing reference PDBs when training_manifest is unset
                - training_metadata_path (str, optional) : metadata CSV paired with training_data_dir
                - split_dir (str, optional) : split manifest directory paired with training_metadata_path
                - reference_split (str, optional) : split name to select from split_dir (default: "train")

            constants (cfg) : sub-config containing the following constants:
                - seqlen_range (list[int, int]) : min-max sequence lengths to compare generated samples to
                - tm_thresh (float) : threshold in [0, 1] to consider two structures similar using TM-score
                - rmsd_thresh (float) : maximum RMSD between generated sample and predicted structure to be considered designable

            gpu_id1 (int) : GPU index for inverse folding model (gRNAde)
            gpu_id2 (int) : GPU index for structure prediction model (RhoFold)

            use_invfold (bool) : design sequences with gRNAde when prefer_generated_fasta is False
            prefer_generated_fasta (bool) : when True, require and score the generated FASTA beside each PDB
            load_models (bool) : whether to load predictors or use only the metric helpers
            use_gpu (bool) : use CUDA for predictors when available; False selects CPU

        Files/folders saved locally:
            - fwdfold_pdbs/ : directory containing all forward-folded samples in PDB format
            - invfold_seqs/ : directory containing all inverse-folded samples in FASTA format
            - final_metrics.pt : pytorch file of all global and local metrics computed by perform_eval
            - final_metrics_local.pt : structural metrics (C4' bond distances, bond angles, pseudo-dihedrals)
            - final_metrics_global.pt : batch diversity and novelty metrics
            - gen_list.list : text file containing scTM-valid sample filenames for US-align novelty evaluation
            - gt_list.list : all metadata reference structures in the selected split and length range
            - MASTER_QTM_RESULTS_*.txt : qTMclust results for all, valid, and evaluated samples
            - diversity_three_way.json : structural diversity metrics
            - MASTER_USALIGN_RESULTS.txt : text file (tsv) containing US-align module outputs
            - TMSCORE_TMP_RESULTS.txt: temporary text file containing computed TM-scores using TMscore module outputs
        """

        os.makedirs(save_dir, exist_ok=True)
        print (f"Created savedir: {save_dir}")

        grnade_save_path = os.path.join(save_dir, "invfold_seqs")
        rhofold_save_path = os.path.join(save_dir, "fwdfold_pdbs")

        self.save_dir = save_dir
        self.use_invfold = use_invfold
        self.prefer_generated_fasta = prefer_generated_fasta
        self.seed = int(seed)
        self.rhofold_checkpoint = (REPO_ROOT / "benchmark/checkpoints/RhoFold_pretrained.pt").resolve()

        self.usalign_path = paths.usalign_path
        self.qtmclust_path = paths.qtmclust_path
        self.tmscore_path = paths.tmscore_path
        self.metadata_path = getattr(paths, "training_metadata_path", None)
        self.gt_dir = getattr(paths, "training_data_dir", None)
        self.training_manifest = getattr(paths, "training_manifest", None)
        self._training_reference_paths = None
        self.split_dir = getattr(paths, "split_dir", None)
        self.reference_split = getattr(paths, "reference_split", "train")
        self.novelty_reference_scope = "all_metadata_structures_in_selected_split_and_length_range"

        self.tm_thresh = constants.tm_thresh
        self.rmsd_thresh = constants.rmsd_thresh
        self.metadata_len_filter = constants.seqlen_range

        self.grnade_save_path = grnade_save_path
        self.rhofold_save_path = rhofold_save_path

        self.gRNAde_module = None
        if load_models:
            from external_tools.rhofold_api.rhofold.rf import RhoFold
            from external_tools.rhofold_api.rhofold.config import rhofold_config

            if self.use_invfold:
                from external_tools.grnade_api.gRNAde import gRNAde

                self.gRNAde_module = gRNAde(
                    split='all', max_num_conformers=1, gpu_id=gpu_id1,
                    device=f"cuda:{gpu_id1}" if use_gpu and torch.cuda.is_available() else "cpu",
                )
            self.rhofold = RhoFold(rhofold_config)

            self.rhofold.load_state_dict(torch.load(self.rhofold_checkpoint, map_location=torch.device('cpu'), weights_only=False)['model'])
            self.rhofold.eval()
            self.device = f"cuda:{gpu_id2}" if use_gpu and torch.cuda.is_available() else "cpu"
            self.rhofold = self.rhofold.to(self.device)

        if not os.path.exists(grnade_save_path):
            print (f"Creating directory for gRNAde generated sequences: {grnade_save_path}")
            os.mkdir(grnade_save_path)

        if not os.path.exists(rhofold_save_path):
            print (f"Creating directory for RhoFold predicted structures: {rhofold_save_path}")
            os.mkdir(rhofold_save_path)

    def _fold_cache_identity(self, sequence):
        """Build a cache key dict from sequence and RhoFold checkpoint metadata."""
        stat = self.rhofold_checkpoint.stat()
        return {
            "sequence": str(sequence),
            "predictor": "RhoFold-single-sequence-v1",
            "checkpoint": str(self.rhofold_checkpoint),
            "checkpoint_size": stat.st_size,
            "checkpoint_mtime_ns": stat.st_mtime_ns,
        }

    def _seed_sample(self, sample_id):
        """Derive a deterministic per-sample RNG seed from self.seed and sample_id."""
        digest = hashlib.sha256(f"{self.seed}:{sample_id}".encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "big") % (2 ** 32)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        return seed

    @staticmethod
    def _fold_cache_matches(pdb_path, identity):
        pdb_path = Path(pdb_path)
        try:
            if not pdb_path.is_file() or pdb_path.stat().st_size == 0:
                return False
            saved = json.loads(pdb_path.with_suffix(".json").read_text(encoding="utf-8"))
            return saved == identity
        except (OSError, ValueError):
            return False

    @staticmethod
    def _ordered_backbone_positions(universe):
        """Extract BACKBONE_ATOMS coordinates ordered by residue index."""
        positions = []
        for residue in universe.residues:
            for name in BACKBONE_ATOMS:
                atoms = residue.atoms.select_atoms(f"name {name}")
                if len(atoms) != 1:
                    raise ValueError(
                        f"Residue {residue.resid} requires one {name} atom; found {len(atoms)}"
                    )
                positions.append(atoms.positions[0])
        if not positions:
            raise ValueError("No RNA backbone atoms found")
        return np.asarray(positions)

    def _find_generated_fasta(self, gen_fp):
        fasta_fp = os.path.splitext(gen_fp)[0] + ".fasta"
        return fasta_fp if os.path.exists(fasta_fp) else None

    def _is_eval_pdb_name(self, name):
        """Return True for final generated sample PDBs, excluding trajectories."""
        return is_final_pdb(Path(name))

    def _list_eval_pdb_names(self, gen_dir):
        return [
            name
            for name in sorted(os.listdir(gen_dir))
            if self._is_eval_pdb_name(name) and os.path.isfile(os.path.join(gen_dir, name))
        ]

    def _write_pdb_name_list(self, path, names):
        with open(path, "w", encoding="utf-8") as handle:
            for name in names:
                handle.write(f"{name}\n")

    def _qtm_cluster_count(self, gen_dir, names, label):
        """Run qTMclust on the specified generated PDBs."""
        if not names:
            return 0
        list_path = os.path.join(self.save_dir, f"gen_list_{label}.list")
        result_path = os.path.join(self.save_dir, f"MASTER_QTM_RESULTS_{label}.txt")
        self._write_pdb_name_list(list_path, names)
        subprocess.run(
            [
                self.qtmclust_path,
                "-mol",
                "RNA",
                "-dir",
                os.path.join(str(gen_dir), ""),
                list_path,
                "-TMcut",
                str(self.tm_thresh),
                "-o",
                result_path,
            ],
            check=True,
        )
        clusters = parse_qtmclust_clusters(result_path)
        validate_qtmclust_membership(
            clusters,
            names,
            normalize_member=lambda member: canonical_sample_id(member) + ".pdb",
        )
        return len(clusters)

    @staticmethod
    def _record_sctm(record):
        value = record.get("max_scTM")
        try:
            score = float(value)
        except (TypeError, ValueError):
            return None
        return score if math.isfinite(score) else None

    def _compute_three_way_diversity(self, gen_dir, evaluated_records):
        """Compute all-sample diversity (D_raw), valid-set diversity (D_valid), and unique-valid yield (Y_UV).

        G is the set of generated PDBs (N=|G|) and V is the scTM-valid subset (M=|V|).
        """
        generated_names = self._list_eval_pdb_names(gen_dir)
        generated_set = set(generated_names)
        successful_set = set()
        valid_set = set()
        for record in evaluated_records:
            name = f"{record['pdb_name']}.pdb"
            score = self._record_sctm(record)
            if name not in generated_set or score is None:
                continue
            successful_set.add(name)
            if score >= self.tm_thresh:
                valid_set.add(name)
        successful_names = sorted(successful_set)
        valid_names = sorted(valid_set)

        n_generated = len(generated_names)
        n_successful = len(successful_names)
        n_valid = len(valid_names)
        if n_generated == 0:
            raise ValueError("Cannot compute diversity: no generated PDB files were found")

        clusters_generated = self._qtm_cluster_count(gen_dir, generated_names, "all_generated")
        clusters_valid = self._qtm_cluster_count(gen_dir, valid_names, "sctm_valid")
        clusters_successful = (
            clusters_generated if successful_names == generated_names
            else self._qtm_cluster_count(gen_dir, successful_names, "successful_eval")
        )
        summary = {
            "definition": {
                "validity": f"max scTM >= {self.tm_thresh}",
                "D_raw": "K(G) / N",
                "D_valid": "K(V) / M",
                "Y_UV": "K(V) / N",
            },
            "N_generated": n_generated,
            "S_successful_self_consistency": n_successful,
            "M_valid": n_valid,
            "K_generated": clusters_generated,
            "K_successful_self_consistency": clusters_successful,
            "K_valid": clusters_valid,
            "D_raw": clusters_generated / n_generated,
            "D_valid": None if n_valid == 0 else clusters_valid / n_valid,
            "Y_UV": clusters_valid / n_generated,
            "D_evaluated": None if n_successful == 0 else clusters_successful / n_successful,
            "self_consistency_success_rate": n_successful / n_generated,
            "valid_yield": n_valid / n_generated,
        }
        with open(os.path.join(self.save_dir, "diversity_three_way.json"), "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
            handle.write("\n")
        return summary

    def _load_generated_sequence_records(self, fasta_fp, n_seqs_per_bb):
        records = list(SeqIO.parse(fasta_fp, "fasta"))
        if not records:
            raise ValueError(f"Generated FASTA is empty: {fasta_fp}")
        return records[:n_seqs_per_bb]

    def _audit_invfold_input(self, gen_fp):
        atom_names = set()
        residue_names = set()
        with open(gen_fp, "r", encoding="utf-8") as handle:
            for raw_line in handle:
                if not raw_line.startswith("ATOM"):
                    continue
                atom_names.add(raw_line[12:16].strip())
                residue_names.add(raw_line[17:20].strip())
        return {
            "has_base_anchor": bool({"N1", "N9"} & atom_names),
            "residue_names": sorted(residue_names),
        }

    def perform_eval(self, gen_dir, flatten_dir=False, exclude=None):
        """Run self-consistency, diversity, novelty, and backbone geometry evaluations.

        Args:
            gen_dir: Directory containing generated samples (or length_* subdirs if flatten_dir=True).
            flatten_dir: Copy length_* subdirectories into ``flattened_samples/`` as ``<len>_na_sample_<idx>.pdb``.
            exclude: Optional subset of ``["struct_dihedrals", "struct_bond_angles", "struct_bond_dist", "batch_pdbTM"]`` to skip.

        Returns:
            Dictionary of computed metrics. Writes ``final_metrics.pt`` and marks
            ``evaluation_status.json`` complete only when all requested steps succeed.
        """
        status_path = Path(self.save_dir) / "evaluation_status.json"
        final_path = Path(self.save_dir) / "final_metrics.pt"
        final_path.unlink(missing_ok=True)
        for name in (
            "final_metrics_scrmsd_ranked_samples_dict.pt",
            "final_metrics_scrmsd_ranked_samples_arr.pt",
            "final_metrics_local.pt", "final_metrics_global.pt",
            "diversity_three_way.json", "partial_self_consistency.pt",
        ):
            (Path(self.save_dir) / name).unlink(missing_ok=True)
        status = {"state": "running", "generated_directory": str(Path(gen_dir).resolve())}
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        try:
            result = self._perform_eval(gen_dir, flatten_dir=flatten_dir, exclude=exclude or [])
        except Exception as error:
            status.update(state="failed", error=f"{type(error).__name__}: {error}")
            status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
            raise
        status["state"] = "complete"
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        return result

    def _perform_eval(self, gen_dir, flatten_dir=False, exclude=()):
        """Execute the evaluation stages and save intermediate and final metric files."""

        structural_eval_dict = {
            "struct_dihedrals": self._compute_dihedral_angles,
            "struct_bond_angles": self._compute_bond_angles,
            "struct_bond_dist": self._compute_c4_to_c4_distance,
        }

        batch_eval_dict = {
            "batch_pdbTM": self._compute_usalign_metrics
        }

        all_keys = list(structural_eval_dict.keys()) + list(batch_eval_dict.keys())
        final_metric_dict = {key:[] for key in all_keys}

        if flatten_dir:
            print ("Flattening directory ...")
            FWD_PATH = os.path.join(self.save_dir, "flattened_samples")
            self._flatten_dir(gen_dir, FWD_PATH)
            gen_dir = FWD_PATH

        os.makedirs(self.save_dir, exist_ok=True)

        reference_names = self._prepare_reference_names(exclude)

        scrmsd_sample_list = self._get_designable_samples(gen_dir)
        ranked_designable_seqlen_sample_dict = self._rank_samples_by_length(scrmsd_sample_list)
        flattened_ranked_designable_seqlen_sample_arr = [
            record for records in ranked_designable_seqlen_sample_dict.values() for record in records
        ]
        expected_names = set(self._list_eval_pdb_names(gen_dir))
        scored_names = [f"{record['pdb_name']}.pdb" for record in flattened_ranked_designable_seqlen_sample_arr]
        if set(scored_names) != expected_names or len(scored_names) != len(expected_names):
            raise ValueError("Self-consistency records must cover each generated sample exactly once")
        for record in flattened_ranked_designable_seqlen_sample_arr:
            score = self._record_sctm(record)
            if score is None or not 0 <= score <= 1 or not math.isfinite(float(record["min_scRMSD"])):
                raise ValueError("Self-consistency records contain invalid scores")
        torch.save(ranked_designable_seqlen_sample_dict,
                   Path(self.save_dir) / "final_metrics_scrmsd_ranked_samples_dict.pt")
        torch.save(flattened_ranked_designable_seqlen_sample_arr,
                   Path(self.save_dir) / "final_metrics_scrmsd_ranked_samples_arr.pt")
        valid_names = sorted({
            f"{record['pdb_name']}.pdb"
            for record in flattened_ranked_designable_seqlen_sample_arr
            if (score := self._record_sctm(record)) is not None and score >= self.tm_thresh
        })
        self._write_pdb_name_list(
            os.path.join(self.save_dir, "gen_list.list"), valid_names
        )

        diversity_summary = self._compute_three_way_diversity(
            gen_dir,
            flattened_ranked_designable_seqlen_sample_arr,
        )
        final_metric_dict["batch_clusters"] = [diversity_summary["D_raw"]]
        final_metric_dict["batch_clusters_valid"] = [diversity_summary["D_valid"]]
        final_metric_dict["unique_valid_yield"] = [diversity_summary["Y_UV"]]
        final_metric_dict["diversity_counts"] = diversity_summary
        final_metric_dict["batch_pdbTM_reference_scope"] = self.novelty_reference_scope
        final_metric_dict["batch_pdbTM_generated_scope"] = "sctm_valid_samples"
        final_metric_dict["batch_pdbTM_reference_count"] = len(reference_names)
        final_metric_dict["excluded_metrics"] = list(exclude)

        try:
            for eval_name, func in structural_eval_dict.items():
                if eval_name not in exclude:
                    print (f"#### Performing eval: '{eval_name}'")
                    for sample_name in self._list_eval_pdb_names(gen_dir):
                        fp = os.path.join(gen_dir, sample_name)
                        uni = mda.Universe(fp, format="PDB")
                        c4p_atoms = uni.select_atoms("name C4'")
                        c4p_coords = torch.from_numpy(c4p_atoms.positions)

                        ret_arr = func(c4p_coords)
                        final_metric_dict[eval_name].extend(ret_arr)
                    print (f"\tComputed {len(final_metric_dict[eval_name])}-long array ...")
        except Exception as e:
            raise RuntimeError("Structural metric computation failed") from e

        final_metric_dict_struct = {key: final_metric_dict[key] for key in list(structural_eval_dict.keys())}
        torch.save(
            final_metric_dict_struct,
            os.path.join(self.save_dir, "final_metrics_local.pt")
        )

        try:
            for eval_name, func in batch_eval_dict.items():
                if eval_name not in exclude:
                    print (f"#### Performing eval: '{eval_name}'")
                    ret_arr = func(gen_dir)
                    final_metric_dict[eval_name].extend(ret_arr)
        except Exception as e:
            raise RuntimeError("External-tool metric computation failed") from e

        final_metric_dict_tools = {
            key: final_metric_dict[key]
            for key in [
                "batch_clusters",
                "batch_clusters_valid",
                "unique_valid_yield",
                "diversity_counts",
                "batch_pdbTM_reference_scope",
                "batch_pdbTM_generated_scope",
                "batch_pdbTM_reference_count",
                *list(batch_eval_dict.keys()),
            ]
        }
        torch.save(
            final_metric_dict_tools,
            os.path.join(self.save_dir, "final_metrics_global.pt")
        )

        torch.save(
            final_metric_dict,
            os.path.join(self.save_dir, "final_metrics.pt")
        )

        return final_metric_dict

    def _prepare_reference_names(self, exclude):
        """Resolve training reference structure names from training_manifest or metadata_path/gt_dir."""
        self._training_reference_paths = None
        if "batch_pdbTM" in exclude:
            self.novelty_reference_scope = "excluded"
            return []
        if self.training_manifest:
            from evaluation_analysis.diversity import load_training_manifest

            self._training_reference_paths = load_training_manifest(Path(self.training_manifest))
            self.novelty_reference_scope = "all_training_structures"
            return [training_reference_id(index) for index in range(len(self._training_reference_paths))]
        if not self.metadata_path or not self.gt_dir:
            raise ValueError(
                "Novelty requires paths.training_manifest, or both "
                "paths.training_metadata_path and paths.training_data_dir"
            )
        self.novelty_reference_scope = "all_metadata_structures_in_selected_split_and_length_range"
        metadata_df = filter_metadata_by_split(
            pd.read_csv(self.metadata_path),
            split_dir=self.split_dir,
            split_name=self.reference_split,
        )
        metadata_df = metadata_df[metadata_df['modeled_na_seq_len'] >= self.metadata_len_filter[0]]
        metadata_df = metadata_df[metadata_df['modeled_na_seq_len'] <= self.metadata_len_filter[1]]
        names = sorted(set(metadata_df["pdb_name"].astype(str)))
        if not names:
            raise ValueError("No reference structures remain after split and length filtering")
        missing = [name for name in names if not os.path.isfile(os.path.join(self.gt_dir, f"{name}.pdb"))]
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} reference PDBs required by the metadata: {missing[:5]}"
            )
        self._write_pdb_name_list(
            os.path.join(self.save_dir, "gt_list.list"), [f"{name}.pdb" for name in names],
        )
        return names

    def _flatten_dir(self, gen_dir, FWD_PATH):
        root = Path(gen_dir)
        lock = root / ".generation.lock"
        with FileLock(lock, timeout=0) if lock.exists() else nullcontext():
            structures = run_structures(root)
            target = Path(FWD_PATH)
            target.mkdir(parents=True, exist_ok=True)
            for path in target.iterdir():
                if path.suffix.lower() in {".pdb", ".fasta"}:
                    path.unlink()
            for sample_id, path in structures.items():
                shutil.copy2(path, target / f"{sample_id}.pdb")
                fasta = path.with_suffix(".fasta")
                if not fasta.is_file() and path.stem.startswith("na_"):
                    fasta = path.with_name(path.stem[3:] + ".fasta")
                if fasta.is_file():
                    shutil.copy2(fasta, target / f"{sample_id}.fasta")

    def _compute_c4_to_c4_distance(self, coords):
        """Return the mean adjacent-residue C4' distance for one backbone coordinate tensor."""
        rolled_coords = torch.roll(coords, shifts=1, dims=0)
        dist = torch.linalg.norm((coords - rolled_coords), dim=-1, ord=2)[1:].mean().item()
        return [dist]

    def _compute_dihedral_angles(self, coords):
        """Return consecutive C4' pseudo-dihedral angles for one backbone coordinate tensor."""
        def _dihedral_angle_helper(a, b, c, d, eps = 1e-7):
            eps = torch.tensor(eps, device=a.device) # type: ignore

            bc = F.normalize(b - c, dim=-1)
            n1 = torch.cross(F.normalize(a - b, dim=-1), bc, dim=-1)
            n2 = torch.cross(bc, F.normalize(c - d, dim=-1), dim=-1)
            x = (n1 * n2).sum(dim=-1)
            x = torch.clamp(x, -1 + eps, 1 - eps)
            x[x.abs() < eps] = eps

            y = (torch.cross(n1, bc, dim=-1) * n2).sum(dim=-1)
            return torch.atan2(y, x).numpy().tolist()

        C4_i0 = coords[0:-3, :]
        C4_i1 = coords[1:-2, :]
        C4_i2 = coords[2:-1, :]
        C4_i3 = coords[3:, :]
        angles = _dihedral_angle_helper(C4_i0, C4_i1, C4_i2, C4_i3)
        return angles

    def _compute_bond_angles(self, coords):
        """Return consecutive C4' triplet bond angles for one backbone coordinate tensor."""
        def _to_ang_helper(a, b, c):
            if a.ndim == 1:
                a = a.unsqueeze(0)
            if b.ndim == 1:
                b = b.unsqueeze(0)
            if c.ndim == 1:
                c = c.unsqueeze(0)

            ba = b - a
            bc = b - c
            denominator = torch.norm(ba, dim=-1) * torch.norm(bc, dim=-1)
            if torch.any(denominator == 0):
                raise ValueError("Bond angle is undefined for coincident C4' atoms")
            cosine = (ba * bc).sum(dim=-1) / denominator
            return torch.acos(cosine.clamp(-1.0, 1.0)).numpy().tolist()

        C4_i0 = coords[0:-2, :]
        C4_i1 = coords[1:-1, :]
        C4_i2 = coords[2:, :]
        angles = _to_ang_helper(C4_i0, C4_i1, C4_i2)
        return angles

    @torch.no_grad()
    def _get_designable_samples(self, gen_dir, n_seqs_per_bb=8):
        """Score self-consistency (scTM, scRMSD, scGDT) for every generated PDB.

        For each structure:
            1. Obtain sequences from the sibling generated FASTA (GS) or gRNAde inverse folding (IF).
            2. Forward-fold each sequence with RhoFold.
            3. Compare predicted and generated backbones; raise if any sample fails.
        """

        from external_tools.rhofold_api.rhofold.utils.alphabet import get_features

        gen_pdb_rmsds = []
        failures = []

        pbar = tqdm(self._list_eval_pdb_names(gen_dir))
        for pdb_name in pbar:
            pbar.set_description(pdb_name)
            gen_fp = os.path.join(gen_dir, pdb_name)

            try:
                seqlen = int(pdb_name.split("_")[0])
                pdb_stem = os.path.splitext(pdb_name)[0]
                sample_seed = self._seed_sample(pdb_stem)

                out_fp = os.path.join(self.grnade_save_path, f"{pdb_stem}.fasta")

                generated_fasta_fp = self._find_generated_fasta(gen_fp)

                if self.prefer_generated_fasta:
                    if generated_fasta_fp is None:
                        raise FileNotFoundError(
                            f"prefer_generated_fasta=True requires a generated FASTA beside {gen_fp}"
                        )
                    gen_seqs = self._load_generated_sequence_records(
                        generated_fasta_fp,
                        n_seqs_per_bb=n_seqs_per_bb,
                    )
                elif self.use_invfold:
                    audit = self._audit_invfold_input(gen_fp)
                    if not audit["has_base_anchor"]:
                        raise ValueError(
                            "gRNAde-compatible inverse-fold input is missing N1/N9 base-anchor atoms; "
                            f"residue names seen: {audit['residue_names']}"
                        )
                    if self.gRNAde_module is None:
                        raise RuntimeError("gRNAde module was not loaded although use_invfold=True.")
                    gen_seqs, _, _, _ = self.gRNAde_module.design_from_pdb_file(
                        pdb_filepath=gen_fp,
                        output_filepath=out_fp,
                        n_samples=n_seqs_per_bb,
                        temperature=0.1,
                        seed=sample_seed,
                    )
                elif generated_fasta_fp is not None:
                    gen_seqs = self._load_generated_sequence_records(
                        generated_fasta_fp,
                        n_seqs_per_bb=n_seqs_per_bb,
                    )
                else:
                    raise ValueError(
                        "No generated FASTA found beside the PDB and use_invfold=False. "
                        "Enable inverse folding or provide generated FASTA files."
                    )

                if not gen_seqs:
                    raise ValueError("No sequences available for forward folding")
                for seq in gen_seqs:
                    sequence = str(seq.seq)
                    if len(sequence) != seqlen or set(sequence) - set("ACGU"):
                        raise ValueError(f"Expected {seqlen} canonical RNA bases, received {sequence!r}")
                torch.cuda.empty_cache()
                gc.collect()

                seq_files = []
                for seq_idx, seq in enumerate(gen_seqs):
                    updated_fasta_stem = f"{pdb_stem}_{seq_idx}"
                    new_out_fp = os.path.join(self.grnade_save_path, f"{updated_fasta_stem}.fasta")
                    seq_files.append([
                        new_out_fp,
                        updated_fasta_stem,
                        seq_idx,
                        self._fold_cache_identity(seq.seq),
                    ])
                    SeqIO.write([seq], new_out_fp, "fasta")

                for rec in seq_files:
                    seq_fp, fasta_fn, seq_idx, cache_identity = rec

                    rhofold_out_fp = os.path.join(self.rhofold_save_path, f'{fasta_fn}.pdb')
                    if self._fold_cache_matches(rhofold_out_fp, cache_identity):
                        continue
                    cache_path = Path(rhofold_out_fp).with_suffix(".json")
                    cache_path.unlink(missing_ok=True)

                    input_a3m = input_fas = seq_fp

                    data_dict = get_features(input_fas, input_a3m)

                    outputs = self.rhofold(
                        tokens=data_dict['tokens'].to(self.device),
                        rna_fm_tokens=data_dict['rna_fm_tokens'].to(self.device),
                        seq=data_dict['seq'],
                    )

                    output = outputs[-1]
                    unrelaxed_model = rhofold_out_fp
                    node_cords_pred = output['cord_tns_pred'][-1].squeeze(0)

                    self.rhofold.structure_module.converter.export_pdb_file(
                        data_dict['seq'],
                        node_cords_pred.data.cpu().numpy(),
                        path=unrelaxed_model,
                        chain_id=None,
                        confidence=output['plddt'][0].data.cpu().numpy(),
                        logger=None
                    )
                    cache_path.write_text(json.dumps(cache_identity, indent=2) + "\n", encoding="utf-8")

                    torch.cuda.empty_cache()
                    gc.collect()

                gen_uni = mda.Universe(gen_fp, format="PDB")
                gen_backbone = self._ordered_backbone_positions(gen_uni)

                cur_min_rmsd = float("inf")
                cur_max_scTM = float("-inf")
                cur_max_scGDT = float("-inf")
                cur_scGDT_at_min_rmsd = float("-inf")
                cur_best_pred_pdb_name = ""
                cur_best_tm_pred_pdb_name = ""
                n_res = len(gen_backbone) // len(BACKBONE_ATOMS)

                for k in range(len(gen_seqs)):
                    rhofold_fp = os.path.join(self.rhofold_save_path, f"{pdb_stem}_{k}.pdb")
                    if not os.path.exists(rhofold_fp):
                        raise FileNotFoundError(rhofold_fp)
                    rf_uni = mda.Universe(rhofold_fp, format="PDB")
                    pred_backbone = self._ordered_backbone_positions(rf_uni)

                    if gen_backbone.shape != pred_backbone.shape or len(gen_backbone) != seqlen:
                        raise ValueError("Generated and folded coordinates must match the requested length")

                    tm = self._compute_tm_score(
                                gen_path=gen_fp,
                                pred_path=rhofold_fp,
                                gen_pdb_name=pdb_name,
                                pred_pdb_name=f"{pdb_stem}_{k}.pdb"
                            )

                    gdt = self._compute_gdt(
                                gen_backbone,
                                pred_backbone,
                            )

                    r_score = rms.rmsd(
                                gen_backbone,
                                pred_backbone,
                                center=True,
                                superposition=True
                            )

                    # Track max scTM and min scRMSD independently across N_seq candidates (RNA-FrameFlow convention).
                    if cur_max_scTM < tm:
                        cur_max_scTM = tm
                        cur_best_tm_pred_pdb_name = f"{pdb_stem}_{k}"
                    if cur_max_scGDT < gdt:
                        cur_max_scGDT = gdt

                    if cur_min_rmsd > r_score:
                        cur_min_rmsd = r_score
                        cur_best_pred_pdb_name = f"{pdb_stem}_{k}"
                        cur_scGDT_at_min_rmsd = gdt

                if not all(math.isfinite(float(value)) for value in (cur_min_rmsd, cur_max_scTM, cur_max_scGDT)):
                    raise ValueError("Self-consistency metrics contain a non-finite value")
                gen_pdb_rmsds.append({
                    "gen_dir": gen_dir,
                    "pdb_name": pdb_stem,
                    "min_scRMSD": cur_min_rmsd,
                    "n_res": n_res,
                    "cur_best_pred_pdb_name": cur_best_pred_pdb_name,
                    "cur_best_tm_pred_pdb_name": cur_best_tm_pred_pdb_name,
                    "max_scTM": cur_max_scTM,
                    "scGDT_at_min_scRMSD": cur_scGDT_at_min_rmsd,
                    "max_scGDT": cur_max_scGDT,
                    "seqlen": seqlen,
                    "use_invfold": self.use_invfold,
                    "prefer_generated_fasta": self.prefer_generated_fasta,
                    "evaluation_seed": self.seed,
                    "sample_seed": sample_seed,
                    "sequence_count": len(gen_seqs),
                })
            except Exception as e:
                failures.append({"sample": pdb_name, "error": f"{type(e).__name__}: {e}"})
                print(f"[EvalSuite] Failed {pdb_name}: {e}")
                torch.cuda.empty_cache()
                gc.collect()

        failure_path = Path(self.save_dir) / "failed_samples.json"
        failure_path.write_text(json.dumps(failures, indent=2) + "\n", encoding="utf-8")
        if failures:
            torch.save(gen_pdb_rmsds, Path(self.save_dir) / "partial_self_consistency.pt")
            raise RuntimeError(f"Self-consistency failed for {len(failures)} samples; see {failure_path}")
        if not gen_pdb_rmsds:
            raise ValueError("No generated RNA samples were evaluated")
        return gen_pdb_rmsds

    def _rank_samples_by_length(self, sample_arr, rankby="min_scRMSD"):
        """Group sample records by sequence length (`n_res`) and sort each group by `rankby`."""

        if rankby not in {"min_scRMSD", "max_scTM", "max_scGDT"}:
            raise ValueError(f"Unsupported self-consistency metric: {rankby}")

        ranked_samples = {}
        for sample in sample_arr:
            num_res = sample['n_res']
            if num_res not in ranked_samples:
                ranked_samples[num_res] = [sample]
            else:
                ranked_samples[num_res].append(sample)

        for n_res, seqlen_sample_arr in ranked_samples.items():
            if rankby in {"max_scTM", "max_scGDT"}:
                ranked_samples[n_res] = sorted(
                    seqlen_sample_arr,
                    key=lambda rec: rec[rankby],
                    reverse=True,
                )
            elif rankby == "min_scRMSD":
                ranked_samples[n_res] = sorted(
                    seqlen_sample_arr,
                    key=lambda rec: rec[rankby],
                    reverse=False,
                )

        return ranked_samples

    def _compute_gdt(self, gen_pos, pred_pos):
        return float(metrics.gdt_score(
                                x=torch.from_numpy(gen_pos).unsqueeze(0),
                                y=torch.from_numpy(pred_pos).unsqueeze(0)
                            ).item())

    def _compute_tm_score(self, gen_path, pred_path, gen_pdb_name, pred_pdb_name):
        with TemporaryDirectory(prefix="tmscore_", dir=self.save_dir) as tmp_dir:
            gen_tmp_dir = os.path.join(tmp_dir, "gen")
            pred_tmp_dir = os.path.join(tmp_dir, "pred")
            os.makedirs(gen_tmp_dir)
            os.makedirs(pred_tmp_dir)
            shutil.copy2(gen_path, gen_tmp_dir)
            shutil.copy2(pred_path, pred_tmp_dir)

            gen_list_path = os.path.join(tmp_dir, "gen_tmscore.list")
            pred_list_path = os.path.join(tmp_dir, "pred_tmscore.list")
            Path(gen_list_path).write_text(gen_pdb_name, encoding="utf-8")
            Path(pred_list_path).write_text(pred_pdb_name, encoding="utf-8")

            ret_path = os.path.join(self.save_dir, "TMSCORE_TMP_RESULTS.txt")
            with open(ret_path, "w", encoding="utf-8") as output_handle:
                subprocess.run(
                    [
                        self.tmscore_path,
                        "-mol", "RNA",
                        "-dir1", os.path.join(gen_tmp_dir, ""), gen_list_path,
                        "-dir2", os.path.join(pred_tmp_dir, ""), pred_list_path,
                        "-outfmt", "2",
                    ],
                    check=True,
                    stdout=output_handle,
                )

            return parse_tm2_output(Path(ret_path).read_text(encoding="utf-8"))


    @staticmethod
    def _validate_usalign_coverage(frame, generated_names, reference_names):
        generated = {canonical_sample_id(name) for name in generated_names}
        references = {canonical_sample_id(name) for name in reference_names}
        pairs = frame[["#PDBchain1", "PDBchain2"]].copy()
        pairs["#PDBchain1"] = pairs["#PDBchain1"].map(canonical_sample_id)
        pairs["PDBchain2"] = pairs["PDBchain2"].map(canonical_sample_id)
        if (set(pairs["#PDBchain1"]) != generated
                or set(pairs["PDBchain2"]) != references
                or len(pairs) != len(generated) * len(references)
                or pairs.duplicated().any()):
            raise ValueError("USalign must compare every valid sample with every reference exactly once")
        if not np.isfinite(frame["TM2"]).all() or not frame["TM2"].between(0, 1).all():
            raise ValueError("USalign returned a non-finite or out-of-range TM2 score")

    def _compute_usalign_metrics(self, gen_dir):
        """
        gen_dir : path of the generated samples (inference or validation)
        """

        ret_path = os.path.join(self.save_dir, "MASTER_USALIGN_RESULTS.txt")
        gt_path = self.gt_dir
        gen_list_path = os.path.join(self.save_dir, "gen_list.list")
        gt_list_path = os.path.join(self.save_dir, "gt_list.list")

        with open(gen_list_path, "r") as f:
            d = f.readlines()
        if len(d) < 1:
            return []

        if self._training_reference_paths is not None:
            from evaluation_analysis.diversity import run_usalign_all_train

            nearest = run_usalign_all_train(
                [Path(gen_dir) / name.strip() for name in d if name.strip()],
                self._training_reference_paths,
                executable=self.usalign_path,
                output_path=Path(ret_path),
            )
            return [float(np.mean(list(nearest.values())))]

        with open(ret_path, "w", encoding="utf-8") as output_handle:
            subprocess.run(
                [
                    self.usalign_path,
                    "-mol",
                    "RNA",
                    "-dir1",
                    os.path.join(str(gen_dir), ""),
                    gen_list_path,
                    "-dir2",
                    os.path.join(str(gt_path), ""),
                    gt_list_path,
                    "-outfmt",
                    "2",
                ],
                check=True,
                stdout=output_handle,
            )

        df = pd.read_csv(ret_path, delimiter="\t")
        df = df[['#PDBchain1', 'PDBchain2', 'TM2']]
        with open(gt_list_path, encoding="utf-8") as handle:
            reference_names = [line.strip() for line in handle if line.strip()]
        self._validate_usalign_coverage(df, d, reference_names)

        df_ = df.groupby("#PDBchain1")
        avg_pdbTM = df_['TM2'].max().mean()
        return [avg_pdbTM]


    def load_from_metric_dict(self, metric_dict_path):
        return torch.load(metric_dict_path, weights_only=False)

    def print_metrics(self, metric_dict):
        def _format_ratio(numerator, denominator):
            if denominator == 0:
                return "N/A"
            return f"{numerator / denominator:.5f}"

        print ("\n\nMETRICS:")
        batch_clusters = metric_dict["batch_clusters"]
        batch_clusters_valid = metric_dict.get("batch_clusters_valid")
        unique_valid_yield = metric_dict.get("unique_valid_yield")
        diversity_counts = metric_dict.get("diversity_counts")
        batch_pdbtm = metric_dict["batch_pdbTM"]
        pdbtm_scope = metric_dict.get(
            "batch_pdbTM_reference_scope",
            "reference_scope_not_recorded",
        )

        print(f"D_raw = K(G) / N: {batch_clusters}")
        if batch_clusters_valid is not None:
            print(f"D_valid = K(V) / M: {batch_clusters_valid}")
        if unique_valid_yield is not None:
            print(f"Y_UV = K(V) / N: {unique_valid_yield}")
        if diversity_counts is not None:
            print(
                "Diversity counts: "
                f"N={diversity_counts['N_generated']}, "
                f"S={diversity_counts['S_successful_self_consistency']}, "
                f"M={diversity_counts['M_valid']}, "
                f"K(G)={diversity_counts['K_generated']}, "
                f"K(V)={diversity_counts['K_valid']}"
            )
            print(
                "Overall scTM-valid yield M/N: "
                f"{diversity_counts['valid_yield']:.5f}; "
                "conditional scTM-validity M/S: "
                f"{_format_ratio(diversity_counts['M_valid'], diversity_counts['S_successful_self_consistency'])}"
            )

        if "batch_pdbTM" in metric_dict.get("excluded_metrics", []):
            print(f"Reference-set pdbTM ({pdbtm_scope}): excluded")
        elif len(batch_pdbtm) == 0:
            print(f"Reference-set pdbTM ({pdbtm_scope}): N/A | no scTM-valid samples")
        else:
            print(f"Reference-set pdbTM ({pdbtm_scope}; scTM-valid subset): {batch_pdbtm}")

        sorted_samples_path = f"{self.save_dir}/final_metrics_scrmsd_ranked_samples_dict.pt"
        sorted_scrmsd = torch.load(sorted_samples_path, weights_only=False)
        all_records = [record for records in sorted_scrmsd.values() for record in records]
        total = len(all_records)
        valid_rmsd = sum(record["min_scRMSD"] <= self.rmsd_thresh for record in all_records)
        print(
            f"Validity (% <= {self.rmsd_thresh}A): "
            f"{_format_ratio(valid_rmsd, total)} | {valid_rmsd} / {total}"
        )
        valid_tm = sum(record["max_scTM"] >= self.tm_thresh for record in all_records)
        print(
            f"Validity (% >= {self.tm_thresh}): "
            f"{_format_ratio(valid_tm, total)} | {valid_tm} / {total}"
        )


class DuetRNAEvalSuite(EvalSuite):
    """EvalSuite configured for direct generated-sequence (GS) evaluation."""

    def __init__(
        self,
        save_dir,
        paths=None,
        constants=None,
        gpu_id1=0,
        gpu_id2=1,
        use_invfold: bool = False,
        prefer_generated_fasta: bool = True,
        load_models: bool = True,
        seed: int = 123,
        use_gpu: bool = True,
    ):
        super().__init__(
            save_dir=save_dir,
            paths=paths,
            constants=constants,
            gpu_id1=gpu_id1,
            gpu_id2=gpu_id2,
            use_invfold=use_invfold,
            prefer_generated_fasta=prefer_generated_fasta,
            load_models=load_models,
            seed=seed,
            use_gpu=use_gpu,
        )
