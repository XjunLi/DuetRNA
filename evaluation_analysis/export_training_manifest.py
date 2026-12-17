"""Export post-filter training coordinates and their novelty-reference manifest."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from evaluation_analysis.common import file_fingerprint, training_reference_id, write_csv, write_json


def export_training_manifest(
    model_config: Path,
    data_root: Path,
    output: Path,
    structures_dir: Path | None = None,
) -> dict:
    """Write one masked PDB per post-filter training row using the model's feature loader.

    Missing polymer positions retain their residue numbering.
    """
    from omegaconf import OmegaConf
    import pandas as pd

    from duetrna.data.dataset import PDBNABaseDataset, load_chain_features
    from duetrna.data.io import write_atom23_to_pdb

    config_path = Path(model_config).expanduser().resolve()
    data_root = Path(data_root).expanduser().resolve()
    output_path = Path(output).expanduser().resolve()
    reference_dir = (
        Path(structures_dir).expanduser().resolve()
        if structures_dir is not None
        else output_path.parent / f"{output_path.stem}_structures"
    )
    config = OmegaConf.load(config_path)
    data_config = config.data_cfg
    csv_path = Path(str(data_config.csv_path)).expanduser()
    if not csv_path.is_absolute():
        csv_path = data_root / csv_path
    csv_path = csv_path.resolve()
    data_config.csv_path = str(csv_path)
    metadata = pd.read_csv(csv_path)
    filtering = data_config.filtering
    length_filtered = metadata[
        (metadata["modeled_na_seq_len"] >= int(filtering.min_len))
        & (metadata["modeled_na_seq_len"] <= int(filtering.max_len))
    ]
    homomer_filtered = length_filtered[length_filtered["quaternary_category"] == "homomer"]
    protein_free_filtered = homomer_filtered[homomer_filtered["num_protein_chains"] == 0]

    rows = []
    dataset = PDBNABaseDataset(data_config, is_training=True, base_dir=data_root)
    if len(dataset.csv) == 0:
        raise ValueError("No training structures remain after the configured filters")
    reference_dir.mkdir(parents=True, exist_ok=True)
    records = sorted(
        dataset.csv.to_dict(orient="records"),
        key=lambda row: (str(row["pdb_name"]), str(row["processed_path"])),
    )
    for row_index, record in enumerate(records):
        processed_path = Path(str(record["processed_path"])).expanduser().resolve()
        features = load_chain_features(processed_path, data_config)
        coordinates = features["atom23_gt_positions"].detach().cpu().numpy()
        atom_mask = features["atom23_gt_mask"].detach().cpu().numpy()
        aatype4 = features["aatype4"].detach().cpu().numpy()
        reference_id = training_reference_id(row_index)
        reference_path = reference_dir / f"{reference_id}.pdb"
        write_atom23_to_pdb(
            coordinates, aatype4, str(reference_path), atom_mask=atom_mask,
        )
        rows.append({
            "reference_id": reference_id,
            "sample_id": str(record["pdb_name"]),
            "path": Path(os.path.relpath(reference_path, output_path.parent)).as_posix(),
            "processed_path": str(processed_path),
            "polymer_positions": len(aatype4),
        })

    final_ids = {row["sample_id"] for row in rows}
    metadata_filtered_ids = set(protein_free_filtered["pdb_name"].astype(str))
    write_csv(output_path, rows)
    report = {
        "model_config": file_fingerprint(config_path, include_sha256=True),
        "metadata_csv": file_fingerprint(csv_path, include_sha256=True),
        "data_root": str(data_root),
        "training_structure_count": len(rows),
        "cohort_counts": {
            "metadata_total": int(len(metadata)),
            "length_filtered": int(len(length_filtered)),
            "homomer_filtered": int(len(homomer_filtered)),
            "protein_free_filtered": int(len(protein_free_filtered)),
            "configured_dataset_final": len(rows),
        },
        "removed_by_configured_dataset_after_metadata_filters": sorted(metadata_filtered_ids - final_ids),
        "definition": "exact PDBNABaseDataset training rows after configured filters",
        "coordinate_source": "load_chain_features atom23_gt_positions and atom23_gt_mask",
        "residue_numbering": "one-based full selected polymer positions; missing positions are not compacted",
        "sample_multiplicity": "one reference per training row, including repeated training entries",
        "structures_directory": str(reference_dir),
    }
    write_json(output_path.with_suffix(".manifest.json"), report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export post-filter RNA training coordinates for novelty evaluation")
    parser.add_argument("--model-config", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--structures-dir", default=None, type=Path,
                        help="Output PDB directory; defaults to <output-stem>_structures beside the manifest")
    arguments = parser.parse_args()
    report = export_training_manifest(
        arguments.model_config, arguments.data_root, arguments.output, arguments.structures_dir,
    )
    print(f"Wrote {report['training_structure_count']} training structures to {arguments.output}")


if __name__ == "__main__":
    main()
