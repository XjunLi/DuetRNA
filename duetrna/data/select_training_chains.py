"""Select canonical single-chain RNA targets and report whole-chain exclusions."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from omegaconf import OmegaConf
import pandas as pd
import torch

from duetrna.chemistry.residues import O3_P_BOND_MAX_ANGSTROM, O3_P_BOND_MIN_ANGSTROM
from duetrna.data.dataset import UnresolvedCovalentGeometry, load_chain_features
from duetrna.data.io import resolve_processed_paths


def select_training_chains(metadata: Path, output: Path, config: Path) -> dict:
    """Filter single-chain RNA rows by length, composition, frame coverage, and O3'-P geometry."""
    report_path = output.with_suffix('.selection.json')
    if output.exists() or report_path.exists():
        raise FileExistsError(f'Choose a new output path: {output}')
    cfg = OmegaConf.load(config)
    cfg.data_cfg.require_clean_covalent_targets = True
    rows = resolve_processed_paths(pd.read_csv(metadata), metadata)
    accepted, exclusions, inspected = [], [], {}
    min_len, max_len = cfg.data_cfg.filtering.min_len, cfg.data_cfg.filtering.max_len
    for index, row in rows.iterrows():
        reason = None
        if not min_len <= int(row.modeled_na_seq_len) <= max_len:
            reason = 'length_outside_training_range'
        elif (row.quaternary_category != 'homomer' or int(row.num_protein_chains) != 0
              or int(row.get('num_chains', 1)) != 1 or int(row.get('num_na_chains', 1)) != 1):
            reason = 'outside_single_rna_training_scope'
        else:
            path = str(row.processed_path)
            if path not in inspected:
                try:
                    features = load_chain_features(path, cfg.data_cfg)
                except UnresolvedCovalentGeometry:
                    inspected[path] = 'unresolved_observed_covalent_geometry'
                else:
                    if any(not torch.isfinite(value).all() for value in features.values()):
                        raise ValueError(f'Non-finite training features: {path}')
                    inspected[path] = None if bool(features['res_mask'].any()) else 'no_valid_dual_frame'
            reason = inspected[path]
        if reason is None:
            accepted.append(index)
        else:
            exclusions.append(dict(row=int(index), sample=str(row.get('pdb_name', index)),
                                   processed_path=str(row.processed_path), reason=reason))
    if not accepted:
        raise ValueError('No RNA chains satisfy the training criteria')
    report = dict(input_rows=len(rows), accepted_rows=len(accepted),
                  excluded_rows=len(exclusions),
                  exclusions_by_reason=dict(Counter(row['reason'] for row in exclusions)),
                  length_range=[int(min_len), int(max_len)],
                  observed_o3_p_range_angstrom=[O3_P_BOND_MIN_ANGSTROM, O3_P_BOND_MAX_ANGSTROM], exclusions=exclusions)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows.loc[accepted].to_csv(output, index=False)
    report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--config', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'configs/config.yaml')
    args = parser.parse_args()
    report = select_training_chains(args.metadata, args.output, args.config)
    print(json.dumps({key: value for key, value in report.items() if key != 'exclusions'}))


if __name__ == '__main__':
    main()
