# DuetRNA

**Base-and-Sugar Dual-Frame Flow Matching for RNA Co-Design**

[Paper](https://www.biorxiv.org/content/10.64898/2026.08.18.745543v1) ·
[Code](https://github.com/XjunLi/DuetRNA) ·
[Project Page](https://xjunli.github.io/DuetRNA/) ·
[Blog (中文)](https://xjunli.github.io/DuetRNA/blog/zh/) ·
[Blog (English)](https://xjunli.github.io/DuetRNA/blog/en/)

DuetRNA jointly generates RNA sequences and three-dimensional structures from
a target length. It uses coupled base and sugar frames with flow matching to
model RNA interactions and backbone geometry.

## Installation

Install on Linux with Python 3.11 and PyTorch 2.4.1 (CUDA 12.1):

```bash
git clone https://github.com/XjunLi/DuetRNA.git
cd DuetRNA
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -e .
```

For CPU-only generation, use `--index-url https://download.pytorch.org/whl/cpu`.
Run commands below from the repository root and replace `/path/to/...` with local paths.

## Data preparation

Training uses canonical single-chain RNA features built from RNAsolo structures
and their corresponding mmCIF entries. Install the preprocessing extra on Linux
(or a case-sensitive filesystem, since PDB chain IDs such as `A` and `a` are distinct):

```bash
python -m pip install -e '.[canonical-preprocessing]'
```

Download the [RNA-FrameFlow metadata](https://github.com/rish-16/rna-backbone-design/blob/a0d7dd31943177e62dc8e935d16e8fa050aa6824/metadata/rna_metadata.csv)
and the October 31, 2023 RNAsolo archive from
[gRNAde's data instructions](https://github.com/chaitjo/geometric-rna-design/tree/v0.3.2#downloading-and-preparing-data):

```bash
mkdir -p data/rnasolo/raw
curl -L https://raw.githubusercontent.com/rish-16/rna-backbone-design/a0d7dd31943177e62dc8e935d16e8fa050aa6824/metadata/rna_metadata.csv \
  -o data/rna_metadata.csv
python -m pip install gdown
gdown https://drive.google.com/uc?id=10NidhkkJ-rkbqDwBGA_GaXs9enEBJ7iQ \
  -O data/RNAsolo_31102023.tar.gz
tar -xzf data/RNAsolo_31102023.tar.gz -C data/rnasolo/raw
```

Fetch matching mmCIF entries from RCSB/wwPDB, build canonical features, and
select the 40–150 nt single-chain training set:

```bash
python -m duetrna.data.prepare_rnasolo_sources \
  --metadata data/rna_metadata.csv \
  --raw-dir data/rnasolo/raw \
  --output data/rnasolo_sources \
  --workers 4

python -m duetrna.data.process_rnasolo_canonical \
  --metadata data/rna_metadata.csv \
  --raw-dir data/rnasolo/raw \
  --originals data/rnasolo_sources \
  --ccd data/rnasolo_sources/ccd \
  --reference-catalog data/rnasolo_sources/reference_sequences.json \
  --output data/rnasolo_processed \
  --workers 8

python -m duetrna.data.select_training_chains \
  --metadata data/rnasolo_processed/metadata.csv \
  --output data/rnasolo_processed/training.csv
```

Modified bases are mapped to their canonical A/C/G/U parents while retaining
observed backbone coordinates and masking missing atoms. The final training
manifest is written to `data/rnasolo_processed/training.csv`.

## Training

Training settings are in [config.yaml](duetrna/configs/config.yaml)
(default budget: 180,000 optimizer steps). For two GPUs with two gradient
accumulation steps:

```bash
python -m duetrna.train \
  data_cfg.csv_path=/path/to/rnasolo_processed/training.csv \
  experiment.num_devices=2 \
  experiment.trainer.accumulate_grad_batches=2 \
  experiment.wandb.name=rnasolo_run1 \
  experiment.wandb.mode=offline
```

Checkpoints and `config.yaml` are saved under `checkpoints/duetrna/rnasolo_run1/`,
with the final checkpoint in `final_snapshot/final-step-*.ckpt`. To resume a run,
pass `experiment.warm_start=/path/to/model.ckpt`. To monitor on a held-out split
instead of training samples, set `data_cfg.validation_csv_path=/path/to/validation.csv`.

## Generation

Provide a trained checkpoint and its saved `config.yaml`. Generate four 80-nt designs:

```bash
python -m duetrna.inference \
  inference.ckpt_path=/path/to/model.ckpt \
  inference.training_config_path=/path/to/config.yaml \
  inference.output_dir=generated \
  inference.name=length80 \
  inference.seed=123 \
  inference.samples.length_subset='[80]' \
  inference.samples.samples_per_length=4 \
  inference.evalsuite.run_eval=false
```

Each sample writes a PDB structure, FASTA sequence, and trajectory PDB under
`generated/length80/length_80/`, with the run `config.yaml` and `samples.json`
in `generated/length80/`. Add `inference.use_gpu=false` for CPU generation, or
`inference.use_ema_weights=true` when sampling a checkpoint trained with EMA.
See [inference.yaml](duetrna/configs/inference.yaml) for sampling options.

## Evaluation

- **IF (inverse folding)** designs sequences for generated backbones with gRNAde and folds them with RhoFold.
- **GS (generated sequence)** folds DuetRNA's generated sequences directly with RhoFold.

Install the PyG extension wheels (the `torch-2.4.0` wheels are compatible with
PyTorch 2.4.1; use `+cpu.html` for CPU) and the evaluation extra:

```bash
python -m pip install --only-binary=:all: torch-scatter torch-cluster \
  -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
python -m pip install -e '.[evaluation]'
```

Place the RhoFold and gRNAde checkpoints at the fixed paths below, and put the
alignment binaries in `external_tools/cpp/` (or override the binary paths in
`inference.evalsuite.paths`):

| Resource | Location |
| --- | --- |
| [RhoFold](https://proj.cse.cuhk.edu.hk/aihlab/RhoFold/api/download?filename=RhoFold_pretrained.pt) | `benchmark/checkpoints/RhoFold_pretrained.pt` |
| [gRNAde](https://github.com/chaitjo/geometric-rna-design/tree/v0.3.2/checkpoints) | `external_tools/grnade_api/checkpoints/gRNAde_ARv1_1state_all.h5` |
| [US-align, qTMclust, TMscore](https://github.com/pylelab/USalign) | `external_tools/cpp/` (build from the pinned commit below) |

To build the three C++ tools from source on Linux:

```bash
git clone https://github.com/pylelab/USalign.git /path/to/USalign
git -C /path/to/USalign checkout 23f14ffcf8647f2dc1c0e01043db3a7f3a661c28
mkdir -p external_tools/cpp
for tool in TMscore USalign qTMclust; do
  g++ -O2 -ffast-math "/path/to/USalign/${tool}.cpp" -o "external_tools/cpp/${tool}"
done
```

### Training reference for novelty

Export the training structures used for novelty (`pdbTM`) evaluation
(`--data-root` is the base directory for relative data paths in `config.yaml`,
such as `.` when following the Data preparation steps above):

```bash
python -m evaluation_analysis.export_training_manifest \
  --model-config /path/to/config.yaml \
  --data-root . \
  --output /path/to/training_reference.csv
```

### 600-sample benchmark (IF and GS)

By default, generation produces 50 designs per length from 40 to 150 nt in steps
of 10 (600 samples). Generate the cohort and run IF evaluation:

```bash
python -m duetrna.inference \
  inference.ckpt_path=/path/to/model.ckpt \
  inference.training_config_path=/path/to/config.yaml \
  inference.output_dir=generated \
  inference.name=benchmark600 \
  inference.seed=123 \
  inference.benchmark_preset=benchmark/protocols/duetrna_structure_first.yaml \
  inference.evalsuite.paths.training_manifest=/path/to/training_reference.csv \
  inference.evalsuite.run_eval=true
```

Run GS on the same generated cohort:

```bash
python -m duetrna.inference \
  inference.ckpt_path=/path/to/model.ckpt \
  inference.training_config_path=/path/to/config.yaml \
  inference.output_dir=generated \
  inference.name=benchmark600 \
  inference.seed=123 \
  inference.run_inference=false \
  inference.benchmark_preset=benchmark/protocols/duetrna_joint.yaml \
  inference.evalsuite.paths.training_manifest=/path/to/training_reference.csv \
  inference.evalsuite.run_eval=true
```

Outputs are saved in separate IF/GS subdirectories under `generated/benchmark600/evaluation/`,
including self-consistency (`scTM`, `scRMSD`), structural diversity (all-sample
diversity, valid-set diversity, and unique-valid yield from qTMclust clustering),
and novelty (`pdbTM` against the training reference).

### Boltz evaluation (GS@1)

To evaluate generated sequences with [Boltz](https://github.com/jwohlwend/boltz)
(one fold per sequence), install Boltz in a separate environment and run:

```bash
python3.11 -m venv .venv-boltz
source .venv-boltz/bin/activate
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install boltz==2.2.1 filelock omegaconf

python -m benchmark.boltz \
  --samples generated/benchmark600 \
  --output evaluation/boltz600 \
  --cache /path/to/boltz-cache \
  --model boltz1 --seed 123 --expected 600 \
  --tmscore external_tools/cpp/TMscore
```

Pass `--checkpoint /path/to/boltz1_conf.ckpt` to use local weights, or
`--score-only --folds /path/to/boltz/folds` to score existing predictions.

### Additional analyses

Extended structure-quality (Phenix) and multi-run/per-length diversity and
novelty aggregation (built on top of `evalsuite` outputs) are in
[evaluation_analysis/](evaluation_analysis/) (see
[config.example.toml](evaluation_analysis/config.example.toml)).
FR3D base-pair and stacking annotation and relation self-consistency
utilities are in [benchmark/base_relationship/](benchmark/base_relationship/).

## Code layout

| Directory | Contents |
| --- | --- |
| `duetrna/` | Model, training, generation, and data preprocessing |
| `duetrna/configs/` | Training and inference settings |
| `benchmark/` | IF/GS evaluation, Boltz scoring, and structural metrics |
| `evaluation_analysis/` | Structure-quality, diversity, and novelty analysis |
| `external_tools/` | gRNAde and RhoFold adapters |
| `Docs/` | Paper and method figures |

## Citation

```bibtex
@article{li2026duetrna,
  title   = {Base-and-Sugar Dual-Frame Flow Matching for RNA Co-Design},
  author  = {Li, Junzhe and Peng, Lijian and Li, Yuhao and Zhou, Yize and
             Cao, Hanqun and Tan, Cheng and Liu, Shengchao},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.08.18.745543},
  url     = {https://www.biorxiv.org/content/10.64898/2026.08.18.745543v1}
}
```

## License

[MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party notices.
