# Third-party notices

See [LICENSE](LICENSE) for DuetRNA's MIT license. Adapted files retain the
licenses documented below and in their headers.

This list records the sources of included code. Python installation
dependencies are listed in [pyproject.toml](pyproject.toml).

## MIT source

| Upstream source | Included code and source history | Copyright notice |
| --- | --- | --- |
| [RNA-FrameFlow](https://github.com/rish-16/rna-backbone-design) | [Data features](duetrna/data/features.py), [atom reconstruction](duetrna/geometry/all_atom.py), and [benchmark evaluation](benchmark/evalsuite.py). | 2024 Rishabh Anand and Chaitanya K. Joshi |
| [protein-frame-flow](https://github.com/microsoft/protein-frame-flow) | [Node/edge embeddings and time/position helpers](duetrna/models/embeddings.py) and [distributed logging helpers](duetrna/training.py), inherited through RNA-FrameFlow. | Microsoft Corporation |
| [SE(3)-diffusion](https://github.com/jasonkyuyim/se3_diffusion) | [Rigid transforms](duetrna/geometry/rigid.py), [SO(3) utilities](duetrna/geometry/so3.py), and parts of [atom reconstruction](duetrna/geometry/all_atom.py), inherited through RNA-FrameFlow. | 2022 Jason Yim, Brian L. Trippe, Valentin De Bortoli, and Emile Mathieu |
| [MMDiff](https://github.com/Profluent-Internships/MMDiff) | [Nucleotide constants](duetrna/chemistry/nucleotide_constants.py), [protein constants](duetrna/chemistry/protein_constants.py), [complex constants](duetrna/chemistry/complex_constants.py), [residue vocabulary](duetrna/chemistry/vocabulary.py), [data features](duetrna/data/features.py), and `of_na_torsion_angles_to_frames` / `na_frames_to_atom23_pos` in [all_atom.py](duetrna/geometry/all_atom.py), inherited through RNA-FrameFlow. | 2024 Profluent Bio |
| [Geomstats](https://github.com/geomstats/geomstats) | `rotmat_to_rotvec` in [so3.py](duetrna/geometry/so3.py), adapted through SE(3)-diffusion. | 2018 Nina Miolane |
| [Graphein](https://github.com/a-r-j/graphein) | Dihedral and bond-angle helpers in [evalsuite.py](benchmark/evalsuite.py), inherited through RNA-FrameFlow; `pdb_to_tensor`, `df_to_tensor`, `remove_insertions`, `filter_dataframe`, and `get_full_atom_coords` in [gRNAde data_utils.py](external_tools/grnade_api/src/data/data_utils.py), inherited through gRNAde. | 2019–2023 Arian Jamasb; [license text](LICENSES/Graphein-MIT.txt) |
| [gRNAde](https://github.com/chaitjo/geometric-rna-design/tree/v0.3.2) | The inverse-folding adapter and inference source in [external_tools/grnade_api](external_tools/grnade_api/). | 2023 Chaitanya K. Joshi · [license text](LICENSES/gRNAde-MIT.txt) |
| [gvp-pytorch](https://github.com/drorlab/gvp-pytorch) | Geometric vector perceptrons in [layers.py](external_tools/grnade_api/src/layers.py) and [models.py](external_tools/grnade_api/src/models.py), adapted through gRNAde. | 2020 Bowen Jing, Stephan Eismann, Pratham Soni, Patricia Suriana, Raphael Townshend, Ron Dror · [license text](LICENSES/gvp-pytorch-MIT.txt) |
| [RNA-FM](https://github.com/ml4bio/RNA-FM) / [ESM](https://github.com/facebookresearch/esm) | Language-model source bundled by RhoFold in [rna_fm](external_tools/rhofold_api/rhofold/model/rna_fm/). | Meta Platforms, Inc. and affiliates; [license text](LICENSES/ESM-MIT.txt) |

## Apache-2.0 source

| Upstream source | Included code |
| --- | --- |
| [RhoFold](https://github.com/ml4bio/RhoFold) | Folding-model source in [external_tools/rhofold_api](external_tools/rhofold_api/); its RNA-FM/ESM-derived files retain the MIT notices listed above. |
| [OpenFold](https://github.com/aqlaboratory/openfold) | Invariant point attention in [ipa_pytorch.py](duetrna/models/ipa_pytorch.py), torsion-network layers in [torsion_net.py](duetrna/models/torsion_net.py), and torsion angle calculations in [torsions.py](duetrna/chemistry/torsions.py). |
| [AlphaFold](https://github.com/google-deepmind/alphafold) | Constants, geometry, and attention code identified by retained DeepMind copyright headers. |

These files retain their upstream headers. The Apache License 2.0 text is
included in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt).
