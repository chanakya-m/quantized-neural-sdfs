# Do Quantized Neural SDFs Remain Distance Functions?

Code and results for the M.S. scholarly paper "Do Quantized Neural SDFs Remain Distance Functions?
Surface Accuracy and Field Validity under Weight Quantization" (Chanakya Maddineni, University of Maryland, 2026).

The harness trains six neural SDF methods from point clouds in one shared pipeline, quantizes their weights with
post-training quantization (PTQ) and quantization-aware fine-tuning (QAT), and evaluates every model with the same
mesh extraction, surface metrics and field metrics.

Methods: IGR without normals, StEik, Neural-Singular-Hessian, HotSpot, NeatSDF and HeatSDF.

## Layout

```
nsdfq/                 the harness (importable package)
  data.py              one loader and one normalization (bbox-centered, longest side 1.8)
  extract.py           one marching-cubes path (256^3 on [-1,1]^3)
  metrics.py           surface metrics; field metrics (Eikonal residual, distance error) by autograd
  quantize.py          weight-only PTQ on any state_dict; model size computed from bits x parameters
  qat.py               quantization-aware fine-tuning (fake-quantized weights, straight-through estimator)
  methods/             one adapter per method
  records.py           result files -> one DataFrame
scripts/               training, evaluation, sweeps, and every analysis that produces a number, table or figure
run/                   one shell script per step (see below)
configs/               experiment configurations; configs/test/ holds tiny versions
tests/                 known-answer tests, pipeline tests, parity tests against the upstream code
results/               summary outputs of the analysis scripts that the paper quotes
data/raw/stanford/     the standard test meshes
third_party_licenses/  licenses of the upstream repositories the adapters were ported from
```

## Setup

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash run/1_setup.sh          # environment check and smoke test
```

## Data

`data/raw/stanford/` holds the armadillo, bunny, cow, dragon and Utah teapot meshes. The armadillo, dragon, cow and
teapot come from https://github.com/alecjacobson/common-3d-test-models.

The five ShapeNet shapes are not included because the ShapeNet terms do not allow redistribution. They are the
watertight meshes of the Neural Splines subset distributed by the HotSpot authors. Place them in
`data/raw/shapenet/` under these names:

| name | synset | model id |
|---|---|---|
| sn_phone | 04401088 | d2f3eb92a31649647c17b7a9bb17a24 |
| sn_sofa | 04256520 | cd06c0f38b4db9b4c397356311cbeea4 |
| sn_table | 04379243 | cdc9ea006d761feb8c56c26d10173bf7 |
| sn_display | 03211117 | d8f4c5160059ef245d79a44cb814180d |
| sn_lamp | 03636649 | d190d56a1e6213e420ebca9c2a65e97d |

Then run `bash run/2_prepare_data.sh`, which normalizes the meshes and writes the ground-truth samples and the
nested point clouds.

## Running the experiments

Each step is safe to rerun. Finished work is skipped and interrupted training resumes from its last checkpoint.

| Step | Command | What it does |
|---|---|---|
| 0 | `bash run/0_test_local.sh` | Every step at tiny size. |
| 1 | `bash run/1_setup.sh [slurm]` | Environment and smoke test. |
| 2 | `bash run/2_prepare_data.sh` | Prepare the meshes in `data/raw/`. |
| 3 | `bash run/3_main.sh [slurm]` | E1, PTQ benchmark (`configs/main.yaml`). |
| 4 | `bash run/4_ablation.sh [slurm]` | E5, HotSpot Eikonal-weight ablation (`configs/ablation.yaml`). |
| 5 | `bash run/5_qat.sh [slurm]` | QAT fine-tuning of trained runs. |
| 9 | `bash run/9_shapenet.sh [slurm]` | The ShapeNet shapes. |
| 18 | `bash run/18_qat_settings.sh` | E2 to E5 fine-tuning at all six settings, the control and the seeds. |
| 6 | `bash run/6_analyze.sh` | Tables and figures. |
| – | `bash run/status.sh` | Progress of each step. |

With `slurm` a step submits its jobs as an array (fill in `run/settings.sh` first). Without it the jobs run one
after another on the local GPU.

To split a step over several machines, give each one `PART=k/N` with the same `N` and a different `k`, all writing to
the same `runs/` folder. `run/cloud_session.py` runs a step on a cloud GPU session whose `runs/`, `results/` and
`logs/` live on a mounted network drive:

```
bash run/pack.sh                                          # makes nsdfq_bundle.tgz; copy it to the drive folder
python run/cloud_session.py --step all --drive-dir /path/to/drive/nsdfq --part 1/4 --workers 2
```

## Reproducing the paper's numbers

The analysis scripts read the evaluated runs and write to `results/`, with figures and tables in `paper/figures/` and `paper/tables/`. In order:
`paper_figures`, `paper_round2`, `paper_round3`, `detection_rank`, `analyze_seeds`, `surface_figure`,
`qat_settings_numbers`, `within_cell`, `fig_within_cell_summary`, `qat_ablation_numbers`, `offset_split`,
`igr_normals_numbers`, `analyze_round3_qat`, `analyze_round3`, `outline_check_numbers`, `round3_small`,
`bias_correction --summary`, `bias_correction_trainpts --summary`, `detection_trainpts_numbers` and
`detection_fpmesh_numbers` (all in `scripts/`, run with `PYTHONPATH=.`). `surface_figure` must run after
`paper_figures`.

## Trained models

The 1,622 trained and fine-tuned models are release assets of this repository, one zip per method
(`models_<method>.zip`, each holding `<method>/<run>/ckpt.pt` and `config.json`) with `manifest.csv` listing every
model. Unzip them into `runs/` to evaluate or analyze them with the scripts.

## Upstream code

The method adapters are ports of the authors' reference implementations of IGR, StEik, Neural-Singular-Hessian,
HotSpot, NeatSDF and HeatSDF. Their licenses are in `third_party_licenses/`. `tests/test_parity.py` compares the
ports with the unmodified upstream code, which it expects in `repos/<name>/`.
