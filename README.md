# VoxelDiffusionCut

Source code for the paper:

> VoxelDiffusionCut: Non-destructive Internal-part Extraction via Iterative Cutting and Structure Estimation (Applied Intelligence)

[[arXiv]](https://arxiv.org/abs/2603.00116) [[Dataset (simple-shaped models)]](https://zenodo.org/records/24546893) [[Video]](https://www.youtube.com/watch?v=V6jGjmSNEFI)

![Framework of VoxelDiffusionCut](assets/framework.png)

The code covers internal-structure estimation with a conditional diffusion model, combined with cutting-risk-based planning of cutting actions.

This repository has the minimum code needed for two things, for the proposed method and for each baseline:

1. train the estimation model and save the checkpoints;
2. run the cutting simulation with a trained model and save the evaluation logs.

| Method in the paper | Model | `usecase=` (train / eval) | `control.mode` (eval) |
|---|---|---|---|
| **Proposed** | CFG conditional diffusion (2D U-Net) | `*/conditional_diffusion` | `epsilon_greedy_00` (default) |
| **Proposed-GT** | ground-truth internal structure | `eval/*/conditional_diffusion` | `oracle_obs` |
| **Proposed-Nocond** | diffusion model without observation conditioning | `eval/*/conditional_diffusion` | `no_cond` |
| **Random** | none (random cutting surfaces) | `eval/*/conditional_diffusion` | `random` |
| **VAEAC** | VAE with arbitrary conditioning | `*/vaeac` | `epsilon_greedy_00` |
| **PCD-DM** | point-cloud diffusion (1D diffusion + PointNet) | `*/diffusion_1d` | `epsilon_greedy_00` |

`*` is `simple` (simple-shaped models, Objects A–C, 16³ voxels) or `complex` (complex-shaped SheetSander models, Objects D–F, 49³ voxels).

Proposed-GT, Proposed-Nocond and Random reuse the evaluation pipeline of the proposed method. They still need a `train_run_dir` of a trained proposed model, because the pipeline is built the same way, but they do not use its predictions for planning.

## 1. Setup

Tested with Python 3.10, PyTorch 2.4.1 (CUDA 12.1), Ubuntu 22.04 and an RTX 4090 (24 GB).

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -e .
```

Notes:
- `pyvista==0.43.3` and `vtk==9.3.1` are pinned because `pyvista.voxelize` was removed in later versions.
- `numpy<2` is required.

## 2. Data

The dataset for the simple-shaped models is available on [Zenodo](https://zenodo.org/records/24546893).

Set `VDC_DATASET_ROOT` to the dataset root. The default is `./data/nedo_product_dataset`.

```bash
export VDC_DATASET_ROOT=/path/to/nedo_product_dataset
export VDC_LOG_ROOT=./logs        # checkpoints, evaluation logs, caches (default: ./logs)
```

Expected layout (only the folders used by this code):

```
nedo_product_dataset/
├── dataset_4142435161_13901k/voxel_images_w_multi_color_v1/   # simple: training images (2D / 1D)
├── dataset_5_12900k/geom_test_1/Boxy_0/                        # simple: Object A (representative)
├── dataset_6_13900k/geom_test_1/Boxy_0/                        # simple: Object B (representative)
├── dataset_4_12900k/geom_test_3/Boxy_0/                        # simple: Object C (representative)
├── simple_eval_v1/{distA_dataset5,distB_dataset6,distC_dataset4}/Boxy_{0..9}/   # simple: 10 extra configurations per distribution
└── real_models/
    ├── dataset_v2/sheetsander_cast_images_z_49/                # complex: training images (2D / 1D)
    └── SheetSander_kwon/
        ├── random_generation_for_test/samples/samples_{1,2,5}/ # complex: Objects D, F, E (representative)
        └── random_generation_for_eval_v1/samples/{objD_type1,objE_type5,objF_type2}/sample_{000..009}/  # complex: 10 extra configurations
```

## 3. Training

Each command trains one model from scratch with the paper's settings: 100k steps. The effective batch size is 192 (96×2) for the simple setting and 90 for the complex setting (18×5; 3×30 for PCD-DM).

```bash
# Proposed (CFG conditional diffusion)
python scripts/run_train.py usecase=train/simple/conditional_diffusion
python scripts/run_train.py usecase=train/complex/conditional_diffusion

# VAEAC
python scripts/run_train.py usecase=train/simple/vaeac
python scripts/run_train.py usecase=train/complex/vaeac

# PCD-DM
python scripts/run_train.py usecase=train/simple/diffusion_1d
python scripts/run_train.py usecase=train/complex/diffusion_1d
```

Outputs go to `$VDC_LOG_ROOT/train/<method>/<run_name>/`, for example `logs/train/conditional_diffusion/unet_D64_T1000_S20_simple_2d_<date>_<time>/`. Each run directory contains:
- the config (`config.yaml`, `config_resolved.yaml`, `args.json`);
- checkpoints: `model-<step>.pt` for the diffusion models, `model_checkpoint_<step>.pt` for VAEAC;
- sample images and TensorBoard logs.

The run directory is the `train_run_dir` you pass at evaluation time.

## 4. Evaluation

```bash
RUN=logs/train/conditional_diffusion/<run_name>    # trained proposed model

# Proposed (representative configurations: Objects A, B, C)
python scripts/run_eval.py usecase=eval/simple/conditional_diffusion usecase.eval.train_run_dir=$RUN

# Proposed-GT / Proposed-Nocond / Random: same command with a different control mode
python scripts/run_eval.py usecase=eval/simple/conditional_diffusion usecase.eval.train_run_dir=$RUN usecase.eval.policy.control.mode=oracle_obs
python scripts/run_eval.py usecase=eval/simple/conditional_diffusion usecase.eval.train_run_dir=$RUN usecase.eval.policy.control.mode=no_cond
python scripts/run_eval.py usecase=eval/simple/conditional_diffusion usecase.eval.train_run_dir=$RUN usecase.eval.policy.control.mode=random

# VAEAC / PCD-DM
python scripts/run_eval.py usecase=eval/simple/vaeac        usecase.eval.train_run_dir=logs/train/vaeac/<run_name>
python scripts/run_eval.py usecase=eval/simple/diffusion_1d usecase.eval.train_run_dir=logs/train/diffusion_1d/<run_name>
```

For the complex-shaped models, replace `simple` with `complex` in `usecase=`.

### Evaluation cases

The paper evaluates 11 configurations per arrangement distribution: one representative configuration plus 10 additional ones, with 6 episodes each. Select the cases with `eval/common/cases@usecase.eval.cases=<name>`:

| Setting | Representative (default) | 10 additional configurations | Quick check |
|---|---|---|---|
| simple | `simple_paper` (A, B, C) | `simple_eval_v1_A`, `simple_eval_v1_B`, `simple_eval_v1_C` | `simple_eval_v1_smoke` |
| complex | `complex_paper` (D, E, F) | `complex_eval_v1_D`, `complex_eval_v1_E`, `complex_eval_v1_F` | `complex_eval_v1_smoke` |

```bash
python scripts/run_eval.py usecase=eval/simple/conditional_diffusion usecase.eval.train_run_dir=$RUN \
    eval/common/cases@usecase.eval.cases=simple_eval_v1_A
```

### Default parameters

These defaults are used in the main experiments of the paper:

| Parameter | Value | Config key (`usecase.eval.`…) |
|---|---|---|
| cutting-risk threshold η | 0.5 | `policy.decision.param.ucb_lb` |
| safety margin r | 0 | `policy.decision.param.safety_margin_voxels` |
| samples M | 32 | `policy.inference.sample_image_num` |
| guidance scale w (Proposed) | 1.2 | `policy.inference.guidance_scale` |
| DDIM steps S | 20 | `policy.inference.sampling_timesteps` |
| cutting steps / episodes | 8 / 6 | `task.task_step` / `task.num_episodes` |
| checkpoint step | 100000 | `epoch` |

### Outputs

```
$VDC_LOG_ROOT/eval/<train_run_name>/<cases>_T8_N6_eta0p5_..._E100000/<control.mode>/
├── config.yaml, config_resolved.yaml, args.json, condition_metadata.yaml
└── <case_name>/episode_<k>/
    ├── rollout_data.pickle         # metrics per step: cutting_error_volumes, part_occupancy_rates, part_remaining_rates, ...
    ├── visualization_data.pickle   # observations and planned/executed actions
    ├── <t>_cost_map_logs.pickle    # cutting-risk scores of the candidate surfaces at step t
    └── *.png                       # observed cross-sections and generated samples
```

`rollout_data.pickle` is a pickled `dict`. Load it with `pickle.load`.

An existing evaluation directory is never overwritten. To repeat an evaluation, delete the old directory or add a suffix with `usecase.log.tag=<name>`.

## 5. Quick test

These commands check the whole pipeline with tiny trainings of 20 steps for the simple setting and 4 steps for the complex one. Use them after setup, or after changing the code. The models will not be accurate.

```bash
export VDC_DATASET_ROOT=/path/to/nedo_product_dataset
export VDC_LOG_ROOT=./logs_test
SMALL="usecase.inferencer.trainer.train_batch_size=4 usecase.inferencer.trainer.gradient_accumulate_every=4"

# --- simple setting ---
python scripts/run_train.py usecase=train/simple/conditional_diffusion $SMALL \
    usecase.inferencer.trainer.train_num_steps=20 usecase.inferencer.trainer.save_and_sample_every=10
python scripts/run_train.py usecase=train/simple/vaeac \
    usecase.inferencer.trainer.train.train_step=20 usecase.inferencer.trainer.train.peek-validation=10 \
    usecase.inferencer.trainer.train.batch_size=4 usecase.inferencer.trainer.train.gradient_accumulate_every=4
python scripts/run_train.py usecase=train/simple/diffusion_1d $SMALL \
    usecase.inferencer.trainer.train_num_steps=20 usecase.inferencer.trainer.save_and_sample_every=10

QUICK="eval/common/cases@usecase.eval.cases=simple_eval_v1_smoke usecase.eval.epoch=20 usecase.eval.task.num_episodes=1"
CD=$(ls -d $VDC_LOG_ROOT/train/conditional_diffusion/*simple* | tail -1)
python scripts/run_eval.py usecase=eval/simple/conditional_diffusion usecase.eval.train_run_dir=$CD $QUICK
python scripts/run_eval.py usecase=eval/simple/conditional_diffusion usecase.eval.train_run_dir=$CD $QUICK usecase.eval.policy.control.mode=oracle_obs
python scripts/run_eval.py usecase=eval/simple/conditional_diffusion usecase.eval.train_run_dir=$CD $QUICK usecase.eval.policy.control.mode=random
python scripts/run_eval.py usecase=eval/simple/vaeac        usecase.eval.train_run_dir=$(ls -d $VDC_LOG_ROOT/train/vaeac/*simple* | tail -1) $QUICK
python scripts/run_eval.py usecase=eval/simple/diffusion_1d usecase.eval.train_run_dir=$(ls -d $VDC_LOG_ROOT/train/diffusion_1d/*simple* | tail -1) $QUICK

# --- complex setting ---
SMALL="usecase.inferencer.trainer.train_batch_size=2 usecase.inferencer.trainer.gradient_accumulate_every=8"
python scripts/run_train.py usecase=train/complex/conditional_diffusion $SMALL \
    usecase.inferencer.trainer.train_num_steps=4 usecase.inferencer.trainer.save_and_sample_every=4
python scripts/run_train.py usecase=train/complex/vaeac \
    usecase.inferencer.trainer.train.train_step=4 usecase.inferencer.trainer.train.peek-validation=4 \
    usecase.inferencer.trainer.train.batch_size=4 usecase.inferencer.trainer.train.gradient_accumulate_every=4
python scripts/run_train.py usecase=train/complex/diffusion_1d $SMALL \
    usecase.inferencer.trainer.train_num_steps=4 usecase.inferencer.trainer.save_and_sample_every=4

QUICK="eval/common/cases@usecase.eval.cases=complex_eval_v1_smoke usecase.eval.epoch=4 usecase.eval.task.num_episodes=1 usecase.eval.task.task_step=2"
CD=$(ls -d $VDC_LOG_ROOT/train/conditional_diffusion/*complex* | tail -1)
python scripts/run_eval.py usecase=eval/complex/conditional_diffusion usecase.eval.train_run_dir=$CD $QUICK usecase.eval.policy.inference.sample_image_num=8
python scripts/run_eval.py usecase=eval/complex/conditional_diffusion usecase.eval.train_run_dir=$CD $QUICK usecase.eval.policy.inference.sample_image_num=8 usecase.eval.policy.control.mode=oracle_obs
python scripts/run_eval.py usecase=eval/complex/conditional_diffusion usecase.eval.train_run_dir=$CD $QUICK usecase.eval.policy.inference.sample_image_num=8 usecase.eval.policy.control.mode=random
python scripts/run_eval.py usecase=eval/complex/vaeac        usecase.eval.train_run_dir=$(ls -d $VDC_LOG_ROOT/train/vaeac/*complex* | tail -1) $QUICK
python scripts/run_eval.py usecase=eval/complex/diffusion_1d usecase.eval.train_run_dir=$(ls -d $VDC_LOG_ROOT/train/diffusion_1d/*complex* | tail -1) $QUICK
```

All commands should finish without errors, and evaluation logs should appear under `$VDC_LOG_ROOT/eval/`.

## 6. Hardware notes

- **Complex setting, proposed method, training:** the U-Net at 344×344 px with the paper's batch size (18) needs a GPU with much more than 24 GB of memory (e.g., A100/H100 80 GB). On a 24 GB GPU, even batch size 4 runs out of memory, so the quick test uses batch size 2.
- **Complex setting, proposed method, evaluation:** generating M=32 samples at 344×344 px in one batch needs more than 24 GB of GPU memory. On a 24 GB GPU (e.g., RTX 4090) it runs out of memory, so use a larger GPU. The quick test uses M=8.
- **RAM:** complex-setting training builds a 60000×60000 random observation-mask pattern once at start-up, which needs about 16 GB of RAM.
- **First complex evaluation:** it builds a voxel-geometry cache at `$VDC_LOG_ROOT/cache/pre_near_by_cells_49.pkl`, which takes a few minutes.
- **Hydra:** working files are written to `$VDC_LOG_ROOT/hydra/`.

## Contributions

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md).

## License

MIT (see `LICENSE`). The diffusion-model components are based on [lucidrains/denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch).
