# COSY: Compositional 3DGS Synthesis for Disentangled Human Head Editing

Official implementation of **COSY** (ECCV 2026). COSY synthesizes 3D Gaussian Splatting human
heads out of independently generated parts (hair, skin, glasses, torso), each represented as its
own set of 3D Gaussians and composed through a shared, lightweight context. This allows changing
the latent vector for one region (e.g. hair color) while keeping the rest of the identity fixed,
using only sparse color conditioning instead of segmentation masks or geometric priors. Code
builds on [Alias-Free GAN](https://github.com/NVlabs/stylegan3) /
[EG3D](https://github.com/NVlabs/eg3d) and [GSGAN](https://github.com/hse1032/GSGAN).

[Project Page](https://fraunhoferhhi.github.io/cosy) |
[Paper (arXiv)](https://arxiv.org/abs/2605.24114) |
[ECCV Poster](https://eccv.ecva.net/virtual/2026/poster/3814)

## Requirements

Create the conda environment and install the Gaussian splatting rasterizer:

Change the line `pytorch-cuda=11.8` in `environment.yml` to the CUDA version installed on your
machine if it differs. Any version >= 11.8 should work.

```sh
conda env create -f environment.yml
conda activate cosy

git clone --recursive https://github.com/ashawkey/diff-gaussian-rasterization
pip install ./diff-gaussian-rasterization
```

## Pretrained Models

FFHQC
- [cosy_512.pkl](https://huggingface.co/Fubei/COSY/resolve/main/cosy_512.pkl?download=true)
- [cosy_1024.pkl](https://huggingface.co/Fubei/COSY/resolve/main/cosy_1024.pkl?download=true)

```sh
wget "https://huggingface.co/Fubei/COSY/resolve/main/cosy_512.pkl?download=true" -O cosy_512.pkl
```

## Run Inference

Render a grid of identities across several viewpoints and export each identity's Gaussians as a
`.ply` point cloud:

```sh
python generate_samples.py --pkl cosy_512.pkl
```

Optional parameters:
- `--truncation_psi = 1.0` _tradeoff between quality (< 1) and variety (1); some older checkpoints
  only support 1.0, see note in `inference_helper.py`_
- `--num_ids = 4` _number of identities to generate (columns in the grid)_
- `--radius = 2.7` _camera distance_
- `--seed = 42`
- `--save_dir = ./results`
- `--device = cuda` _or `cpu`_

This produces `results/grid_seed_<seed>.jpg` and one `results/out_seed_<seed>_index_<i>.ply` per
identity. The appearance conditioning (hair/skin/clothing color) is sampled from
`color_hist_samples_15.json` / `color_hist_samples_30.json`, a small bundle of real conditioning
vectors extracted from the FFHQC training annotations (the checkpoint's expected bin count is
detected automatically). Visualize the `.ply` files interactively with
[ganviz](https://github.com/Florian-Barthel/ganviz).

### Disentanglement

Render a grid where each row is one identity and only a single sub-generator (hair, skin or
cloth, cycling per row) is varied across columns — everything else (identity, camera, the other
two regions) stays fixed, demonstrating that each part is synthesized independently:

```sh
python generate_disentanglement.py --pkl cosy_512.pkl
```

Optional parameters mirror `generate_samples.py`, plus:
- `--num_ids = 6` _number of identities (rows); the varied region cycles through hair/skin/cloth_
- `--num_variations = 6` _number of steps per row (columns), interpolated between two real
  color-histogram samples for the varied region_

This produces `results/disentanglement_seed_<seed>.jpg`.

### Per-identity attribute grid

Render one 5-row grid per identity (same face, i.e. the same identity latent, across all five
rows): camera viewpoint, glasses, hairstyle, hair color and clothes. Each column (other than the
camera row) is an independent random draw, not an interpolation, while everything else in that
row is held fixed:

![Per-identity attribute grid example](assets/identity_grid_example.jpg)

_Rows, top to bottom: camera, glasses, hairstyle, hair color, clothes. Only the row's labeled
attribute changes across columns; everything else, including the face, stays fixed._

#### Tutorial

1. Install the environment and download a checkpoint as described above (or use your own).
2. Run the script, pointing `--pkl` at that checkpoint:
   ```sh
   python generate_identity_grid.py --pkl cosy_512.pkl
   ```
3. By default this renders `--num_latents=4` identities, 5 rows x `--num_cols=7` columns each, and
   saves one JPEG per identity to `--save_dir` (default `./results`):
   `results/identity_grid_seed_<seed>_id_<i>.jpg` for `i` in `0..num_latents-1`.
4. Open any of those files to inspect the result (e.g. `results/identity_grid_seed_0_id_0.jpg`).

Useful options:
- `--num_latents = 4` _number of identities (N); one JPEG is saved per identity_
- `--num_cols = 7` _number of columns per row_
- `--seed = 0` _base seed; change it to render different identities_
- `--truncation_psi = 0.7` _tradeoff between quality (< 1) and variety (1)_

#### How it works

The generator composes a head out of 4 independent sub-generators (face, glasses, hair, rest),
each driven by its own backbone pass (its own `ws_combined`, derived from its own `z`) but sharing
the same context/shape latents (`ws_context`, `ws_shape`) and the same color conditioning. To
change one part without entangling the others, the script shares `ws_context`/`ws_shape` and the
baseline color across the whole grid, computes one baseline backbone pass (`ws_combined`) reused
by default for all 4 parts, and per row either:
- reuses the baseline pass for every part and only changes what is passed to `G.synthesis(...)`
  for one part — the camera (camera row) or one part's color conditioning (hair color / clothes
  rows, each an independent random real color-histogram sample, not an interpolation); or
- runs a *second*, independent backbone pass (a fresh random `z` per column) for exactly one part
  (glasses or hair), extracts only that part's 3DGS points (`only_show` + `single_image=True`),
  and concatenates them with the other 3 parts' points from the baseline pass into one composite
  scene before rendering.

Because the swapped-out part's points come from an entirely separate backbone pass that never
sees the other parts' geometry, and every pass shares the same context/shape/color, this keeps
the glasses and hairstyle rows genuinely disentangled: the face, the other parts and the lighting
stay pixel-identical across the row, only the swapped part's geometry changes. This mirrors the
part-mixing technique used by the interactive viewer at
[ganviz](https://github.com/Florian-Barthel/ganviz) (see `_component_gaussian_params` /
`_seeded_head_latent` in its `renderer/gan_renderer.py`).

## Dataset Download

Download the FFHQC dataset:
```sh
wget https://huggingface.co/Fubei/FFHQC_V1/resolve/main/FFHQC_1024.tar
tar -xf FFHQC_1024.tar
```

Training (see command below) expects the following layout, with `custom_dist/` (bundled in this
repo — copy or symlink it next to the resolution folder), `annotations/` and `combine_mask_v4/`
sitting next to the resolution folder, not inside it:
```
FFHQC/
├── custom_dist/
│   └── smile_pose_rebalancing.json
├── annotations/
│   └── ...
├── combine_mask_v4/
│   └── ...
└── 512/
    └── ...
```
`annotations/` and `combine_mask_v4/` are distributed together with the dataset; `custom_dist/`
selects which images are used during training and implements the smile/pose rebalancing strategy
that reduces view-dependent artifacts at steep viewing angles.

## Launch Training

To enable logging with wandb, run `wandb login` once before the first training launch:
```sh
wandb login
```

The baseline model was trained with:
```sh
python train.py \
  --data=path/to/FFHQC/512 \
  --gpus=4 \
  --desc=baseline \
  --metrics=fid3d_50k_full \
  --only_mix_gen=False \
  --use_lpips_context_reg=False \
  --ema_reg_weight=500.0 \
  --latent_mixing_prob=0.0 \
  --mixing_prob_after_nimg=0.1 \
  --mixing_after_nimg=100_000
```

All other flags use the defaults declared in `train.py` (including `--cam_sample_mode`, which
already defaults to `smile_pose_rebalancing`); run `python train.py --help` to see the full list.

Load Checkpoint:
- `--resume = path/to/network.pkl` _resume training from a network checkpoint_
- `--resume_kimg = 5000` _continue counting from the loaded checkpoint_

## Evaluation

Evaluate a checkpoint using FID<sub>3D</sub> 50k (select the data path matching the checkpoint's
resolution):
```sh
python calc_metrics.py --network path/to/network.pkl --data path/to/FFHQC/512 --metrics fid3d_50k_full
```

## License

The original contributions in this repository are licensed under
[CC BY-NC-SA 4.0](LICENSE) (non-commercial use only).

Code under `training/`, `torch_utils/`, `dnnlib/` and `metrics/`, as well as `camera_utils.py`,
`load_network.py`, `calc_metrics.py` and `train.py`, is adapted from NVIDIA's
[StyleGAN3](https://github.com/NVlabs/stylegan3) and
[EG3D](https://github.com/NVlabs/eg3d) and remains subject to the
[NVIDIA Source Code License for EG3D](training/LICENSE) (research/non-commercial use only).

Gaussian splatting rendering uses
[ashawkey/diff-gaussian-rasterization](https://github.com/ashawkey/diff-gaussian-rasterization),
itself derived from [graphdeco-inria/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting)
(non-commercial research license, see that repository for details).

## Citation

Please cite our paper when using COSY in your work.
```
@inproceedings{barthel2026cosy,
  title={COSY: Compositional 3DGS Synthesis for Disentangled Human Head Editing},
  author={Barthel, Florian and De Mello, Shalini and Nagano, Koki and Morgenstern, Wieland and Hilsmann, Anna and Eisert, Peter},
  booktitle={European Conference on Computer Vision},
  pages={397--414},
  year={2026},
  organization={Springer}
}
```
