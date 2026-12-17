# SPDX-FileCopyrightText: Copyright (c) 2021-2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Train a GAN using the techniques described in the paper
"Adversarial Generation of Hierarchical Gaussians for 3D Generative Model"

Code adapted from
"Alias-Free Generative Adversarial Networks".
and
"Efficient Geometry-aware 3D Generative Adversarial Networks."
and
"GSGAN"
"""
import numpy as np
import click
import wandb

import dnnlib
from metrics import metric_main
from train_helper import init_dataset_kwargs, launch_training, parse_comma_separated_list
import torch
print("torch:", torch.__version__)

AutoResume = None


@click.command()
# Required.
@click.option("--data",             help="Training data",                           type=str,   required=True)
# Optional features.
@click.option("--cam_sample_mode",  help="found in custom dist",                    type=str,   default="smile_pose_rebalancing")
@click.option("--outdir",           help="Where to save the results",               type=str,   default="./training-results")
@click.option("--cond",             help="Train conditional model",                 type=bool,  default=True)
@click.option("--mirror",           help="Enable dataset x-flips",                  type=bool,  default=True)
@click.option("--freezed",          help="Freeze first layers of D",                type=int,   default=0)
# Misc hyperparameters.
@click.option("--gpus",             help="Number of GPUs to use",                   type=int,   default=1)
@click.option("--gamma",            help="R1 regularization weight",                type=float, default=1.0)
@click.option("--batch",            help="Total batch size",                        type=int,   default=32)
@click.option("--batch-gpu",        help="Limit batch size per GPU",                type=int,   default=8)
@click.option("--cbase",            help="Capacity multiplier",                     type=int,   default=32768)
@click.option("--cmax",             help="Max. feature maps",                       type=int,   default=512)
@click.option("--glr",              help="G learning rate",                         type=float, default=0.001)
@click.option("--dlr",              help="D learning rate",                         type=float, default=0.002)
@click.option("--map-depth",        help="Mapping network depth ",                  type=int,   default=2)
@click.option("--mbstd-group",      help="Minibatch std group size",                type=int,   default=4)
# Misc settings.
@click.option("--metrics",          help="Quality metrics",                         type=parse_comma_separated_list, default="fid50k_full,fid50k_full_mix")
@click.option("--kimg",             help="Total training duration",                 type=int,   default=10000)
@click.option("--tick",             help="How often to print progress",             type=int,   default=1)
@click.option("--img_snap",         help="How often to save snapshots",             type=int,   default=20)
@click.option("--network_snap",     help="How often to save network pkl",           type=int,   default=250)
@click.option("--seed",             help="Random seed",                             type=int,   default=0)
@click.option("--nobench",          help="Disable cuDNN benchmarking",              type=bool,  default=False)
@click.option("--workers",          help="DataLoader worker processes",             type=int,   default=3)
@click.option("--blur_fade_kimg",   help="Blur over how many",                      type=int,   default=200)
@click.option("--disc_c_noise",     help="Strength of disc pose cond reg, in std.", type=float, default=0)
@click.option("--g_num_fp16_res",   help="Number of fp16 layers in generator",      type=int,   default=0)
@click.option("--d_num_fp16_res",   help="Number of fp16 layers in discriminator",  type=int,   default=4)
# Gaussian Splatting Config
@click.option("--gaussian_num_pts", help="the number of init gaussian.",            type=int,   default=512)
@click.option("--start_pe",         help="Positional encoding",                     type=bool,  default=True)
@click.option("--center_dists",     help="coeff of center dist.",                   type=float, default=1.0)
@click.option("--knn_dists",        help="loss scale for knn dists.",               type=float, default=20.0)
@click.option("--knn_num_ks",       help="number of cluster center.",               type=int,   default=64)
@click.option("--use_multiview_reg", help="compute grad for multiple views",        type=bool,  default=True)
@click.option("--num_multiview",    help="number of renderings per training step",  type=int,   default=4)
# Optional job description
@click.option("--desc",             help="String to include in result dir name",    type=str,   default="cgs_gan")
@click.option("--job_id",           help="slurm job id",                            type=str,   default="")
# Resume Training
@click.option("--resume",           help="Resume from given network pickle",        type=str)
@click.option("--resume_kimg",      help="Resume k images",                         type=int)
@click.option("--resume_tick",      help="Resume tick",                             type=int)
@click.option("--resume_blur",      help="Enable to blur even on resume",           type=bool,  default=False)
# Composition GAN Config
@click.option("--cam_loss_weight",      type=float,     default=1.0)
@click.option("--config_name",          type=str,       default="training.gen_configs.config_6.Config")
@click.option("--use_shape_context",    type=bool,      default=True)
@click.option("--latent_mixing_prob",   type=float,     default=0.2)
@click.option("--label_mixing_prob",    type=float,     default=0.0)
@click.option("--context_dim",          type=int,       default=8)
@click.option("--context_shape_dim",    type=int,       default=4)
@click.option("--only_mix_gen",         type=bool,      default=True)
@click.option("--template_dim",         type=int,       default=0)
@click.option("--use_context_reg",      type=bool,      default=True)
@click.option("--context_reg_mul",      type=float,     default=0.5)
@click.option("--use_lpips_context_reg",type=bool,      default=True)
@click.option("--mixing_prob_after_nimg",type=float,    default=0.2)
@click.option("--mixing_after_nimg",    type=int,       default=-1)
@click.option("--use_normal_disc",      type=bool,      default=False)
@click.option("--geometry_ema_decay",   type=float,     default=0.995)
@click.option("--ema_reg_weight",       type=float,     default=1.0)
@click.option("--ema_reg_weight_opa",   type=float,     default=1.0)
@click.option("--use_geometry_ema",     type=bool,      default=True)
# gen point dist
@click.option("--num_pts_face",         type=int,       default=400)
@click.option("--num_pts_glasses",      type=int,       default=100)
@click.option("--num_pts_hair",         type=int,       default=250)
@click.option("--num_pts_rest",         type=int,       default=250)
@click.option("--color_hist_bins",      type=int,       default=15)
def main(**kwargs):
    opts = dnnlib.EasyDict(kwargs)
    c = dnnlib.EasyDict()

    # Files
    generator_file =        "training.disco_generator.CGSGenerator"
    dataset_file =          "training.dataset.ImageFolderDataset"
    loss_file =             "training.loss.StyleGAN2Loss"
    if opts.use_normal_disc:
        discriminator_file =    "training.discriminator.Discriminator"
    else:
        discriminator_file =    "training.discriminator.DiscriminatorCondBranch"

    # Generator
    c.G_kwargs = dnnlib.EasyDict(w_dim=512, mapping_kwargs=dnnlib.EasyDict())
    c.G_kwargs.class_name = generator_file
    c.G_kwargs.mapping_kwargs.num_layers = opts.map_depth
    c.G_kwargs.channel_base = opts.cbase
    c.G_kwargs.channel_max = opts.cmax
    c.G_kwargs.fused_modconv_default = "inference_only"
    c.G_kwargs.config_name = opts.config_name
    c.G_kwargs.use_shape_context = opts.use_shape_context
    c.G_kwargs.context_dim = opts.context_dim
    c.G_kwargs.context_shape_dim = opts.context_shape_dim
    c.G_kwargs.template_dim = opts.template_dim
    c.G_kwargs.num_pts_face = opts.num_pts_face
    c.G_kwargs.num_pts_glasses = opts.num_pts_glasses
    c.G_kwargs.num_pts_hair = opts.num_pts_hair
    c.G_kwargs.num_pts_rest = opts.num_pts_rest
    c.G_kwargs.geometry_ema_decay = opts.geometry_ema_decay
    c.G_kwargs.color_hist_bins = opts.color_hist_bins

    # Discriminator
    c.D_kwargs = dnnlib.EasyDict(block_kwargs=dnnlib.EasyDict(), mapping_kwargs=dnnlib.EasyDict(), epilogue_kwargs=dnnlib.EasyDict())
    c.D_kwargs.class_name = discriminator_file
    c.D_kwargs.block_kwargs.freeze_layers = opts.freezed
    c.D_kwargs.epilogue_kwargs.mbstd_group_size = opts.mbstd_group
    c.D_kwargs.channel_base = opts.cbase
    c.D_kwargs.channel_max = opts.cmax
    c.D_kwargs.disc_c_noise = opts.disc_c_noise
    c.D_kwargs.cam_loss_weight = opts.cam_loss_weight

    # Optimizer
    c.G_opt_kwargs = dnnlib.EasyDict(class_name="torch.optim.Adam", betas=[0.0, 0.99], eps=1e-8)
    c.G_opt_kwargs.lr = opts.glr
    c.D_opt_kwargs = dnnlib.EasyDict(class_name="torch.optim.Adam", betas=[0.0, 0.99], eps=1e-8)
    c.D_opt_kwargs.lr = opts.dlr

    # Training Data
    c.training_set_kwargs, dataset_name = init_dataset_kwargs(class_name=dataset_file, data=opts.data, cam_sample_mode=opts.cam_sample_mode)
    c.data_loader_kwargs = dnnlib.EasyDict(pin_memory=True, prefetch_factor=2)
    if opts.cond and not c.training_set_kwargs.use_labels:
        raise click.ClickException("--cond=True requires labels specified in dataset.json")
    c.training_set_kwargs.use_labels = opts.cond
    c.training_set_kwargs.xflip = opts.mirror
    c.training_set_kwargs.color_hist_bins = opts.color_hist_bins
    c.data_loader_kwargs.num_workers = opts.workers

    # Hyperparameters & settings.
    c.num_gpus = opts.gpus
    c.batch_size = opts.batch
    c.batch_gpu = opts.batch_gpu or opts.batch // opts.gpus
    c.metrics = opts.metrics
    c.total_kimg = opts.kimg
    c.kimg_per_tick = opts.tick
    c.image_snapshot_ticks = opts.img_snap
    c.network_snapshot_ticks = opts.network_snap
    c.random_seed = c.training_set_kwargs.random_seed = opts.seed

    # Sanity checks.
    if c.batch_size % c.num_gpus != 0:
        raise click.ClickException("--batch must be a multiple of --gpus")
    if c.batch_size % (c.num_gpus * c.batch_gpu) != 0:
        raise click.ClickException("--batch must be a multiple of --gpus times --batch-gpu")
    if c.batch_gpu < c.D_kwargs.epilogue_kwargs.mbstd_group_size:
        raise click.ClickException("--batch-gpu cannot be smaller than --mbstd")
    if any(not metric_main.is_valid_metric(metric) for metric in c.metrics):
        raise click.ClickException("\n".join(["--metrics can only contain the following values:"] + metric_main.list_valid_metrics()))

    # Base configuration.
    c.ema_kimg = c.batch_size * 10 / 32
    n_transformer_mapping = {256: 5, 512: 6, 1024: 7, 2048: 8}

    # Configuration about the model architecture
    c.G_kwargs.rendering_kwargs = {
        "image_resolution": c.training_set_kwargs.resolution,
        "custom_options":{
            "scale_init": np.log((1 / np.sqrt(opts.gaussian_num_pts)) * 0.5),
            "scale_threshold": np.log((1 / np.sqrt(opts.gaussian_num_pts)) * 0.5),
            "scale_end": np.log((1 / c.training_set_kwargs.resolution) * 0.5),
            "xyz_output_scale": 0.1,                            # Additional scale for coarsest xyz
            "res_end": c.training_set_kwargs.resolution // 4,
            "num_pts": opts.gaussian_num_pts,                   # Number of initial gaussians
            "use_start_pe": opts.start_pe,                      # Use positional encoding on learnable constant
            "n_transformer": n_transformer_mapping[c.training_set_kwargs.resolution]
        }
    }

    # Loss
    num_multiview = opts.num_multiview
    if c.batch_gpu == 4:
        num_multiview = num_multiview // 2
    c.loss_kwargs = dnnlib.EasyDict(class_name=loss_file)
    c.loss_kwargs.latent_mixing_prob = opts.latent_mixing_prob
    c.loss_kwargs.label_mixing_prob = opts.label_mixing_prob
    c.loss_kwargs.only_mix_gen = opts.only_mix_gen
    c.loss_kwargs.r1_gamma = opts.gamma
    c.loss_kwargs.loss_custom_options = {
        "knn_dists": opts.knn_dists,                    # coeff. of KNN distance
        "knn_num_ks": opts.knn_num_ks,                  # the number of KNN for calculating loss
        "center_dists": opts.center_dists,              # coeff. of center distance
        "is_resume": True if opts.resume is not None else False,
        "use_multiview_reg": opts.use_multiview_reg,
        "num_multiview": num_multiview,
        "context_reg_mul": opts.context_reg_mul,
    }
    c.loss_kwargs.blur_init_sigma = 10 # Blur the images seen by the discriminator.
    c.loss_kwargs.blur_fade_kimg = c.batch_size * opts.blur_fade_kimg / 32 # Fade out the blur during the first N kimg.
    c.loss_kwargs.resolution = c.training_set_kwargs.resolution
    c.loss_kwargs.use_context_reg = opts.use_context_reg
    c.loss_kwargs.use_lpips_context_reg = opts.use_lpips_context_reg
    c.loss_kwargs.mixing_prob_after_nimg = opts.mixing_prob_after_nimg
    c.loss_kwargs.mixing_after_nimg = opts.mixing_after_nimg
    c.loss_kwargs.ema_reg_weight = opts.ema_reg_weight
    c.loss_kwargs.ema_reg_weight_opa = opts.ema_reg_weight_opa
    c.loss_kwargs.use_geometry_ema = opts.use_geometry_ema
    c.loss_kwargs.color_hist_bins = opts.color_hist_bins

    if opts.resume_tick is not None:
        c.resume_tick = opts.resume_tick

    c.AutoResume = AutoResume
    if AutoResume is not None:
        c.auto_resume_details = AutoResume.get_resume_details()
        if c.auto_resume_details:
            c.resume_backup = c.auto_resume_details.get("BACKUP_RESUME_FILE", None)
            opts.resume = c.auto_resume_details.get("RESUME_FILE", None)        # this is stored in opts since it is used below
            opts.resume_kimg = int(c.auto_resume_details.get("CUR_NIMG", 0))    # this is stored in opts since it is used below
            c.wandb_run_name =  c.auto_resume_details.get("WANDB_RUNNAME", None)
            c.wandb_runid = c.auto_resume_details.get("WANDB_RUNID", None)
            c.resume_tick = int(c.auto_resume_details.get("RESUME_TICK", 0))
            print("Found details of a requested auto-resume: checkpoint=%s wandb_runid=%s" % (opts.resume, c.wandb_runid))
            print("resume iter_num = ", opts.resume_kimg)
        else:
            print("No auto-resume details from a previous job detected")

    # Resume.
    if opts.resume is not None:
        c.resume_pkl = opts.resume
        c.resume_kimg = opts.resume_kimg
        c.ema_rampup = None # Disable EMA rampup.
        if not opts.resume_blur:
            c.loss_kwargs.blur_init_sigma = 0

    # Performance-related toggles.
    c.D_kwargs.num_fp16_res = opts.d_num_fp16_res
    c.D_kwargs.conv_clamp = 256 if opts.d_num_fp16_res > 0 else None
    if opts.nobench:
        c.cudnn_benchmark = False

    try:
        import os
        opts.job_id = os.environ.get("SLURM_JOB_ID")
    except:
        pass

    # Description string.
    desc = opts.desc
    desc += f"_gpus-{c.num_gpus:d}"
    if opts.job_id != "":
        desc += f"_jobid-{opts.job_id}"

    # Launch.
    print("Launching")
    launch_training(c=c, desc=desc, outdir=opts.outdir)


if __name__ == "__main__":
    main()
