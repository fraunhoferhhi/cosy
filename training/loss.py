# SPDX-FileCopyrightText: Copyright (c) 2021-2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Loss functions."""

import numpy as np
from torch_utils.ops import conv2d_gradfix
from torch_utils.ops import upfirdn2d
from torch_utils.logger import CustomLogger
from typing import Union, Iterable
import torch

from camera_utils import focal2fov
from torch.nn.utils.clip_grad import clip_grad_norm_
from training.gaussian3d_splatting.custom_cam import CustomCam
from training.gaussian3d_splatting.renderer import Renderer

PARAMETERS_DTYPE = Union[torch.Tensor, Iterable[torch.Tensor]]


class Loss:
    def accumulate_gradients(self, phase, real_img, real_c, gen_z, gen_c, gain, cur_nimg, logger: CustomLogger,
                             tick_iteration: bool):  # to be overridden by subclass
        raise NotImplementedError()


class StyleGAN2Loss(Loss):
    def __init__(
            self,
            device,
            G,
            D,
            r1_gamma=10,
            blur_init_sigma=0,
            blur_fade_kimg=0,
            r1_gamma_init=0,
            r1_gamma_fade_kimg=0,
            resolution=512,
            latent_mixing_prob=0.0,
            label_mixing_prob=0.0,
            only_mix_gen=False,
            use_context_reg=False,
            use_lpips_context_reg=False,
            mixing_after_nimg=None,
            mixing_prob_after_nimg=None,
            ema_reg_weight=0.0,
            ema_reg_weight_opa=0.0,
            color_hist_bins=15,
            use_geometry_ema=False,
            loss_custom_options={}
    ):
        super().__init__()
        self.device = device
        self.G = G
        self.D = D
        self.r1_gamma = r1_gamma
        self.blur_init_sigma = blur_init_sigma
        self.blur_fade_kimg = blur_fade_kimg
        self.r1_gamma_init = r1_gamma_init
        self.r1_gamma_fade_kimg = r1_gamma_fade_kimg
        self.resolution = resolution
        self.resample_filter = upfirdn2d.setup_filter([1, 3, 3, 1], device=device)

        self.coeffs = loss_custom_options
        self.renderer_gaussian3d = Renderer(sh_degree=0)
        self.latent_mixing_prob = latent_mixing_prob
        self.label_mixing_prob = label_mixing_prob
        self.only_mix_gen = only_mix_gen
        self.use_context_reg = use_context_reg
        self.use_lpips_context_reg = use_lpips_context_reg

        self.mixing_after_nimg = mixing_after_nimg
        self.mixing_prob_after_nimg = mixing_prob_after_nimg
        self.zero_out_mixing_prob = 0.0
        self.ema_reg_weight = ema_reg_weight
        self.ema_reg_weight_opa = ema_reg_weight_opa
        self.use_geometry_ema = use_geometry_ema
        self.color_hist_bins = color_hist_bins

        if use_lpips_context_reg:
            import lpips
            self.lpips_fn = lpips.LPIPS(net='vgg').to(device)

    def run_G(self, z, c, resolution, update_emas=False, render_output=True, latent_mixing_prob=0.0, label_mixing_prob=0.0, return_first=False, use_context_reg=False, cur_nimg=None, disable_mixing=False, disc_step=False):

        # 1. apply mixing after nimg
        if self.mixing_after_nimg >= 0:
            if cur_nimg > self.mixing_after_nimg:
                latent_mixing_prob = self.mixing_prob_after_nimg

        # 2. if disc step and onlymixgen disable mixing
        if disc_step and self.only_mix_gen:
            latent_mixing_prob = 0.0
            label_mixing_prob = 0.0

        # 3. override mixing by early mixing strategy (even if onlymixgen is enabled)
        if cur_nimg < 100_000:
            # make sure that the components are well separated at the beginning
            swap_prob = 1.0
            label_mixing_prob = 0.2
        else:
            swap_prob = 0.5

        # 4. disable mixing for context regularization
        if disable_mixing:
            latent_mixing_prob = 0.0
            swap_prob = 0.0
            label_mixing_prob = 0.0

        swap_indices = torch.rand((c.shape[0], 1), device=c.device) < swap_prob
        ws_dict = self.G.mapping(z=z, c=c, swap_indices=swap_indices, update_emas=update_emas)

        if label_mixing_prob > 0.0:
            # hair
            if torch.rand(1, device=self.device) < label_mixing_prob:
                shift_amount = np.random.randint(8)
                c_shift = torch.roll(c.clone(), shift_amount, dims=0)
                c[:, 27: 27 + self.color_hist_bins] = c_shift[:, 27: 27 + self.color_hist_bins]

            # face
            if torch.rand(1, device=self.device) < label_mixing_prob:
                shift_amount = np.random.randint(8)
                c_shift = torch.roll(c.clone(), shift_amount, dims=0)
                c[:, 27 + self.color_hist_bins: 27 + self.color_hist_bins*2] = c_shift[:, 27 + self.color_hist_bins: 27 + self.color_hist_bins*2]

            # rest
            if torch.rand(1, device=self.device) < label_mixing_prob:
                shift_amount = np.random.randint(8)
                c_shift = torch.roll(c.clone(), shift_amount, dims=0)
                c[:, 27 + self.color_hist_bins*2: 27 + self.color_hist_bins*3] = c_shift[:, 27 + self.color_hist_bins*2: 27 + self.color_hist_bins*3]

        if self.zero_out_mixing_prob > 0 and not disable_mixing:
            # hair
            if torch.rand(1, device=self.device) < self.zero_out_mixing_prob:
                zero_indices = torch.rand((c.shape[0], 1), device=c.device) < swap_prob
                c[:, 27: 27 + self.color_hist_bins] = torch.where(zero_indices, torch.zeros_like(c[:, 27: 27 + self.color_hist_bins]), c[:, 27: 27 + self.color_hist_bins])
            # rest
            if torch.rand(1, device=self.device) < self.zero_out_mixing_prob:
                zero_indices = torch.rand((c.shape[0], 1), device=c.device) < swap_prob
                c[:, 27 + self.color_hist_bins*2: 27 + self.color_hist_bins*3] = torch.where(zero_indices, torch.zeros_like(c[:, 27 + self.color_hist_bins*2: 27 + self.color_hist_bins*3]), c[:, 27 + self.color_hist_bins*2: 27 + self.color_hist_bins*3])

        gen_output = self.G.synthesis(ws_dict, c, resolution=resolution, update_emas=update_emas, render_output=render_output,
                                      latent_mixing_prob=latent_mixing_prob, return_first=return_first, context_reg=use_context_reg)
        return gen_output, ws_dict, c, latent_mixing_prob

    def run_D(self, img, c, blur_sigma=0, update_emas=False, logger=None, real=False, tick_iteration=False):
        blur_size = np.floor(blur_sigma * 3)
        if blur_size > 0:
            with torch.autograd.profiler.record_function('blur'):
                f = torch.arange(-blur_size, blur_size + 1, device=img['image'].device).div(blur_sigma).square().neg().exp2()
                img['image'] = upfirdn2d.filter2d(img['image'], f / f.sum())
        result = self.D(img, c, update_emas=update_emas)

        if tick_iteration:
            for key in result.keys():
                if logger is not None:
                    logger.add(f"Scores Split {'real' if real else 'fake'}", key, result[key])
        logits = result["combined"]
        return logits

    def accumulate_gradients(self, phase, real_img, real_c, gen_z, gen_c, gain, cur_nimg, logger: CustomLogger, tick_iteration: bool):
        gen_c_generator = gen_c.clone()
        gen_c_discriminator = gen_c.clone()

        device = gen_z.device
        assert phase in ['Gmain', 'Greg', 'Gboth', 'Dmain', 'Dreg', 'Dboth']
        if self.G.rendering_kwargs.get('density_reg', 0) == 0:
            phase = {'Greg': 'none', 'Gboth': 'Gmain'}.get(phase, phase)
        if self.r1_gamma == 0:
            phase = {'Dreg': 'none', 'Dboth': 'Dmain'}.get(phase, phase)
        blur_sigma = max(1 - cur_nimg / (self.blur_fade_kimg * 1e3), 0) * self.blur_init_sigma if self.blur_fade_kimg > 0 else 0
        if tick_iteration:
            logger.add("Training", "blur sigma", blur_sigma)
        r1_gamma = self.r1_gamma

        real_img = {'image': real_img}

        # Gmain: Maximize logits for generated images.
        if phase in ['Gmain', 'Gboth']:
            with torch.autograd.profiler.record_function('Gmain_forward'):
                if self.coeffs["use_multiview_reg"]:
                    # multi view regularization
                    gen_result, _gen_ws, gen_c_generator, _latent_mixing_prob = self.run_G(
                        gen_z,
                        gen_c_generator,
                        resolution=self.resolution,
                        render_output=False,
                        latent_mixing_prob=self.latent_mixing_prob,
                        label_mixing_prob=self.label_mixing_prob,
                        use_context_reg=self.use_context_reg and not self.use_lpips_context_reg,
                        update_emas=True,
                        cur_nimg=cur_nimg,
                    )
                    num_opt_steps = self.coeffs["num_multiview"]
                    fov = focal2fov(gen_c_generator[0, 20]).to(device)
                    loss_Gmain = 0
                    gen_c_shift = gen_c_generator.clone().to(device)

                    for i in range(num_opt_steps):
                        gen_c_shift = torch.roll(gen_c_shift, 1, dims=0)
                        batch_renderings = []
                        batch_cams = []
                        for batch_idx, current_scene in enumerate(gen_result["gaussian_params"]):
                            extrinsic = gen_c_shift[batch_idx, :16].reshape(4, 4)
                            render_cam = CustomCam(self.resolution, self.resolution, fovy=fov, fovx=fov, extr=extrinsic, device=device)
                            bg = torch.rand(3, device=device)
                            ret_dict = self.renderer_gaussian3d.render(gaussian_params=current_scene, viewpoint_camera=render_cam, bg=bg)
                            batch_renderings.append(ret_dict["image"])
                            batch_cams.append(torch.concat([extrinsic.reshape(-1), gen_c_generator[batch_idx, 16:]], dim=0))

                        renderings = torch.stack(batch_renderings, dim=0)
                        cams = torch.stack(batch_cams, dim=0)
                        gen_logits = self.run_D({"image": renderings}, cams, blur_sigma=blur_sigma, logger=logger, real=False, tick_iteration=tick_iteration)
                        loss_Gmain += torch.nn.functional.softplus(-gen_logits)
                    loss_Gmain /= num_opt_steps
                else:
                    # normal pass
                    gen_result, _gen_ws, gen_c_generator, _latent_mixing_prob = self.run_G(
                        gen_z,
                        gen_c_generator,
                        resolution=self.resolution,
                        latent_mixing_prob=self.latent_mixing_prob,
                        label_mixing_prob=self.label_mixing_prob,
                        use_context_reg=self.use_context_reg and not self.use_lpips_context_reg,
                        update_emas=True,
                        cur_nimg=cur_nimg,
                    )
                    gen_logits = self.run_D(gen_result, gen_c_generator, blur_sigma=blur_sigma, logger=logger, real=False, tick_iteration=tick_iteration)
                    loss_Gmain = torch.nn.functional.softplus(-gen_logits)

                dist = 0
                dist_center = 0
                if "anchors" in gen_result.keys():
                    for anchors_cond_iter, num_points, dist_mean_scale, knn_scale, init_pos in gen_result['anchors']:
                        anchors_cond = anchors_cond_iter[:, :num_points]
                        num_knn = anchors_cond.shape[1] // 4
                        dist += knn_distance(anchors_cond, k=num_knn).mean() * knn_scale
                        dist_center += (init_pos - anchors_cond.mean(dim=1)).square().mean() * dist_mean_scale

                # context_reg = 0
                # if self.use_context_reg:
                #     if self.use_lpips_context_reg:
                #         z = torch.concat([gen_z[0:1], torch.concat([gen_z[0:1, :512], torch.randn([1, 512], device=self.device), gen_z[0:1, 512*2:]], dim=-1)], dim=0)
                #         c = torch.concat([gen_c_generator[0:1], gen_c_generator[0:1]], dim=0)
                #         gen_result, _gen_ws, gen_c_generator, _latent_mixing_prob_reg = self.run_G(z, c, resolution=256, cur_nimg=cur_nimg, disable_mixing=True)
                #         distance = torch.mean(self.lpips_fn(gen_result["image"][0], gen_result["image"][1]))
                #         lower = 0.25
                #         upper = 0.35
                #         context_reg += torch.nn.functional.relu(lower - distance) + torch.nn.functional.relu(distance - upper)
                #     else:
                #         context_reg += gen_result["context_diff"] * self.coeffs["context_reg_mul"]

                context_reg = 0
                if self.use_context_reg and cur_nimg > 100_000:
                    if self.use_lpips_context_reg:
                        z = torch.concat([gen_z[0:1], torch.concat([gen_z[0:1, :512], torch.randn([1, 512], device=self.device), gen_z[0:1, 512*2:]], dim=-1)], dim=0)
                        c = torch.concat([gen_c_generator[0:1], gen_c_generator[0:1]], dim=0)
                        gen_result, _gen_ws, gen_c_generator, _latent_mixing_prob_reg = self.run_G(z, c, resolution=256, cur_nimg=cur_nimg, disable_mixing=True)
                        context_reg += torch.mean(self.lpips_fn(gen_result["image"][0], gen_result["image"][1]))
                    else:
                        context_reg += gen_result["context_diff"]

                ema_reg = 0
                ema_reg_weight = self.ema_reg_weight
                ema_reg_weight_opa = self.ema_reg_weight_opa
                if cur_nimg < 50_000: # allow the model to grow to the full size first
                    ema_reg_weight = self.ema_reg_weight / 10
                    ema_reg_weight_opa = self.ema_reg_weight_opa / 10
                if self.use_geometry_ema:
                    ema_reg = gen_result["ema_diff"] * ema_reg_weight
                    ema_reg_opa = gen_result["ema_diff_opa"] * ema_reg_weight_opa

                if tick_iteration:
                    logger.add("Dist Loss", "KNN", dist)
                    logger.add("Dist Loss", "Center", dist_center)
                    logger.add("Loss_Sign", "signs_fake", gen_logits.sign())
                    logger.add("Loss", "G_loss", loss_Gmain)
                    logger.add("Mixing", "latent_mixing_prob_gen", _latent_mixing_prob)
                    logger.add("Context Reg Abs", "context_reg", context_reg)
                    logger.add("EMA Reg", "face_geometry", ema_reg)
                    logger.add("EMA Reg", "face_opacity", ema_reg_opa)

            with torch.autograd.profiler.record_function('Gmain_backward'):
                total_loss = (loss_Gmain).mean().mul(gain)
                total_loss += dist_center * self.coeffs['center_dists']
                total_loss += dist * self.coeffs['knn_dists']
                total_loss += context_reg * self.coeffs["context_reg_mul"]
                total_loss += ema_reg
                total_loss += ema_reg_opa
                total_loss.backward()
                clip_grad_norm_(self.G.parameters(), max_norm=20)

        # Dmain: Minimize logits for generated images.
        loss_Dgen = 0
        if phase in ['Dmain', 'Dboth']:
            with torch.autograd.profiler.record_function('Dgen_forward'):
                gen_result, _gen_ws, gen_c_discriminator, _latent_mixing_prob_disc = self.run_G(
                    gen_z,
                    gen_c_discriminator,
                    resolution=self.resolution,
                    update_emas=True,
                    label_mixing_prob=0 if self.only_mix_gen else self.label_mixing_prob,
                    latent_mixing_prob=0 if self.only_mix_gen else self.latent_mixing_prob,
                    cur_nimg=cur_nimg,
                    disc_step=True
                )
                gen_logits = self.run_D(gen_result, gen_c_discriminator, blur_sigma=blur_sigma, update_emas=True, logger=logger, real=False,
                                        tick_iteration=tick_iteration)
                loss_Dgen = torch.nn.functional.softplus(gen_logits)
                if tick_iteration:
                    logger.add("Mixing", "latent_mixing_prob_disc", _latent_mixing_prob_disc)
                    logger.add_tensor_stats("3dgs", "_xyz", gen_result["gaussian_params"][0]["_xyz"])
                    logger.add_tensor_stats("3dgs", "_features_dc", gen_result["gaussian_params"][0]["_features_dc"])
                    logger.add_tensor_stats("3dgs", "_scaling", gen_result["gaussian_params"][0]["_scaling"])
                    logger.add_tensor_stats("3dgs", "_rotation", gen_result["gaussian_params"][0]["_rotation"])
                    logger.add_tensor_stats("3dgs", "_opacity", gen_result["gaussian_params"][0]["_opacity"])
                    logger.add("Scores", "scores_fake", gen_logits)
                    logger.add("Loss_Sign", "signs_fake", gen_logits.sign())

            with torch.autograd.profiler.record_function('Dgen_backward'):
                (loss_Dgen).mean().mul(gain).backward()  # Do not use contrastive loss for D_gen
                clip_grad_norm_(self.D.parameters(), max_norm=5)

        # Dmain: Maximize logits for real images.
        # Dr1: Apply R1 regularization.
        if phase in ['Dmain', 'Dreg', 'Dboth']:
            name = 'Dreal' if phase == 'Dmain' else 'Dr1' if phase == 'Dreg' else 'Dreal_Dr1'
            with torch.autograd.profiler.record_function(name + '_forward'):
                real_img_tmp_image = real_img['image'].detach().requires_grad_(phase in ['Dreg', 'Dboth'])
                real_img_tmp = {'image': real_img_tmp_image}
                real_logits = self.run_D(real_img_tmp, real_c, blur_sigma=blur_sigma, real=True, logger=logger, tick_iteration=tick_iteration)

                if tick_iteration:
                    logger.add("Scores", "scores_real", real_logits)
                    logger.add("Loss_Sign", "signs_real", real_logits.sign())

                loss_Dreal = 0
                if phase in ['Dmain', 'Dboth']:
                    loss_Dreal = torch.nn.functional.softplus(-real_logits)
                    if tick_iteration:
                        logger.add("Loss", "D_loss", loss_Dgen + loss_Dreal)

                loss_Dr1 = 0
                if phase in ['Dreg', 'Dboth']:
                    with torch.autograd.profiler.record_function('r1_grads'), conv2d_gradfix.no_weight_gradients():
                        r1_grads = torch.autograd.grad(outputs=[real_logits.sum()], inputs=[real_img_tmp['image']], create_graph=True, only_inputs=True)
                        r1_grads_image = r1_grads[0]
                    r1_penalty = r1_grads_image.square().sum([1, 2, 3])
                    loss_Dr1 = r1_penalty * (r1_gamma / 2)
                    if tick_iteration:
                        logger.add("Reg", "D_reg", loss_Dr1)
                        logger.add("Reg", "r1_penalty", r1_penalty)

            with torch.autograd.profiler.record_function(name + '_backward'):
                (loss_Dreal + loss_Dr1).mean().mul(gain).backward()
                clip_grad_norm_(self.D.parameters(), max_norm=5)


def knn_distance(pos, k):
    x = pos.permute(0, 2, 1)
    B, dims, N = x.shape

    xt = x.permute(0, 2, 1)
    xi = -2 * torch.bmm(xt, x)
    xs = torch.sum(xt ** 2, dim=2, keepdim=True)
    xst = xs.permute(0, 2, 1)
    dist = xi + xs + xst  # [B, N, N]

    # get k NN id
    _, idx_o = torch.sort(dist, dim=2)
    idx = idx_o[:, :, 1:k + 1]  # [B, N, k]
    idx = idx.contiguous().view(B, N * k)

    # gather
    neighbors = []
    for b in range(B):
        tmp = torch.index_select(x[b], 1, idx[b])  # [d, N*k] <- [d, N], 0, [N*k]
        tmp = tmp.view(dims, N, k)
        neighbors.append(tmp)

    neighbors = torch.stack(neighbors)  # [B, d, N, k]

    # centralize
    central = x.unsqueeze(3)  # [B, d, N, 1]
    central = central.repeat(1, 1, 1, k)  # [B, d, N, k]

    return (central - neighbors).square().mean(dim=[1, 3])

