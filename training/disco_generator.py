# SPDX-FileCopyrightText: Copyright (c) 2021-2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
import torch
import numpy as np
import dnnlib

from dnnlib import EasyDict
from camera_utils import focal2fov
from torch_utils import persistence
from training.gaussian3d_splatting.custom_cam import CustomCam
from training.networks_stylegan2 import MappingNetwork
from training.gaussian3d_splatting.renderer import Renderer
from training.point_generator import CoordInjection_const
from training.point_generator_continue import PointGeneratorContinue
from training.transformer_inter import Transformer


@persistence.persistent_class
class CGSGenerator(torch.nn.Module):
    def __init__(self,
        c_dim,                      # Conditioning label (C) dimensionality.
        w_dim,                      # Intermediate latent (W) dimensionality.
        img_resolution,             # Output resolution.
        img_channels,               # Number of output color channels.
        use_shape_context=True,
        context_dim=4,
        context_shape_dim=4,
        template_dim=0,
        config_name="",
        num_pts_face=500,
        num_pts_glasses=100,
        num_pts_hair=250,
        num_pts_rest=250,
        geometry_ema_decay=0.995,
        color_hist_bins=15,
        mapping_kwargs      = {},   # Arguments for MappingNetwork.
        rendering_kwargs    = {},
        **synthesis_kwargs,         # Arguments for SynthesisNetwork.
    ):
        super().__init__()

        self.renderer_gaussian3d = Renderer(sh_degree=0)
        self.config = dnnlib.util.construct_class_by_name(class_name=config_name)

        self.context_dim = context_dim
        self.use_shape_context = use_shape_context
        self.shape_w_dim = context_shape_dim if self.use_shape_context else 0

        self.template_dim = template_dim
        self.z_dim = 512 + 512 + 512
        self.color_hist_bins = color_hist_bins
        self.c_dim = c_dim
        self.w_dim = w_dim

        self.img_channels=img_channels
        self.resolution = img_resolution
        self.rendering_kwargs = rendering_kwargs
        self.custom_options = rendering_kwargs['custom_options']

        # shared features
        self.num_pts_face = num_pts_face
        self.num_pts_glasses = num_pts_glasses
        self.num_pts_hair = num_pts_hair
        self.num_pts_rest = num_pts_rest
        total_points = self.num_pts_face + self.num_pts_glasses + self.num_pts_hair + self.num_pts_rest
        random_coords = torch.randn((total_points, 3))
        self._xyz = torch.nn.Parameter(random_coords * torch.rsqrt(torch.mean(random_coords ** 2, dim=1, keepdim=True) + 1e-8) * 0.3)
        self.conv_in = CoordInjection_const(pe_dim=256, pe_res=512)
        self.backbone_transformer = Transformer(width=512, layers=1, w_dim=w_dim, num_first_layers=6)

        # global anchors
        self.init_xyz_face = torch.nn.Parameter(torch.tensor([0.0, 0.0, 0.0])) # xyz flags them to have a 0.01 lower lr
        self.init_xyz_glas = torch.nn.Parameter(torch.tensor([0.0, 0.05, 0.1])) # xyz flags them to have a 0.01 lower lr
        self.init_xyz_hair = torch.nn.Parameter(torch.tensor([0.0, 0.1, 0.0])) # xyz flags them to have a 0.01 lower lr
        self.init_xyz_rest = torch.nn.Parameter(torch.tensor([0.0, -0.4, 0.0])) # xyz flags them to have a 0.01 lower lr

        # point generators
        self.point_gen_glasses =    PointGeneratorContinue(w_dim=w_dim, num_init_points=self.num_pts_glasses,   n_transformer=self.custom_options["n_transformer"], options=dict(self.custom_options), shape_cond_dim=self.shape_w_dim)
        self.point_gen_head =       PointGeneratorContinue(w_dim=w_dim, num_init_points=self.num_pts_face,      n_transformer=self.custom_options["n_transformer"], options=dict(self.custom_options), color_cond_dim=self.color_hist_bins, shape_cond_dim=self.shape_w_dim)
        self.point_gen_hair =       PointGeneratorContinue(w_dim=w_dim, num_init_points=self.num_pts_hair,      n_transformer=self.custom_options["n_transformer"], options=dict(self.custom_options), color_cond_dim=self.color_hist_bins, shape_cond_dim=self.shape_w_dim)
        self.point_gen_rest =       PointGeneratorContinue(w_dim=w_dim, num_init_points=self.num_pts_rest,      n_transformer=self.custom_options["n_transformer"], options=dict(self.custom_options), color_cond_dim=self.color_hist_bins, shape_cond_dim=self.shape_w_dim)

        self.geometry_ema_decay = geometry_ema_decay
        self.register_buffer('ema_geometry', torch.zeros([self.point_gen_head.n_points_total, 3]))
        self.register_buffer('ema_geometry_opa', torch.zeros([self.point_gen_head.n_points_total, 1]))


        print(f"Total points: {self.point_gen_head.n_points_total + self.point_gen_glasses.n_points_total + self.point_gen_hair.n_points_total + self.point_gen_rest.n_points_total}, "
              f"face: {self.point_gen_head.n_points_total}, "
              f"glasses: {self.point_gen_glasses.n_points_total}, "
              f"hair: {self.point_gen_hair.n_points_total}, "
              f"rest: {self.point_gen_rest.n_points_total}"
        )

        # mappings
        if template_dim > 0:
            self.template_mapping = MappingNetwork(z_dim=self.color_hist_bins * 3 + self.shape_w_dim,  c_dim=0, w_dim=self.template_dim, num_ws=None, w_avg_beta=None, **mapping_kwargs)
            self.combined_mapping = MappingNetwork(z_dim=512,       c_dim=self.template_dim, w_dim=512, num_ws=self.backbone_transformer.num_ws, **mapping_kwargs)
        else:
            self.combined_mapping = MappingNetwork(z_dim=512,       c_dim=self.color_hist_bins * 3 + self.shape_w_dim, w_dim=512, num_ws=self.backbone_transformer.num_ws, **mapping_kwargs)

        if self.use_shape_context:
            self.mapping_network_shape = MappingNetwork(z_dim=512, c_dim=0, w_dim=self.shape_w_dim, num_ws=None, w_avg_beta=None, **mapping_kwargs)

        self.context_mapping =      MappingNetwork(z_dim=512, c_dim=0, w_dim=self.context_dim, num_ws=None, w_avg_beta=None, **mapping_kwargs)
        self.context_mapping_hair = MappingNetwork(z_dim=512, c_dim=self.context_dim, w_dim=512, num_ws=self.point_gen_head.num_ws, **mapping_kwargs)
        self.context_mapping_face = MappingNetwork(z_dim=512, c_dim=self.context_dim, w_dim=512, num_ws=self.point_gen_head.num_ws, **mapping_kwargs)
        self.context_mapping_glas = MappingNetwork(z_dim=512, c_dim=self.context_dim, w_dim=512, num_ws=self.point_gen_head.num_ws, **mapping_kwargs)
        self.context_mapping_rest = MappingNetwork(z_dim=512, c_dim=self.context_dim, w_dim=512, num_ws=self.point_gen_head.num_ws, **mapping_kwargs)

    def mapping(self, z, c=None, swap_indices=None, truncation_psi=1, truncation_cutoff=None, update_emas=False):
        return_dict = {}

        if self.use_shape_context:
            # mapping_network_shape has no w_avg (w_avg_beta=None), so truncation does not apply to it.
            ws_shape = self.mapping_network_shape(z=z[:, 512*2:512*3], update_emas=update_emas)
            return_dict["ws_shape"] = ws_shape

        if swap_indices is not None:
            c_swapped = torch.roll(c.clone(), 1, 0)
            shape_swapped = torch.roll(return_dict["ws_shape"].clone(), 1, 0)
            c = torch.where(swap_indices, c_swapped, c)
            return_dict["ws_shape"] = torch.where(swap_indices, shape_swapped, return_dict["ws_shape"])
        ws_context = self.context_mapping(z=z[:, 512:512*2])
        return_dict["ws_context"] = ws_context



        if self.template_dim > 0:
            template = self.template_mapping(c[:, 27:])
            ws_combined = self.combined_mapping(z=z[:, :512], c=template, truncation_psi=truncation_psi, truncation_cutoff=truncation_cutoff, update_emas=update_emas)
        else:
            if self.use_shape_context:
                ws_combined = self.combined_mapping(z=z[:, :512], c=torch.cat([c[:, 27:], return_dict["ws_shape"]], dim=-1), truncation_psi=truncation_psi, truncation_cutoff=truncation_cutoff, update_emas=update_emas)
            else:
                ws_combined = self.combined_mapping(z=z[:, :512], c=c[:, 27:], truncation_psi=truncation_psi, truncation_cutoff=truncation_cutoff, update_emas=update_emas)

        return_dict["ws_combined"] = ws_combined
        return return_dict

    def synthesis(self, ws_dict, c, resolution=None, random_bg=True, render_output=True, latent_mixing_prob=None, single_image=False, context_reg=False, update_emas=False, use_ema_template=False, **synthesis_kwargs):
        ws_orig = ws_dict["ws_combined"]
        ws_context = ws_dict["ws_context"]
        ws_shape = ws_dict["ws_shape"] if self.use_shape_context else None

        device = ws_orig.device
        batch_size = len(ws_orig)

        if resolution is None:
            resolution = self.resolution
        else:
            self.resolution = resolution

        cam2world_matrix = c[:, :16].view(-1, 4, 4)
        intrinsics =  c[:,    16:25].view(-1, 3, 3)
        only_show =   c[:,    25:26]
        has_glasses = c[:,    26:27]
        cond = EasyDict()
        cond["glasses"] = None
        cond["hair"] = c[:, 27 :27 + self.color_hist_bins]
        cond["face"] = c[:, 27 + self.color_hist_bins:27 + self.color_hist_bins*2]
        cond["rest"] = c[:, 27 + self.color_hist_bins*2:27 + self.color_hist_bins*3]

        sample_coordinates = torch.tanh(self._xyz.unsqueeze(0).repeat(batch_size, 1, 1))
        x = self.conv_in(sample_coordinates)
        backbone_feature = self.backbone_transformer(x, ws_orig)[0]

        num_point_list = [self.num_pts_face, self.num_pts_glasses, self.num_pts_hair, self.num_pts_rest]
        gen_list = [self.point_gen_head, self.point_gen_glasses, self.point_gen_hair, self.point_gen_rest]
        names = ["face", "glasses", "hair", "rest"]
        results = {}
        start = 0
        end = 0
        context_mappings = [self.context_mapping_face, self.context_mapping_glas, self.context_mapping_hair, self.context_mapping_rest]

        for gen, num_point, name, i, context_mapping in zip(gen_list, num_point_list, names, range(len(names)), context_mappings): # todo filter only show
            end += num_point

            if single_image and only_show[0] != i + 1:
                start = end
                continue

            if latent_mixing_prob is not None and torch.rand(1, device=device).item() < latent_mixing_prob:
                shift_amount = np.random.randint(1, batch_size)
                shifted_backbone_feature = torch.roll(backbone_feature, shifts=shift_amount, dims=0)
                ws_shifted = torch.roll(ws_orig, shifts=shift_amount, dims=0)

                if context_reg:
                    # copy the last entry to the end of the list
                    ws_shifted_ext = torch.cat([ws_shifted, ws_shifted[-1:]], dim=0)
                    shifted_backbone_feature_ext = torch.cat([shifted_backbone_feature, shifted_backbone_feature[-1:]], dim=0)
                    if cond[name] is not None:
                        cond_ext = torch.cat([cond[name], cond[name][-1:]], dim=0)
                    else:
                        cond_ext = None
                    ws_shape_ext = torch.cat([ws_shape, ws_shape[-1:]], dim=0)

                    ws_context_ext = torch.cat([ws_context, ws_context[-2:-1]], dim=0) # use a different context for the last entry
                    ws_shifted_ext = context_mapping(z=ws_shifted_ext[:, 0, :], c=ws_context_ext)
                    results[name] = gen(shifted_backbone_feature_ext[:, start:end, :], ws_shifted_ext, color_cond=cond_ext, shape_cond=ws_shape_ext)
                else:
                    ws_shifted = context_mapping(z=ws_shifted[:, 0, :], c=ws_context)
                    results[name] = gen(shifted_backbone_feature[:, start:end, :], ws_shifted, color_cond=cond[name], shape_cond=ws_shape)
            else:
                if context_reg:
                    # copy the last entry to the end of the list
                    ws_ext = torch.cat([ws_orig, ws_orig[-1:]], dim=0)
                    backbone_feature_ext = torch.cat([backbone_feature, backbone_feature[-1:]], dim=0)
                    if cond[name] is not None:
                        cond_ext = torch.cat([cond[name], cond[name][-1:]], dim=0)
                    else:
                        cond_ext = None
                    ws_shape_ext = torch.cat([ws_shape, ws_shape[-1:]], dim=0)

                    ws_context_ext = torch.cat([ws_context, ws_context[-2:-1]], dim=0) # use a different context for the last entry
                    ws_cur_ext = context_mapping(z=ws_ext[:, 0, :], c=ws_context_ext)
                    results[name] = gen(backbone_feature_ext[:, start:end, :], ws_cur_ext, color_cond=cond_ext, shape_cond=ws_shape_ext)
                else:
                    ws_cur = context_mapping(z=ws_orig[:, 0, :], c=ws_context)
                    results[name] = gen(backbone_feature[:, start:end, :], ws_cur, color_cond=cond[name], shape_cond=ws_shape)
            start = end

        context_diff = 0
        average_face_geom_list = []
        average_face_opacity_list = []
        if context_reg:
            for key in results.keys():
                context_diff += torch.mean(torch.square(results[key]["xyz"][-1] -       results[key]["xyz"][-2]))
                context_diff += torch.mean(torch.square(results[key]["opacity"][-1] -   results[key]["opacity"][-2]))
                context_diff += torch.mean(torch.square(results[key]["scale"][-1] -     results[key]["scale"][-2]))
                context_diff += torch.mean(torch.square(results[key]["rotation"][-1] -  results[key]["rotation"][-2]))
        gaussian_params = []
        rendered_images = []
        for batch_idx in range(batch_size):
            show_all = only_show[batch_idx] <= 0

            # empty scene
            gaussian_params_i = {
                "_xyz": torch.empty((0, 3), device=device),
                "_scaling": torch.empty((0, 3), device=device),
                "_rotation": torch.empty((0, 4), device=device),
                "_features_dc": torch.empty((0, 1, 3), device=device),
                "_features_rest": torch.empty((0, 0, 3), device=device),
                "_opacity": torch.empty((0, 1), device=device),
            }
            for i, name in zip(range(len(names)), names):
                if name == "face" and not single_image:
                    average_face_geom_list.append(results[name].xyz[batch_idx])
                    average_face_opacity_list.append(results[name].opacity[batch_idx])
                if show_all or only_show[batch_idx] == i + 1:
                    gaussian_params_i["_xyz"] = torch.concat([gaussian_params_i["_xyz"], results[name].xyz[batch_idx]], dim=0)
                    gaussian_params_i["_scaling"] = torch.concat([gaussian_params_i["_scaling"], results[name].scale[batch_idx]], dim=0)
                    gaussian_params_i["_rotation"] = torch.concat([gaussian_params_i["_rotation"], results[name].rotation[batch_idx]], dim=0)
                    if name == "glasses":
                        opacity = results[name].opacity[batch_idx] - 20 * (1 - torch.abs(has_glasses[batch_idx]))
                    else:
                        has_color_label = cond[name].abs().sum(-1, keepdims=True) / 3
                        opacity = results[name].opacity[batch_idx] - 20 * (1 - torch.abs(has_color_label[batch_idx]))
                    gaussian_params_i["_opacity"] = torch.concat([gaussian_params_i["_opacity"], opacity], dim=0)
                    gaussian_params_i["_features_dc"] = torch.concat([gaussian_params_i["_features_dc"], results[name].color[batch_idx].unsqueeze(1).contiguous()], dim=0)
                    gaussian_params_i["_features_rest"] = torch.concat([gaussian_params_i["_features_rest"], results[name].color[batch_idx].unsqueeze(1)[:, 0:0].contiguous()], dim=0)

            gaussian_params.append(gaussian_params_i)

            if use_ema_template:
                gaussian_params_i["_xyz"] = self.ema_geometry
                gaussian_params_i["_opacity"] = self.ema_geometry_opa

            if render_output:
                focalx, focaly, near, far = intrinsics[:, 0, 0], intrinsics[:, 1, 1], 0.1, 10
                fovx = focal2fov(focalx[batch_idx])
                fovy = focal2fov(focaly[batch_idx])
                cur_cam = CustomCam(resolution, resolution, fovy=fovy, fovx=fovx, extr=cam2world_matrix[batch_idx], device=device)
                if random_bg:
                    bg = torch.rand(3, device=device)
                else:
                    bg = torch.ones(3, device=device)
                ret_dict = self.renderer_gaussian3d.render(gaussian_params_i, cur_cam, bg=bg)
                rendered_images.append(ret_dict["image"].unsqueeze(0))

        return_dict = {}
        if not single_image:
            return_dict["anchors"] = [
                (results["face"].anchors, self.num_pts_face, self.config.face_gen.center_loss, self.config.face_gen.knn_loss, self.init_xyz_face),
                (results["glasses"].anchors, self.num_pts_glasses, self.config.glasses_gen.center_loss, self.config.glasses_gen.knn_loss, self.init_xyz_glas),
                (results["hair"].anchors, self.num_pts_hair, self.config.hair_gen.center_loss, self.config.hair_gen.knn_loss, self.init_xyz_hair),
                (results["rest"].anchors, self.num_pts_rest, self.config.rest_gen.center_loss, self.config.rest_gen.knn_loss, self.init_xyz_rest),
            ]
        return_dict["context_diff"] = context_diff
        return_dict["gaussian_params"] = gaussian_params


        if not single_image:
            if update_emas:
                self.ema_geometry = (self.ema_geometry * self.geometry_ema_decay + torch.mean(torch.stack(average_face_geom_list, dim=0), dim=0).detach() * (1 - self.geometry_ema_decay))
                self.ema_geometry_opa = (self.ema_geometry_opa * self.geometry_ema_decay + torch.mean(torch.stack(average_face_opacity_list, dim=0), dim=0).detach() * (1 - self.geometry_ema_decay))
            return_dict["ema_diff"] = torch.mean(torch.square(torch.stack(average_face_geom_list, dim=0) - self.ema_geometry[None, ...]))
            return_dict["ema_diff_opa"] = torch.mean(torch.square(torch.stack(average_face_opacity_list, dim=0) - self.ema_geometry_opa[None, ...]))

        if render_output:
            return_dict["image"] = torch.cat(rendered_images, dim=0).to(device)
        return return_dict

    def forward(self, z, c, truncation_psi=1, truncation_cutoff=None, neural_rendering_resolution=None, update_emas=False, cache_backbone=False, use_cached_backbone=False, random_bg=True, return_first=False, mix=False, use_ema_template=False, **synthesis_kwargs):
        ws_dict = self.mapping(
            z,
            c,
            truncation_psi=truncation_psi,
            truncation_cutoff=truncation_cutoff,
            update_emas=update_emas
        )

        return self.synthesis(
            ws_dict,
            c,
            update_emas=update_emas,
            neural_rendering_resolution=neural_rendering_resolution,
            cache_backbone=cache_backbone,
            use_cached_backbone=use_cached_backbone,
            random_bg=random_bg,
            return_first=return_first,
            latent_mixing_prob=1 if mix else 0,
            use_ema_template=use_ema_template,
            **synthesis_kwargs
        )
