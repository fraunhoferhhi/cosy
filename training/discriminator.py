# SPDX-FileCopyrightText: Copyright (c) 2021-2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Discriminator architectures from the paper
"Efficient Geometry-aware 3D Generative Adversarial Networks"."""

import numpy as np
import torch
from torch_utils import persistence
from training.networks_stylegan2 import DiscriminatorBlock, MappingNetwork, DiscriminatorEpilogue, DiscriminatorEpilogueCond

@persistence.persistent_class
class Discriminator(torch.nn.Module):
    def __init__(self,
                 c_dim,  # Conditioning label (C) dimensionality.
                 img_resolution,  # Input resolution.
                 img_channels,  # Number of input color channels.
                 architecture='resnet',  # Architecture: 'orig', 'skip', 'resnet'.
                 channel_base=32768,  # Overall multiplier for the number of channels.
                 channel_max=512,  # Maximum number of channels in any layer.
                 num_fp16_res=4,  # Use FP16 for the N highest resolutions.
                 conv_clamp=256,  # Clamp the output of convolution layers to +-X, None = disable clamping.
                 cmap_dim=None,  # Dimensionality of mapped conditioning label, None = default.
                 disc_c_noise=0,  # Corrupt camera parameters with X std dev of noise before disc. pose conditioning.
                 sr_upsample_factor=1,  # Ignored for SingleDiscriminator
                 cam_loss_weight=None,
                 use_bg_gen=False,
                 block_kwargs={},  # Arguments for DiscriminatorBlock.
                 mapping_kwargs={},  # Arguments for MappingNetwork.
                 epilogue_kwargs={},  # Arguments for DiscriminatorEpilogue.
                 ):
        super().__init__()

        self.c_dim = c_dim
        self.img_resolution = img_resolution
        self.img_resolution_log2 = int(np.log2(img_resolution))
        self.img_channels = img_channels
        self.block_resolutions = [2 ** i for i in range(self.img_resolution_log2, 2, -1)]
        channels_dict = {res: min(channel_base // res, channel_max) for res in self.block_resolutions + [4]}
        fp16_resolution = max(2 ** (self.img_resolution_log2 + 1 - num_fp16_res), 8)

        if cmap_dim is None:
            cmap_dim = channels_dict[4]
        if c_dim == 0:
            cmap_dim = 0

        common_kwargs = dict(img_channels=img_channels, architecture=architecture, conv_clamp=conv_clamp)
        cur_layer_idx = 0
        for res in self.block_resolutions:
            in_channels = channels_dict[res] if res < img_resolution else 0
            tmp_channels = channels_dict[res]
            out_channels = channels_dict[res // 2]
            use_fp16 = (res >= fp16_resolution)
            block = DiscriminatorBlock(in_channels, tmp_channels, out_channels, resolution=res, first_layer_idx=cur_layer_idx, use_fp16=use_fp16, **block_kwargs, **common_kwargs)
            setattr(self, f'b{res}', block)
            cur_layer_idx += block.num_layers

        if c_dim > 0:
            self.mapping = MappingNetwork(z_dim=0, c_dim=c_dim, w_dim=cmap_dim, num_ws=None, w_avg_beta=None, **mapping_kwargs) # only map camera params
        self.b4 = DiscriminatorEpilogue(channels_dict[4], cmap_dim=cmap_dim, resolution=4, **epilogue_kwargs, **common_kwargs)
        self.disc_c_noise = disc_c_noise

    def forward(self, img, c, update_emas=False, **block_kwargs):
        img = img['image']

        _ = update_emas  # unused
        x = None
        for res in self.block_resolutions:
            block = getattr(self, f'b{res}')
            x, img = block(x, img, **block_kwargs)

        cmap = None
        if self.c_dim > 0:
            if self.disc_c_noise > 0:
                c += torch.randn_like(c) * c.std(0) * self.disc_c_noise
            cmap = self.mapping(None, c)

        x = self.b4(x, img, cmap)
        return_dict = {"combined": x}
        return return_dict

    def extra_repr(self):
        return f'c_dim={self.c_dim:d}, img_resolution={self.img_resolution:d}, img_channels={self.img_channels:d}'


@persistence.persistent_class
class DiscriminatorCondBranch(torch.nn.Module):
    def __init__(self,
                 c_dim,  # Conditioning label (C) dimensionality.
                 img_resolution,  # Input resolution.
                 img_channels,  # Number of input color channels.
                 architecture='resnet',  # Architecture: 'orig', 'skip', 'resnet'.
                 channel_base=32768,  # Overall multiplier for the number of channels.
                 channel_max=512,  # Maximum number of channels in any layer.
                 num_fp16_res=4,  # Use FP16 for the N highest resolutions.
                 conv_clamp=256,  # Clamp the output of convolution layers to +-X, None = disable clamping.
                 cmap_dim=None,  # Dimensionality of mapped conditioning label, None = default.
                 disc_c_noise=0,  # Corrupt camera parameters with X std dev of noise before disc. pose conditioning.
                 cam_loss_weight=1.0,
                 sr_upsample_factor=1,  # Ignored for SingleDiscriminator
                 use_bg_gen=False,
                 block_kwargs={},  # Arguments for DiscriminatorBlock.
                 mapping_kwargs={},  # Arguments for MappingNetwork.
                 epilogue_kwargs={},  # Arguments for DiscriminatorEpilogue.
                 ):
        super().__init__()

        self.use_bg_gen = use_bg_gen
        self.c_dim = 25
        self.color_hist_bins = 15
        self.cam_loss_weight = cam_loss_weight
        self.img_resolution = img_resolution
        self.img_resolution_log2 = int(np.log2(img_resolution))
        self.img_channels = img_channels
        self.block_resolutions = [2 ** i for i in range(self.img_resolution_log2, 2, -1)]
        channels_dict = {res: min(channel_base // res, channel_max) for res in self.block_resolutions + [4]}
        fp16_resolution = max(2 ** (self.img_resolution_log2 + 1 - num_fp16_res), 8)

        if cmap_dim is None:
            cmap_dim = channels_dict[4]
        if c_dim == 0:
            cmap_dim = 0

        common_kwargs = dict(img_channels=img_channels, architecture=architecture, conv_clamp=conv_clamp)
        cur_layer_idx = 0
        for res in self.block_resolutions:
            in_channels = channels_dict[res] if res < img_resolution else 0
            tmp_channels = channels_dict[res]
            out_channels = channels_dict[res // 2]
            use_fp16 = (res >= fp16_resolution)
            block = DiscriminatorBlock(in_channels, tmp_channels, out_channels, resolution=res,
                                       first_layer_idx=cur_layer_idx, use_fp16=use_fp16, **block_kwargs, **common_kwargs)
            setattr(self, f'b{res}', block)
            cur_layer_idx += block.num_layers



        self.b4_glasses = DiscriminatorEpilogueCond(channels_dict[4], cmap_dim=0, resolution=4, **common_kwargs)

        self.b4_cam = DiscriminatorEpilogue(channels_dict[4], cmap_dim=cmap_dim, resolution=4, **epilogue_kwargs, **common_kwargs)
        self.mapping_cam = MappingNetwork(z_dim=0, c_dim=self.c_dim, w_dim=cmap_dim, num_ws=None, w_avg_beta=None, **mapping_kwargs)

        self.b4_hair = DiscriminatorEpilogue(channels_dict[4], cmap_dim=cmap_dim, resolution=4, **common_kwargs)
        self.mapping_hair = MappingNetwork(z_dim=0, c_dim=self.color_hist_bins, w_dim=cmap_dim, num_ws=None, w_avg_beta=None, **mapping_kwargs)

        self.b4_skin = DiscriminatorEpilogue(channels_dict[4], cmap_dim=cmap_dim, resolution=4, **common_kwargs)
        self.mapping_skin = MappingNetwork(z_dim=0, c_dim=self.color_hist_bins, w_dim=cmap_dim, num_ws=None, w_avg_beta=None, **mapping_kwargs)

        self.b4_cloth = DiscriminatorEpilogue(channels_dict[4], cmap_dim=cmap_dim, resolution=4, **common_kwargs)
        self.mapping_cloth = MappingNetwork(z_dim=0, c_dim=self.color_hist_bins, w_dim=cmap_dim, num_ws=None, w_avg_beta=None, **mapping_kwargs)

        if self.use_bg_gen:
            self.b4_bg = DiscriminatorEpilogue(channels_dict[4], cmap_dim=cmap_dim, resolution=4, **common_kwargs)
            self.mapping_bg = MappingNetwork(z_dim=0, c_dim=self.color_hist_bins, w_dim=cmap_dim, num_ws=None, w_avg_beta=None, **mapping_kwargs)

        self.disc_c_noise = disc_c_noise

    def forward(self, img, c, update_emas=False, **block_kwargs):
        img = img['image']
        cam =           c[:, :25]
        debug_flag =    c[:, 25:26]
        has_glasses =   c[:, 26:27]
        hair_color =    c[:, 27:27+self.color_hist_bins]
        skin_color =    c[:, 27+self.color_hist_bins:27+self.color_hist_bins*2]
        cloth_color =   c[:, 27+self.color_hist_bins*2:27+self.color_hist_bins*3]

        hair_mul = 1#1.0151842559424535
        skin_mul = 1#1.000414457418073
        cloth_mul = 1#1.12276649664774
        glasses_mul = 5

        _ = update_emas  # unused
        x = None
        for res in self.block_resolutions:
            block = getattr(self, f'b{res}')
            x, img = block(x, img, **block_kwargs)

        cmap_cam = None
        if self.c_dim > 0:
            if self.disc_c_noise > 0:
                cam += torch.randn_like(cam) * cam.std(0) * self.disc_c_noise
            cmap_cam = self.mapping_cam(None, cam)
        x_cam = self.b4_cam(x, img, cmap_cam)

        cmap_hair = None
        if self.c_dim > 0:
            if self.disc_c_noise > 0:
                hair_color += torch.randn_like(hair_color) * hair_color.std(0) * self.disc_c_noise
            cmap_hair = self.mapping_hair(None, hair_color)
        x_hair = self.b4_hair(x, img, cmap_hair) * hair_color.abs().sum(-1, keepdims=True) / 3 # remove outputs where no label is available
        x_hair *= hair_mul

        cmap_skin_color = None
        if self.c_dim > 0:
            if self.disc_c_noise > 0:
                skin_color += torch.randn_like(skin_color) * skin_color.std(0) * self.disc_c_noise
            cmap_skin_color = self.mapping_skin(None, skin_color)
        x_skin_color = self.b4_skin(x, img, cmap_skin_color) * skin_color.abs().sum(-1, keepdims=True) / 3 # remove outputs where no label is available
        x_skin_color *= skin_mul

        cmap_cloth_color = None
        if self.c_dim > 0:
            if self.disc_c_noise > 0:
                cloth_color += torch.randn_like(cloth_color) * cloth_color.std(0) * self.disc_c_noise
            cmap_cloth_color = self.mapping_cloth(None, cloth_color)
        x_cloth = self.b4_cloth(x, img, cmap_cloth_color) * cloth_color.abs().sum(-1, keepdims=True) / 3 # remove outputs where no label is available
        x_cloth = x_cloth * cloth_mul

        x_glasses = self.b4_glasses(x) * has_glasses * glasses_mul

        x_combined = (x_cam * self.cam_loss_weight + x_skin_color + x_glasses + x_hair + x_cloth) / (4 + self.cam_loss_weight)

        return_dict = {
            "cam": x_cam,
            "skin_color": x_skin_color,
            "glasses": x_glasses,
            "hair": x_hair,
            "cloth": x_cloth,
        }

        if self.use_bg_gen:
            bg_color = c[:, 27+self.color_hist_bins*3:27+self.color_hist_bins*4]
            cmap_bg_color = None
            if self.c_dim > 0:
                if self.disc_c_noise > 0:
                    bg_color += torch.randn_like(bg_color) * bg_color.std(0) * self.disc_c_noise
                cmap_bg_color = self.mapping_bg(None, bg_color)
            x_bg = self.b4_bg(x, img, cmap_bg_color) * bg_color.abs().sum(-1, keepdims=True) / 3  # remove outputs where no label is available
            x_combined += x_bg
            return_dict["x_bg"] = x_bg

        return_dict["combined"] = x_combined
        return return_dict

    def extra_repr(self):
        return f'c_dim={self.c_dim:d}, img_resolution={self.img_resolution:d}, img_channels={self.img_channels:d}'

