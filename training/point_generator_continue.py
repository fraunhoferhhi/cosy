import torch
import torch.nn as nn
import numpy as np

from dnnlib import EasyDict
from training.gaussian3d_splatting.renderer import inverse_sigmoid
from training.networks_stylegan2 import FullyConnectedLayer, ModulatedFullyConnectedLayer
from training.point_generator import PointUpsample_subpixel, GaussianScene, get_scaled_directional_vector_from_quaternion
from training.transformer_inter import Transformer
from torch_utils import persistence



@persistence.persistent_class
class PointGeneratorContinue(nn.Module):
    def __init__(
        self,
        w_dim,  # Intermediate latent (W) dimensionality.
        color_cond_dim=0,
        shape_cond_dim=0,
        n_transformer=6,
        num_first_layers=1,
        num_init_points=512,
        options={},
    ):
        super().__init__()

        self.color_cond_dim = color_cond_dim
        self.use_color_cond = color_cond_dim > 0
        self.shape_cond_dim = shape_cond_dim
        self.use_shape_cond = shape_cond_dim > 0

        self.n_transformer = n_transformer
        self.upsample_ratio =       [1, 4, 4,  4,  2,   2,   2,   2]
        self.upsample_ratio_accum = [1, 4, 16, 64, 128, 256, 512, 1024]
        self.n_points_total = 0
        for i in range(self.n_transformer):
            self.n_points_total += num_init_points * self.upsample_ratio_accum[i]

        def get_features(layer):
            if layer == 7:
                return 8
            return max(16, 512 // 2 ** layer)

        _out_keys = EasyDict(
            xyz=        EasyDict(out_dim=3, weight_init=1.0, lr_mult=1.0, bias_init=0.0),
            scale=      EasyDict(out_dim=3, weight_init=0.1, lr_mult=1.0, bias_init=-1.0),
            rotation=   EasyDict(out_dim=4, weight_init=0.1, lr_mult=1.0, bias_init=0.0),
            color=      EasyDict(out_dim=3, weight_init=1.0, lr_mult=1.0, bias_init=0.0),
            opacity=    EasyDict(out_dim=1, weight_init=1.0, lr_mult=1.0, bias_init=0.0),
        )

        self.transformer = Transformer(width=512, layers=self.n_transformer, w_dim=w_dim, num_first_layers=num_first_layers)
        self.num_ws = self.transformer.num_ws

        self.upsample_layers = nn.ModuleList([
            PointUpsample_subpixel(
                in_features=512,
                out_features=get_features(i),
                upsample_ratio=self.upsample_ratio_accum[i]
            ) for i in range(self.n_transformer)
        ])

        self.anchors = nn.ModuleDict()
        self.gaussians = nn.ModuleDict()

        self._out_keys = _out_keys
        for k in _out_keys.keys():
            self.anchors[k] = nn.ModuleList([])
            self.gaussians[k] = nn.ModuleList([])


        for k in _out_keys.keys():
            for i in range(self.n_transformer):
                if self.use_color_cond and k == "color":
                    self.anchors[k].append(ModulatedFullyConnectedLayer(
                        w_dim=self.color_cond_dim,
                        in_features=get_features(i),
                        out_features=_out_keys[k].out_dim,
                        lr_multiplier=_out_keys[k].lr_mult,
                        activation="linear",
                        weight_init=_out_keys[k].weight_init,
                        bias_init=_out_keys[k].bias_init,
                    ))
                    self.gaussians[k].append(ModulatedFullyConnectedLayer(
                        w_dim=self.color_cond_dim,
                        in_features=get_features(i),
                        out_features=_out_keys[k].out_dim,
                        lr_multiplier=_out_keys[k].lr_mult,
                        activation="linear",
                        weight_init=_out_keys[k].weight_init,
                        bias_init=_out_keys[k].bias_init,
                    ))
                elif self.use_shape_cond and k == "xyz": # or self.use_shape_cond and k == "scale" # todo test this
                    self.anchors[k].append(ModulatedFullyConnectedLayer(
                        w_dim=self.shape_cond_dim,
                        in_features=get_features(i),
                        out_features=_out_keys[k].out_dim,
                        lr_multiplier=_out_keys[k].lr_mult,
                        activation="linear",
                        weight_init=_out_keys[k].weight_init,
                        bias_init=_out_keys[k].bias_init,
                    ))
                    self.gaussians[k].append(ModulatedFullyConnectedLayer(
                        w_dim=self.shape_cond_dim,
                        in_features=get_features(i),
                        out_features=_out_keys[k].out_dim,
                        lr_multiplier=_out_keys[k].lr_mult,
                        activation="linear",
                        weight_init=_out_keys[k].weight_init,
                        bias_init=_out_keys[k].bias_init,
                    ))
                else:
                    self.anchors[k].append(FullyConnectedLayer(
                        in_features=get_features(i),
                        out_features=_out_keys[k].out_dim,
                        lr_multiplier=_out_keys[k].lr_mult,
                        activation="linear",
                        weight_init=_out_keys[k].weight_init,
                        bias_init=_out_keys[k].bias_init,
                    ))
                    self.gaussians[k].append(FullyConnectedLayer(
                        in_features=get_features(i),
                        out_features=_out_keys[k].out_dim,
                        lr_multiplier=_out_keys[k].lr_mult,
                        activation="linear",
                        weight_init=_out_keys[k].weight_init,
                        bias_init=_out_keys[k].bias_init,
                    ))

        self.register_buffer("scale_init", torch.ones([3]) * options["scale_init"])
        self.register_buffer("scale_threshold", torch.ones([3]) * options["scale_threshold"])
        self.register_buffer("rotation_init", torch.tensor([1, 0, 0, 0]))
        self.register_buffer("color_init", torch.tensor(torch.zeros([3])))
        self.register_buffer("opacity_init", inverse_sigmoid(0.1 * torch.ones([1])))

        min_scale = np.exp(options["scale_end"])
        self.percent_dense = min_scale  # if scale is less than min_scale, do not apply split
        num_upsample = np.log2(options["res_end"] * 2) - np.log2(4)
        self.split_ratio = np.exp((options["scale_init"] - np.log(min_scale)) / (num_upsample - 1))
        self.scale_layer_offset = 3 / self.n_transformer # gaussian scales should be between -4 and -7

    def forward(self, x, ws, color_cond=None, shape_cond=None):
        B, num_points, C = x.shape
        prev_anchors = EasyDict(
            xyz=0,
            scale=torch.tensor(-5., device=x.device),
            rotation=self.rotation_init,
            color=self.color_init,
            opacity=self.opacity_init,
        )

        output_gaussians = GaussianScene(device=x.device, batch_size=B)
        output_anchors = GaussianScene(device=x.device, batch_size=B)
        transformer_out = self.transformer(x, ws)

        features = []
        for i in range(self.n_transformer):
            is_last_layer = i == self.n_transformer - 1
            is_first_layer = i == 0

            # create features (512 points, 512 channels)
            current_features = transformer_out[i]
            upsampled_features = self.upsample_layers[i](current_features)
            features.append(upsampled_features)

            # upsample anchors
            if not is_first_layer: # not for the first layer since it has not prior anchors
                for key in prev_anchors.keys():
                    prev_anchors[key] = prev_anchors[key].repeat_interleave(self.upsample_ratio[i], dim=1)

            # generate anchors from features
            if not is_last_layer:
                current_anchors = EasyDict(**{k: self.anchors[k][i](upsampled_features) for k in ["scale", "rotation", "opacity"]})
                if self.use_color_cond:
                    current_anchors["color"] = self.anchors["color"][i](upsampled_features, w=color_cond)
                else:
                    current_anchors["color"] = self.anchors["color"][i](upsampled_features)
                if self.use_shape_cond:
                    current_anchors["xyz"] = self.anchors["xyz"][i](upsampled_features, w=shape_cond)
                else:
                    current_anchors["xyz"] = self.anchors["xyz"][i](upsampled_features)
                current_anchors = self.postprocessing_block(current_anchors, prev_anchors, is_first_anchor=is_first_layer)
                output_anchors.concat(current_anchors)
                # use current anchors in the first layer as the previous anchors
                if is_first_layer:
                    prev_anchors = current_anchors

            # generate gaussians
            current_gaussians = EasyDict(**{k: self.gaussians[k][i](upsampled_features) for k in ["scale", "rotation", "opacity"]})
            if self.use_color_cond:
                current_gaussians["color"] = self.gaussians["color"][i](upsampled_features, w=color_cond)
            else:
                current_gaussians["color"] = self.gaussians["color"][i](upsampled_features)
            if self.use_shape_cond:
                current_gaussians["xyz"] = self.gaussians["xyz"][i](upsampled_features, w=shape_cond)
            else:
                current_gaussians["xyz"] = self.gaussians["xyz"][i](upsampled_features)
            new_gaussian = self.postprocessing_block(current_gaussians, prev_anchors)

            # update previous anchors with current anchors
            if not is_last_layer:
                prev_anchors = current_anchors
            output_gaussians.concat(new_gaussian)

        output_gaussians.to_tensor()
        output_anchors.to_tensor()

        # Output phase
        B, num_points, _ = output_gaussians.xyz.shape
        output_gaussians.xyz = output_gaussians.xyz.view(B, num_points, -1)
        output_gaussians.scale = output_gaussians.scale.view(B, num_points, -1)
        output_gaussians.rotation = output_gaussians.rotation.view(B, num_points, -1)
        output_gaussians.color = output_gaussians.color.view(B, num_points, -1)
        output_gaussians.opacity = output_gaussians.opacity.view(B, num_points, -1)

        output_gaussians.xyz = torch.clamp(output_gaussians.xyz, -0.5, 0.5)

        return EasyDict(
            xyz=output_gaussians.xyz,
            scale=output_gaussians.scale,
            rotation=output_gaussians.rotation,
            color=output_gaussians.color,
            opacity=output_gaussians.opacity,
            anchors=output_anchors.xyz,
            features=features
        )

    def postprocessing_block(self, gaussian: EasyDict, prev_anchor: EasyDict, is_first_anchor=False):
        rotation_new = gaussian.rotation + prev_anchor.rotation
        color_new = gaussian.color + prev_anchor.color
        opacity_new = gaussian.opacity + prev_anchor.opacity # todo:revert

        if is_first_anchor:
            xyz_new = gaussian.xyz * 0.2
            scale_new = prev_anchor.scale + gaussian.scale
            scale_new = -torch.nn.functional.softplus(-(scale_new  - self.scale_threshold)) + self.scale_threshold
            # scale_new = prev_anchor.scale - torch.nn.functional.softplus(-gaussian.scale)
        else:
            xyz_new = torch.tanh(gaussian.xyz)
            R_anchor = get_scaled_directional_vector_from_quaternion(prev_anchor.rotation, prev_anchor.scale)  # [B, num_points * N, 3, 3]
            xyz_new = (R_anchor @ xyz_new.unsqueeze(-1)).squeeze(-1) + prev_anchor.xyz  # [B, num_points * N, 3]

            scale_split = torch.log(torch.exp(prev_anchor.scale) / self.split_ratio)
            scale_split = torch.clamp(scale_split, -1e2, 0) # remove -inf
            scale_max = torch.exp(prev_anchor.scale).max(-1, keepdim=True)[0]
            split_idx = torch.where(scale_max > self.percent_dense, 1.0, 0.0)
            scale = prev_anchor.scale * (1.0 - split_idx) + scale_split * split_idx
            scale_new = scale - torch.nn.functional.softplus(-gaussian.scale)

            # scale_new = prev_anchor.scale - torch.nn.functional.softplus(-gaussian.scale) - self.scale_layer_offset

        new_gaussian = EasyDict(
            xyz=xyz_new,
            scale=torch.tanh(scale_new * 0.05) * 20,
            rotation=torch.tanh(rotation_new * 0.05) * 20,
            color=torch.tanh(color_new * 0.05) * 20,
            opacity=torch.tanh(opacity_new * 0.05) * 20
        )
        return new_gaussian

