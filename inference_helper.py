import json
import os
import random

import cv2
import numpy as np
import torch
from plyfile import PlyData, PlyElement

from camera_utils import LookAtPoseSampler


### Latents, conditioning and cameras

class MappingOperations:
    """
    Builds the generator's inputs:
    - z (latent): 3 concatenated 512-dim Gaussian blocks for the overall identity,
      the per-part context mixing and the shared face/hair/glasses/rest shape.
    - c (conditioning): camera pose + intrinsics, a few binary flags and the
      per-part RGB color-histogram conditioning the model was trained with.
    """

    def __init__(self, generator, settings):
        self.generator = generator
        self.settings = settings
        self.color_hist_bins = (generator.c_dim - 27) // 3
        self.color_samples = self._load_color_samples()

    def _load_color_samples(self):
        here = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(here, f"color_hist_samples_{self.color_hist_bins}.json")
        if not os.path.isfile(path):
            raise ValueError(
                f"The loaded generator expects {self.color_hist_bins} color-histogram bins per part, "
                f"but no bundled sample file was found at {path}. "
                "Only models trained with --color_hist_bins=15 or --color_hist_bins=30 are supported "
                "by the bundled conditioning samples."
            )
        with open(path, "r") as f:
            data = json.load(f)
        return data["samples"]

    def get_random_z(self, num, seed=42):
        z = np.random.RandomState(seed).randn(num, self.generator.z_dim)
        return torch.from_numpy(z).float().to(self.settings.device)

    def map_to_w(self, z, c):
        try:
            return self.generator.mapping(z, c, truncation_psi=self.settings.truncation_psi)
        except AssertionError as e:
            raise RuntimeError(
                "Generator mapping failed while applying truncation_psi != 1. Some checkpoints embed an "
                "older version of CGSGenerator.mapping() where the shape sub-network does not track a "
                "running average and does not support truncation. Re-run with --truncation_psi=1 (no "
                "truncation) if this happens."
            ) from e

    def get_color_conditioning(self, num, seed=42):
        rng = random.Random(seed)
        chosen = [rng.choice(self.color_samples) for _ in range(num)]
        hair = torch.tensor([s["hair"] for s in chosen], dtype=torch.float32)
        skin = torch.tensor([s["skin"] for s in chosen], dtype=torch.float32)
        cloth = torch.tensor([s["cloth"] for s in chosen], dtype=torch.float32)
        return torch.cat([hair, skin, cloth], dim=-1).to(self.settings.device)

    def get_cam(self, yaw, pitch, num=1, stdev=0.0, radius=None):
        radius = radius if radius is not None else self.settings.radius
        focal_length = 4.2647
        intrinsics = torch.tensor([[focal_length, 0, 0.5], [0, focal_length, 0.5], [0, 0, 1]], device=self.settings.device)
        intrinsics = intrinsics.reshape(-1, 9).repeat(num, 1)
        camera_lookat_point = torch.tensor([0, 0, 0], device=self.settings.device, dtype=torch.float32)
        cam2world_pose = LookAtPoseSampler.sample(
            3.14 * yaw,
            3.14 * pitch,
            camera_lookat_point,
            horizontal_stddev=stdev,
            vertical_stddev=stdev,
            batch_size=num,
            radius=radius,
            device=self.settings.device,
        )
        return torch.cat([cam2world_pose.reshape(-1, 16), intrinsics], dim=1)

    def build_c(self, cam, color_conditioning, has_glasses=1.0):
        num = cam.shape[0]
        only_show = torch.zeros(num, 1, device=self.settings.device)
        glasses = torch.full((num, 1), has_glasses, device=self.settings.device)
        return torch.cat([cam, only_show, glasses, color_conditioning], dim=-1)


### Save .ply point clouds

def save_ply(gs, path):
    xyz = gs._xyz.detach().cpu().numpy()
    normals = np.zeros_like(xyz)
    f_dc = gs._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
    if gs._features_rest.shape[0] == 0:
        f_rest = torch.zeros((gs._features_dc.shape[0], 3, (3 + 1) ** 2)).float().to(gs._features_dc.device)[:, :, 1:]
        f_rest = f_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
    else:
        f_rest = gs._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()

    opacities = gs._opacity.detach().cpu().numpy()
    scale = gs._scaling.detach().cpu().numpy()
    rotation = gs._rotation.detach().cpu().numpy()

    dtype_full = [(attribute, "f4") for attribute in construct_list_of_attributes(gs)]

    elements = np.empty(xyz.shape[0], dtype=dtype_full)
    attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
    elements[:] = list(map(tuple, attributes))
    el = PlyElement.describe(elements, "vertex")
    PlyData([el]).write(path)


def construct_list_of_attributes(gs):
    l = ["x", "y", "z", "nx", "ny", "nz"]
    for i in range(gs._features_dc.shape[1] * gs._features_dc.shape[2]):
        l.append("f_dc_{}".format(i))
    for i in range(gs._features_rest.shape[1] * gs._features_rest.shape[2]):
        l.append("f_rest_{}".format(i))
    l.append("opacity")
    for i in range(gs._scaling.shape[1]):
        l.append("scale_{}".format(i))
    for i in range(gs._rotation.shape[1]):
        l.append("rot_{}".format(i))
    return l


### Logging results

def tensor_to_image(tensor, normalize=True):
    image = tensor.detach().cpu().numpy().squeeze()
    if normalize:
        image = 255 * ((image + 1) / 2)
        image = image.clip(0, 255).astype(np.uint8)
    if len(image.shape) == 3:
        image = image.transpose(1, 2, 0)
    return image


class Logger:
    def __init__(self, save_path):
        os.makedirs(save_path, exist_ok=True)
        self.save_path = save_path

    def save_image(self, image, image_name):
        image = tensor_to_image(image)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        cv2.imwrite(f"{self.save_path}/{image_name}.jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
