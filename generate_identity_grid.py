import pickle
import random

import click
import numpy as np
import torch
from tqdm import tqdm

from camera_utils import focal2fov
from dnnlib import EasyDict
from inference_helper import Logger, MappingOperations
from training.gaussian3d_splatting.custom_cam import CustomCam

# Rows, in order. Each row holds everything fixed except the one axis it demonstrates, and each
# column (other than the camera row) is an independent random draw, not an interpolation.
#
# The generator composes a head out of 4 independent sub-generators (face, glasses, hair, rest),
# each driven by its own backbone pass (its own "ws_combined", derived from its own z) but sharing
# the same context/shape latents (ws_context, ws_shape) and the same color conditioning. To change
# one part's latent code without entangling the others, we therefore run a *separate* backbone
# pass for that part (new random z -> new ws_combined), keep ws_context/ws_shape/color/all other
# parts' ws_combined fixed at the identity's baseline, extract only that part's 3DGS points
# (`only_show` + `single_image=True`), and concatenate them with the baseline's other 3 parts'
# points into one composite scene. This is the same technique used by the interactive viewer at
# https://github.com/Florian-Barthel/ganviz (see `_component_gaussian_params` /
# `_seeded_head_latent` in its `renderer/gan_renderer.py`).
#
# - camera: sweeps the viewpoint (yaw); same composed scene throughout, nothing else changes.
# - glasses: an independent random z per column, re-run through the backbone to get a fresh
#   ws_combined for the glasses part only; face/hair/rest keep the baseline ws_combined, and
#   ws_context/ws_shape/color are shared, so only the glasses points change.
# - hairstyle: the same, but for the hair part only.
# - hair color / clothes: the shared baseline ws_combined is reused for every part; only the
#   color conditioning passed to the targeted part (hair or cloth/rest) changes per column.
ROW_NAMES = ["camera", "glasses", "hairstyle", "hair color", "clothes"]

# Maps a part name to the `only_show` index disco_generator.py uses internally (1-indexed;
# 0 means "show all"), in the fixed order its synthesis loop iterates (face, glasses, hair, rest).
PART_ONLY_SHOW = {"face": 1, "glasses": 2, "hair": 3, "rest": 4}


class IdentityGrid:
    def __init__(self, settings):
        self.settings = settings
        self.logger = Logger(settings.save_dir)
        with open(settings.pkl, "rb") as input_file:
            self.generator = pickle.load(input_file)["G_ema"].to(settings.device).eval()
        self.mapper = MappingOperations(self.generator, settings)
        self.num_ws = self.generator.combined_mapping.num_ws

    def _random_z_block(self, seed):
        z = np.random.RandomState(seed).randn(1, 512)
        return torch.from_numpy(z).float().to(self.settings.device)

    def _base_colors(self, seed):
        sample = random.Random(seed).choice(self.mapper.color_samples)
        return {
            region: torch.tensor(sample[region], dtype=torch.float32, device=self.settings.device)
            for region in ["hair", "skin", "cloth"]
        }

    def _random_region_samples(self, region, num, seed):
        chosen = [random.Random(s).choice(self.mapper.color_samples) for s in range(seed, seed + num)]
        return torch.tensor([c[region] for c in chosen], dtype=torch.float32, device=self.settings.device)

    def _color_conditioning(self, colors):
        return torch.cat([colors["hair"], colors["skin"], colors["cloth"]], dim=-1).unsqueeze(0)

    def _seeded_backbone_w(self, seed, color_conditioning):
        # One independent backbone pass: a fresh random identity z, mapped through
        # `combined_mapping` with the given color conditioning. `combined_mapping` also requires
        # a shape-context input to build valid conditioning, but since we only keep this call's
        # `ws_combined` (the shared `ws_shape` used for the final render is supplied separately
        # at synthesis time), a fresh throwaway shape draw is enough to get a valid, in-distribution w.
        g = torch.Generator(device=self.settings.device).manual_seed(int(seed))
        z_main = torch.randn([1, 512], device=self.settings.device, generator=g)
        z_shape_dummy = torch.randn([1, 512], device=self.settings.device, generator=g)
        with torch.no_grad():
            shape_out = self.generator.mapping_network_shape(z=z_shape_dummy)
            c = torch.cat([color_conditioning, shape_out], dim=-1)
            w = self.generator.combined_mapping(z=z_main, c=c, truncation_psi=self.settings.truncation_psi)
        return w[:, 0, :] if w.dim() == 3 else w

    def _extract_part(self, part, w, ws_context, ws_shape, color_conditioning, has_glasses):
        ws_dict = {
            "ws_combined": w[:, None, :].repeat(1, self.num_ws, 1),
            "ws_context": ws_context,
            "ws_shape": ws_shape,
        }
        only_show = torch.full((1, 1), float(PART_ONLY_SHOW[part]), device=self.settings.device)
        cam_placeholder = torch.zeros(1, 25, device=self.settings.device)  # unused: render_output=False
        c = torch.cat([cam_placeholder, only_show, has_glasses, color_conditioning], dim=-1)
        with torch.no_grad():
            out = self.generator.synthesis(ws_dict, c, render_output=False, single_image=True)
        return out["gaussian_params"][0]

    def _compose_scene(self, part_params):
        keys = ["_xyz", "_scaling", "_rotation", "_features_dc", "_features_rest", "_opacity"]
        return {key: torch.cat([part_params[p][key] for p in PART_ONLY_SHOW], dim=0) for key in keys}

    def _render_scene(self, gaussian_params, cam):
        cam2world = cam[0, :16].view(4, 4)
        intrinsics = cam[0, 16:25].view(3, 3)
        fovx = focal2fov(intrinsics[0, 0])
        fovy = focal2fov(intrinsics[1, 1])
        resolution = self.generator.resolution
        viewpoint_camera = CustomCam(resolution, resolution, fovy=fovy, fovx=fovx, extr=cam2world, device=self.settings.device)
        bg = torch.ones(3, device=self.settings.device)
        with torch.no_grad():
            image = self.generator.renderer_gaussian3d.render(gaussian_params, viewpoint_camera, bg=bg)["image"]
        return image.unsqueeze(0)

    def render_identity(self, identity_idx):
        num = self.settings.num_cols
        base_seed = self.settings.seed + 1000 * identity_idx

        base_colors = self._base_colors(base_seed + 3)
        color_conditioning = self._color_conditioning(base_colors)

        # Shared across the whole grid: the context/shape latents and the baseline backbone pass
        # (one w, reused for all 4 parts whenever a row doesn't explicitly swap one out).
        z_context = self._random_z_block(base_seed + 1)
        z_shape = self._random_z_block(base_seed + 2)
        with torch.no_grad():
            ws_context = self.generator.context_mapping(z=z_context)
            ws_shape = self.generator.mapping_network_shape(z=z_shape)
        baseline_w = self._seeded_backbone_w(base_seed, color_conditioning)
        full_glasses = torch.ones(1, 1, device=self.settings.device)

        def part(name, w=None, colors=None):
            w = baseline_w if w is None else w
            cc = color_conditioning if colors is None else self._color_conditioning(colors)
            return self._extract_part(name, w, ws_context, ws_shape, cc, full_glasses)

        frontal_cam = self.mapper.get_cam(yaw=0.5, pitch=0.5, num=1)
        rows = []

        # 1. Camera: one composed scene (all 4 parts at baseline), rendered from several yaws.
        baseline_scene = self._compose_scene({name: part(name) for name in PART_ONLY_SHOW})
        yaws = torch.linspace(0.8, 0.2, num)
        images = [self._render_scene(baseline_scene, self.mapper.get_cam(yaw.item(), 0.5, num=1)) for yaw in yaws]
        rows.append(torch.cat(images, dim=3))

        # 2. Glasses: an independent backbone pass per column for the glasses part only; face,
        # hair and rest stay at the baseline pass, so only the glasses points change.
        baseline_parts = {name: part(name) for name in ("face", "hair", "rest")}
        images = []
        for i in range(num):
            w = self._seeded_backbone_w(base_seed + 10 + i, color_conditioning)
            scene = self._compose_scene({**baseline_parts, "glasses": part("glasses", w=w)})
            images.append(self._render_scene(scene, frontal_cam))
        rows.append(torch.cat(images, dim=3))

        # 3. Hairstyle: the same, but swapping the hair part's backbone pass only.
        baseline_parts = {name: part(name) for name in ("face", "glasses", "rest")}
        images = []
        for i in range(num):
            w = self._seeded_backbone_w(base_seed + 100 + i, color_conditioning)
            scene = self._compose_scene({**baseline_parts, "hair": part("hair", w=w)})
            images.append(self._render_scene(scene, frontal_cam))
        rows.append(torch.cat(images, dim=3))

        # 4. Hair color: baseline backbone pass throughout; only the hair color conditioning
        # passed to the hair part changes per column.
        baseline_parts = {name: part(name) for name in ("face", "glasses", "rest")}
        hair_colors = self._random_region_samples("hair", num, base_seed + 200)
        images = []
        for i in range(num):
            colors = dict(base_colors)
            colors["hair"] = hair_colors[i]
            scene = self._compose_scene({**baseline_parts, "hair": part("hair", colors=colors)})
            images.append(self._render_scene(scene, frontal_cam))
        rows.append(torch.cat(images, dim=3))

        # 5. Clothes: baseline backbone pass throughout; only the cloth color conditioning passed
        # to the rest part changes per column.
        baseline_parts = {name: part(name) for name in ("face", "glasses", "hair")}
        cloth_colors = self._random_region_samples("cloth", num, base_seed + 300)
        images = []
        for i in range(num):
            colors = dict(base_colors)
            colors["cloth"] = cloth_colors[i]
            scene = self._compose_scene({**baseline_parts, "rest": part("rest", colors=colors)})
            images.append(self._render_scene(scene, frontal_cam))
        rows.append(torch.cat(images, dim=3))

        return torch.cat(rows, dim=2)

    def run(self):
        for i in tqdm(range(self.settings.num_latents), desc="Identities"):
            block = self.render_identity(i)
            self.logger.save_image(block, f"identity_grid_seed_{self.settings.seed}_id_{i}")
        for i, name in enumerate(ROW_NAMES):
            tqdm.write(f"row {i}: {name}")


@click.command()
@click.option("--pkl", type=str, required=True, help="path to network pkl")
@click.option("--device", type=str, default="cuda", help="inference device: cuda or cpu")
@click.option("--truncation_psi", type=float, default=0.7, help="tradeoff between quality (<1) and variety (1)")
@click.option("--num_latents", type=int, default=4, help="number of identities (N); each gets its own 5-row block")
@click.option("--num_cols", type=int, default=7, help="number of columns per row")
@click.option("--radius", type=float, default=2.7, help="radius of the camera")
@click.option("--seed", type=int, default=0)
@click.option("--save_dir", type=str, default="./results")
def main(**kwargs):
    opts = EasyDict(kwargs)
    IdentityGrid(opts).run()


if __name__ == "__main__":
    main()
