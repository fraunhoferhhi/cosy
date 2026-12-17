import os
import pickle

import click
import torch
from tqdm import tqdm

from dnnlib import EasyDict
from inference_helper import Logger, MappingOperations, save_ply


class ViewpointGrid:
    def __init__(self, settings):
        self.settings = settings
        self.logger = Logger(settings.save_dir)
        with open(settings.pkl, "rb") as input_file:
            self.generator = pickle.load(input_file)["G_ema"].to(settings.device).eval()
        self.mapper = MappingOperations(self.generator, settings)

        z = self.mapper.get_random_z(settings.num_ids, seed=settings.seed)
        color_conditioning = self.mapper.get_color_conditioning(settings.num_ids, seed=settings.seed)
        frontal_cam = self.mapper.get_cam(yaw=0.5, pitch=0.5, num=settings.num_ids)
        c = self.mapper.build_c(frontal_cam, color_conditioning)
        self.color_conditioning = color_conditioning
        with torch.no_grad():
            self.ws_dict = self.mapper.map_to_w(z, c)

    def save_images(self):
        rows = []
        for yaw, pitch in tqdm(self.settings.head_angles, desc="Generating images"):
            cam = self.mapper.get_cam(yaw, pitch, num=self.settings.num_ids)
            c = self.mapper.build_c(cam, self.color_conditioning)
            with torch.no_grad():
                image = self.generator.synthesis(self.ws_dict, c, random_bg=False)["image"]
            rows.append(torch.cat(image.split(1), dim=3))
        grid = torch.cat(rows, dim=2)
        self.logger.save_image(grid, f"grid_seed_{self.settings.seed}")

    def save_plys(self):
        empty_cam = torch.zeros(self.settings.num_ids, self.generator.c_dim, device=self.settings.device)
        with torch.no_grad():
            gaussian_params = self.generator.synthesis(self.ws_dict, empty_cam, render_output=False)["gaussian_params"]
        for i in tqdm(range(self.settings.num_ids), desc="Generating ply"):
            gs_scene = EasyDict(gaussian_params[i])
            save_ply(gs_scene, os.path.join(self.logger.save_path, f"out_seed_{self.settings.seed}_index_{i}.ply"))


@click.command()
@click.option("--pkl", type=str, required=True, help="path to network pkl")
@click.option("--device", type=str, default="cuda", help="inference device: cpu or cuda")
@click.option("--truncation_psi", type=float, default=1.0, help="tradeoff between quality (<1) and variety (1); some older checkpoints only support 1.0")
@click.option("--num_ids", type=int, default=4, help="number of identities to generate (columns in the grid)")
@click.option("--radius", type=float, default=2.7, help="radius of the camera")
@click.option("--seed", type=int, default=42)
@click.option("--save_dir", type=str, default="./results")
def main(**kwargs):
    opts = EasyDict(kwargs)
    # Angles are given as (yaw, pitch) in [0, 1], where (0.5, 0.5) is a frontal view,
    # (0.0, 0.5) is 90 degrees to the left and (1.0, 0.5) is 90 degrees to the right.
    opts.head_angles = [
        (0.8, 0.5),
        (0.7, 0.5),
        (0.6, 0.5),
        (0.5, 0.5),
        (0.4, 0.5),
        (0.3, 0.5),
        (0.2, 0.5),
    ]
    sampler = ViewpointGrid(opts)
    sampler.save_images()
    sampler.save_plys()


if __name__ == "__main__":
    main()
