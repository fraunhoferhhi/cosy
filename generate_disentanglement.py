import pickle
import random

import click
import torch
from tqdm import tqdm

from dnnlib import EasyDict
from inference_helper import Logger, MappingOperations

REGIONS = ["hair", "skin", "cloth"]


class DisentanglementGrid:
    """
    One row per identity. Within a row, only the sparse color conditioning of a single
    sub-generator (hair, skin or cloth) is varied across columns; the identity latent, camera
    and the remaining two regions' conditioning are kept fixed. Since each region is synthesized
    by its own independent sub-generator, only that region changes across the row.
    """

    def __init__(self, settings):
        self.settings = settings
        self.logger = Logger(settings.save_dir)
        with open(settings.pkl, "rb") as input_file:
            self.generator = pickle.load(input_file)["G_ema"].to(settings.device).eval()
        self.mapper = MappingOperations(self.generator, settings)

    def _base_colors(self, seed):
        sample = random.Random(seed).choice(self.mapper.color_samples)
        return {
            region: torch.tensor([sample[region]], dtype=torch.float32, device=self.settings.device)
            for region in REGIONS
        }

    def _region_variations(self, region, num, seed):
        # Smoothly interpolate between two real color-histogram samples instead of jumping
        # between unrelated ones, so only the target region's appearance glides, without
        # occasional out-of-distribution combinations that can leak into other regions.
        rng = random.Random(seed)
        start, end = rng.sample(self.mapper.color_samples, 2)
        start = torch.tensor(start[region], dtype=torch.float32, device=self.settings.device)
        end = torch.tensor(end[region], dtype=torch.float32, device=self.settings.device)
        weights = torch.linspace(0, 1, num, device=self.settings.device).unsqueeze(-1)
        return start.lerp(end, weights)

    def run(self):
        num_cols = self.settings.num_variations
        rows = []
        for row in range(self.settings.num_ids):
            region = REGIONS[row % len(REGIONS)]
            row_seed = self.settings.seed + row

            z = self.mapper.get_random_z(1, seed=row_seed).repeat(num_cols, 1)
            colors = {k: v.repeat(num_cols, 1) for k, v in self._base_colors(row_seed).items()}
            colors[region] = self._region_variations(region, num_cols, seed=1000 * row_seed + 7)
            color_conditioning = torch.cat([colors["hair"], colors["skin"], colors["cloth"]], dim=-1)

            cam = self.mapper.get_cam(yaw=0.5, pitch=0.5, num=num_cols)
            c = self.mapper.build_c(cam, color_conditioning)

            with torch.no_grad():
                ws_dict = self.mapper.map_to_w(z, c)
                image = self.generator.synthesis(ws_dict, c, random_bg=False)["image"]
            rows.append(torch.cat(image.split(1), dim=3))
            tqdm.write(f"row {row}: identity seed={row_seed}, varying '{region}' across {num_cols} columns")

        grid = torch.cat(rows, dim=2)
        self.logger.save_image(grid, f"disentanglement_seed_{self.settings.seed}")


@click.command()
@click.option("--pkl", type=str, required=True, help="path to network pkl")
@click.option("--device", type=str, default="cuda", help="inference device: cpu or cuda")
@click.option("--truncation_psi", type=float, default=1.0, help="tradeoff between quality (<1) and variety (1); some older checkpoints only support 1.0")
@click.option("--num_ids", type=int, default=6, help="number of identities to generate (rows); the varied sub-generator cycles through hair/skin/cloth per row")
@click.option("--num_variations", type=int, default=6, help="number of color-conditioning variations per row (columns)")
@click.option("--radius", type=float, default=2.7, help="radius of the camera")
@click.option("--seed", type=int, default=42)
@click.option("--save_dir", type=str, default="./results")
def main(**kwargs):
    opts = EasyDict(kwargs)
    DisentanglementGrid(opts).run()


if __name__ == "__main__":
    main()
