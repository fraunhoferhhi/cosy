from training.gen_configs.base_config import GenConfig

class Config:
    def __init__(self):
        self.face_gen = GenConfig(
            num_transformer_layers=6,
            num_first_layers=6,
            num_init_points=300,
            knn_loss=1.0,
            center_loss=0.5,
        )

        self.hair_gen = GenConfig(
            num_transformer_layers=6,
            num_first_layers=5,
            num_init_points=150,
            knn_loss=1.0,
            center_loss=1.0,
        )

        self.glasses_gen = GenConfig(
            num_transformer_layers=4,
            num_first_layers=3,
            num_init_points=150,
            knn_loss=1.0,
            center_loss=0.9,
        )

        self.rest_gen = GenConfig(
            num_transformer_layers=6,
            num_first_layers=5,
            num_init_points=150,
            knn_loss=1.0,
            center_loss=0.7,
        )

        self.bg_gen = GenConfig(
            num_transformer_layers=4,
            num_first_layers=3,
            num_init_points=150,
            knn_loss=0.5,
            center_loss=0.5,
        )