

class GenConfig:
    def __init__(
            self,
            num_transformer_layers,
            num_first_layers,
            num_init_points,
            knn_loss,
            center_loss,
    ):
        self.num_transformer_layers = num_transformer_layers
        self.num_first_layers = num_first_layers
        self.num_init_points = num_init_points
        self.knn_loss = knn_loss
        self.center_loss = center_loss


