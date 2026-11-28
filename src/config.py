from dataclasses import asdict, dataclass


@dataclass
class TrainConfig:
    seed: int = 42
    latent_dim: int = 100
    batch_size: int = 128
    epochs: int = 20
    learning_rate: float = 0.0002
    beta1: float = 0.5
    beta2: float = 0.999
    real_label: float = 1.0
    fake_label: float = 0.0
    generator_target: float = 1.0
    data_root: str = "data"
    n_eval_images: int = 1000
    n_fixed_samples: int = 64
    n_progress_shown: int = 8
    classifier_epochs: int = 4
    classifier_lr: float = 1e-3
    selected_digit: int = 7
    n_cgan_examples: int = 10
    smooth_window: int = 50

    def milestone_epochs(self) -> list[int]:
        wanted = [1, 5, 10, 15, self.epochs]
        return [epoch for epoch in wanted if 1 <= epoch <= self.epochs]

    def to_dict(self) -> dict:
        return asdict(self)
