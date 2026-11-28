import json
from pathlib import Path

import numpy as np
import torch

from src.config import TrainConfig
from src.visualize import save_captioned_grid, save_contact_sheet, save_distribution_chart, save_labeled_grid


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def mean_nearest_neighbor_l2(images: torch.Tensor, limit: int = 256) -> float:
    subset = images[:limit].detach().cpu().float().view(min(limit, images.size(0)), -1)
    distances = torch.cdist(subset, subset, p=2)
    distances.fill_diagonal_(float("inf"))
    return float(distances.min(dim=1).values.mean())


def sample_real_images(dataset, count: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator()
    generator.manual_seed(seed)
    index = torch.randperm(len(dataset), generator=generator)[:count]
    images = torch.stack([dataset[int(i)][0] for i in index])
    labels = torch.tensor([int(dataset[int(i)][1]) for i in index])
    return images, labels


def predict_labels(classifier, images: torch.Tensor, device, batch_size: int) -> torch.Tensor:
    classifier.eval()
    guesses = []
    with torch.no_grad():
        for start in range(0, images.size(0), batch_size):
            batch = images[start : start + batch_size].to(device)
            guesses.append(classifier(batch).argmax(dim=1).cpu())
    return torch.cat(guesses, dim=0)


def generate_images(generator, count: int, latent_dim: int, device, batch_size: int) -> torch.Tensor:
    generator.eval()
    chunks = []
    remaining = count
    with torch.no_grad():
        while remaining > 0:
            current = min(batch_size, remaining)
            noise = torch.randn(current, latent_dim, device=device)
            chunks.append(generator(noise).cpu())
            remaining -= current
    return torch.cat(chunks, dim=0)


def save_real_reference(images: torch.Tensor, labels: torch.Tensor, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    grid = images[:64]
    grid_labels = labels[:64]
    save_labeled_grid(
        grid,
        output_dir / "real_mnist_grid_64.png",
        nrow=8,
        title="Real MNIST training images (64-image reference)",
    )
    save_captioned_grid(
        grid,
        grid_labels,
        output_dir / "real_mnist_grid_64_true_labels.png",
        title="Real MNIST training images with ground-truth labels",
        footer="Titles are MNIST ground-truth labels for these real images.",
        caption_prefix="",
    )


def evaluate_generator(
    generator,
    classifier,
    device,
    cfg: TrainConfig,
    output_dir: Path,
    run_name: str,
    real_train_counts: torch.Tensor,
    final_fixed_images: torch.Tensor,
    real_nn_distance: float,
) -> dict:
    images = generate_images(generator, cfg.n_eval_images, cfg.latent_dim, device, cfg.batch_size)
    estimates = predict_labels(classifier, images, device, cfg.batch_size)
    fixed_estimates = predict_labels(classifier, final_fixed_images, device, cfg.batch_size)

    counts = torch.bincount(estimates, minlength=10).cpu()
    real_counts = real_train_counts.float()
    gen_freq = (counts.float() / counts.sum()).tolist()
    real_freq = (real_counts / real_counts.sum()).tolist()
    total_variation = 0.5 * float(torch.abs(torch.tensor(gen_freq) - torch.tensor(real_freq)).sum())
    missing = [digit for digit, count in enumerate(counts.tolist()) if count == 0]
    most = int(torch.argmax(counts))
    least = int(torch.argmin(counts))

    warning = (
        "Generated-sample labels and class frequencies are approximate estimates "
        "from a classifier trained only on the real MNIST training split. "
        "They are not ground truth."
    )
    np.savez_compressed(
        output_dir / "generated_1000.npz",
        images=images.numpy().astype(np.float32),
        estimated_labels=estimates.numpy().astype(np.int64),
        note=np.array(warning),
    )
    save_contact_sheet(
        images,
        output_dir / "contact_sheet_1000.png",
        title=f"{run_name}: 1,000 final generated images",
    )
    save_distribution_chart(
        real_freq,
        gen_freq,
        output_dir / "class_distribution.png",
        title=f"{run_name}: real training digits vs estimated generated digits",
    )
    save_captioned_grid(
        final_fixed_images,
        fixed_estimates,
        output_dir / "final_grid_64_estimated_labels.png",
        title=f"{run_name}: fixed-noise grid with approximate classifier labels",
        footer="Titles are approximate classifier estimates, not ground truth.",
        caption_prefix="est. ",
    )

    gen_nn = mean_nearest_neighbor_l2(images)
    metrics = {
        "run_name": run_name,
        "n_generated": int(images.size(0)),
        "estimated_class_counts": [int(value) for value in counts.tolist()],
        "estimated_class_frequency": gen_freq,
        "real_train_frequency": real_freq,
        "real_train_counts": [int(value) for value in real_train_counts.tolist()],
        "total_variation_vs_real_train": total_variation,
        "missing_estimated_digits": missing,
        "n_distinct_estimated_digits": int((counts > 0).sum()),
        "most_common_estimated_digit": most,
        "most_common_estimated_count": int(counts[most]),
        "least_common_estimated_digit": least,
        "least_common_estimated_count": int(counts[least]),
        "generated_mean_nearest_neighbor_l2_256": gen_nn,
        "real_mean_nearest_neighbor_l2_256": real_nn_distance,
        "nearest_neighbor_subset_size": 256,
        "label_warning": warning,
        "fixed_grid_estimated_counts": [
            int(value) for value in torch.bincount(fixed_estimates, minlength=10).tolist()
        ],
    }
    _write_json(output_dir / "metrics.json", metrics)
    return {
        "metrics": metrics,
        "generated_preview": images[:8],
    }
