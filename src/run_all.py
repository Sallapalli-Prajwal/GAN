import argparse
import json
import platform
from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torchvision

from src.config import TrainConfig
from src.data import get_device, load_mnist
from src.evaluate import (
    evaluate_generator,
    mean_nearest_neighbor_l2,
    sample_real_images,
    save_real_reference,
)
from src.report import write_report
from src.train import run_sanity_check, train_classifier, train_conditional_gan, train_gan
from src.visualize import save_loss_comparison, save_multi_distribution, save_run_comparison


ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def loss_summary(history: dict) -> dict:
    discriminator = history["d_loss_epoch"]
    generator = history["g_loss_epoch"]
    iteration_values = history["d_loss_iter"] + history["g_loss_iter"]
    return {
        "epoch_d_loss": discriminator,
        "epoch_g_loss": generator,
        "epoch_d_real": history["d_real_epoch"],
        "epoch_d_fake": history["d_fake_epoch"],
        "first_epoch_d_loss": discriminator[0],
        "last_epoch_d_loss": discriminator[-1],
        "first_epoch_g_loss": generator[0],
        "last_epoch_g_loss": generator[-1],
        "min_epoch_d_loss": min(discriminator),
        "max_epoch_d_loss": max(discriminator),
        "min_epoch_g_loss": min(generator),
        "max_epoch_g_loss": max(generator),
        "first_epoch_d_real": history["d_real_epoch"][0],
        "last_epoch_d_real": history["d_real_epoch"][-1],
        "first_epoch_d_fake": history["d_fake_epoch"][0],
        "last_epoch_d_fake": history["d_fake_epoch"][-1],
        "min_iter_d_loss": min(history["d_loss_iter"]),
        "max_iter_d_loss": max(history["d_loss_iter"]),
        "min_iter_g_loss": min(history["g_loss_iter"]),
        "max_iter_g_loss": max(history["g_loss_iter"]),
        "n_iterations": len(history["d_loss_iter"]),
        "all_iteration_losses_finite": all(np.isfinite(value) for value in iteration_values),
    }


def environment(device: torch.device) -> dict:
    try:
        import PIL
        pillow_version = PIL.__version__
    except ImportError:
        pillow_version = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "pillow": pillow_version,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
        "torch_num_threads": torch.get_num_threads(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the MNIST GAN baseline, the label-smoothing experiment, and the optional cGAN."
    )
    parser.add_argument("--epochs", type=int, default=20, help="Epochs for every GAN run. Default: 20.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--classifier-epochs", type=int, default=4)
    parser.add_argument("--skip-cgan", action="store_true", help="Skip the optional conditional GAN bonus.")
    parser.add_argument("--sanity-only", action="store_true", help="Run shape and gradient checks, then exit.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 1:
        raise SystemExit("--epochs must be at least 1.")
    if args.batch_size < 2:
        raise SystemExit("--batch-size must be at least 2 so batch-norm has a batch.")

    cfg = TrainConfig(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        classifier_epochs=args.classifier_epochs,
        data_root=str(ROOT / "data"),
    )
    outputs = ROOT / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"Project root: {ROOT}", flush=True)
    print(f"Device: {device}", flush=True)

    sanity = run_sanity_check(device)
    write_json(outputs / "sanity_check.json", sanity)
    print(f"Sanity check passed: {sanity}", flush=True)
    if args.sanity_only:
        return

    env = environment(device)
    write_json(outputs / "environment.json", env)

    classifier_result = train_classifier(cfg, outputs / "classifier")
    train_ds = load_mnist(train=True, data_root=cfg.data_root)
    real_images, real_labels = sample_real_images(train_ds, 256, cfg.seed)
    real_nn = mean_nearest_neighbor_l2(real_images, limit=256)
    evaluation_dir = outputs / "evaluation"
    save_real_reference(real_images, real_labels, evaluation_dir)
    write_json(
        evaluation_dir / "real_reference.json",
        {
            "n_neighbor_images": 256,
            "n_grid_images": 64,
            "mean_nearest_neighbor_l2": real_nn,
            "grid_true_label_counts": [
                int(value) for value in torch.bincount(real_labels[:64], minlength=10).tolist()
            ],
            "note": "Nearest-neighbor distance uses 256 real training images. The grid shows the first 64 of that seeded sample. Labels on the real grid are ground truth.",
        },
    )

    baseline = train_gan(cfg, outputs / "baseline", "Baseline")
    baseline_eval = evaluate_generator(
        baseline["generator"],
        classifier_result["model"],
        baseline["device"],
        cfg,
        outputs / "baseline",
        "Baseline",
        classifier_result["train_counts"],
        baseline["final_fixed_images"],
        real_nn,
    )

    smooth_cfg = replace(cfg, real_label=0.9)
    smoothing = train_gan(smooth_cfg, outputs / "label_smoothing", "Label smoothing")
    smoothing_eval = evaluate_generator(
        smoothing["generator"],
        classifier_result["model"],
        smoothing["device"],
        smooth_cfg,
        outputs / "label_smoothing",
        "Label smoothing",
        classifier_result["train_counts"],
        smoothing["final_fixed_images"],
        real_nn,
    )

    same_noise = bool(torch.equal(baseline["fixed_noise"], smoothing["fixed_noise"]))
    comparison = outputs / "comparison"
    comparison.mkdir(parents=True, exist_ok=True)
    progress_rows = []
    for epoch in cfg.milestone_epochs():
        progress_rows.append((f"Baseline epoch {epoch}", baseline["milestones"][epoch]))
    for epoch in cfg.milestone_epochs():
        progress_rows.append((f"Smoothing epoch {epoch}", smoothing["milestones"][epoch]))
    save_run_comparison(
        progress_rows,
        comparison / "progress_baseline_vs_label_smoothing.png",
        "Baseline vs label smoothing at the required epochs (fixed noise)",
        n_show=cfg.n_progress_shown,
        footer="Each column is the same noise index. Only the discriminator real target differs: 1.0 on baseline rows, 0.9 on smoothing rows.",
    )
    save_run_comparison(
        [
            ("Baseline final", baseline["final_fixed_images"]),
            ("Smoothing final", smoothing["final_fixed_images"]),
        ],
        comparison / "baseline_vs_label_smoothing.png",
        "Final epoch comparison — baseline vs label smoothing",
        n_show=cfg.n_progress_shown,
        footer="Same fixed noise indices. This is the comparison figure for the additional experiment.",
    )
    save_run_comparison(
        [
            ("Real MNIST", real_images[:8]),
            ("Baseline generated", baseline_eval["generated_preview"]),
            ("Smoothing generated", smoothing_eval["generated_preview"]),
        ],
        comparison / "real_vs_generated.png",
        "Real MNIST samples beside random final generated samples",
        n_show=8,
        footer="The real row is a seeded training sample with ground-truth digits. Generated rows are random final fakes, not pairs of the real row.",
    )
    save_loss_comparison(
        {"Baseline": baseline["history"], "Label smoothing": smoothing["history"]},
        comparison / "loss_curves_comparison.png",
    )
    save_multi_distribution(
        [
            ("Real MNIST train", baseline_eval["metrics"]["real_train_frequency"]),
            ("Baseline estimates", baseline_eval["metrics"]["estimated_class_frequency"]),
            ("Smoothing estimates", smoothing_eval["metrics"]["estimated_class_frequency"]),
        ],
        comparison / "class_distribution_comparison.png",
        "Class frequencies: real labels vs approximate generated-label estimates",
    )

    cgan_summary = None
    if not args.skip_cgan:
        cgan = train_conditional_gan(cfg, outputs / "cgan")
        cgan_summary = {
            "elapsed_sec": cgan["elapsed_sec"],
            "selected_digit": cgan["selected_digit"],
            "loss": loss_summary(cgan["history"]),
            "note": "Optional bonus. Architecture differs from the baseline, so it is not the controlled experiment.",
            "files": {
                "digit_examples": rel(outputs / "cgan" / f"digit_{cfg.selected_digit}_ten_examples.png"),
                "progress": rel(outputs / "cgan" / f"digit_{cfg.selected_digit}_progress.png"),
                "all_digits": rel(outputs / "cgan" / "all_digits_grid.png"),
                "loss_epoch": rel(outputs / "cgan" / "loss_curves_epoch.png"),
                "loss_iteration": rel(outputs / "cgan" / "loss_curves_iteration.png"),
            },
        }

    del baseline["generator"]
    del smoothing["generator"]

    summary = {
        "environment": env,
        "sanity_check": sanity,
        "config": cfg.to_dict(),
        "experiment": {
            "name": "one-sided label smoothing",
            "changed_field": "real_label",
            "baseline_real_label": cfg.real_label,
            "experiment_real_label": smooth_cfg.real_label,
            "fake_label_both_runs": cfg.fake_label,
            "generator_target_both_runs": cfg.generator_target,
            "same_seed": True,
            "same_fixed_noise_tensor": same_noise,
            "reason": (
                "One-sided label smoothing (Salimans et al., 2016) lowers the "
                "discriminator's target on real images from 1.0 to 0.9 so it is "
                "penalized for becoming overconfident. Fake targets and the "
                "generator target stay unchanged, so only one training component moves."
            ),
        },
        "classifier": classifier_result["metrics"],
        "real_mean_nearest_neighbor_l2_256": real_nn,
        "baseline": {
            "elapsed_sec": baseline["elapsed_sec"],
            "loss": loss_summary(baseline["history"]),
            "evaluation": baseline_eval["metrics"],
        },
        "label_smoothing": {
            "elapsed_sec": smoothing["elapsed_sec"],
            "loss": loss_summary(smoothing["history"]),
            "evaluation": smoothing_eval["metrics"],
        },
        "cgan": cgan_summary,
        "files": {
            "real_grid": rel(evaluation_dir / "real_mnist_grid_64.png"),
            "real_grid_labels": rel(evaluation_dir / "real_mnist_grid_64_true_labels.png"),
            "baseline_milestone": rel(outputs / "baseline" / "milestone_comparison.png"),
            "baseline_loss_epoch": rel(outputs / "baseline" / "loss_curves_epoch.png"),
            "baseline_loss_iteration": rel(outputs / "baseline" / "loss_curves_iteration.png"),
            "baseline_grid64": rel(outputs / "baseline" / "final_grid_64.png"),
            "baseline_grid64_estimates": rel(outputs / "baseline" / "final_grid_64_estimated_labels.png"),
            "baseline_contact": rel(outputs / "baseline" / "contact_sheet_1000.png"),
            "baseline_distribution": rel(outputs / "baseline" / "class_distribution.png"),
            "smooth_milestone": rel(outputs / "label_smoothing" / "milestone_comparison.png"),
            "smooth_loss_epoch": rel(outputs / "label_smoothing" / "loss_curves_epoch.png"),
            "smooth_loss_iteration": rel(outputs / "label_smoothing" / "loss_curves_iteration.png"),
            "smooth_grid64": rel(outputs / "label_smoothing" / "final_grid_64.png"),
            "smooth_grid64_estimates": rel(outputs / "label_smoothing" / "final_grid_64_estimated_labels.png"),
            "smooth_contact": rel(outputs / "label_smoothing" / "contact_sheet_1000.png"),
            "smooth_distribution": rel(outputs / "label_smoothing" / "class_distribution.png"),
            "comparison_progress": rel(comparison / "progress_baseline_vs_label_smoothing.png"),
            "comparison_final": rel(comparison / "baseline_vs_label_smoothing.png"),
            "comparison_real": rel(comparison / "real_vs_generated.png"),
            "comparison_loss": rel(comparison / "loss_curves_comparison.png"),
            "comparison_distribution": rel(comparison / "class_distribution_comparison.png"),
        },
    }
    write_json(outputs / "summary.json", summary)
    report_path = write_report(summary, ROOT / "report.md", ROOT)
    print(f"Wrote {report_path}", flush=True)
    print("Pipeline finished.", flush=True)


if __name__ == "__main__":
    main()
