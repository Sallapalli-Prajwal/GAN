import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.utils import make_grid


LOSS_CAVEAT = (
    "GAN losses are not classification accuracy. "
    "A lower loss does not by itself mean the images are better."
)


def _hide_axis(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def save_labeled_grid(images: torch.Tensor, path, nrow: int, title: str, subtitle: str | None = None) -> None:
    images = images.detach().cpu()
    count = images.size(0)
    ncols = min(nrow, count)
    nrows = int(np.ceil(count / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.15, nrows * 1.15 + 0.8), squeeze=False)
    for index, ax in enumerate(axes.ravel()):
        _hide_axis(ax)
        if index < count:
            ax.imshow(images[index, 0].numpy(), cmap="gray", vmin=-1, vmax=1)
    fig.suptitle(title, fontsize=12)
    footer = "Gray scale is the generator range [-1, 1] (black = -1, white = 1)."
    if subtitle:
        footer = subtitle + " " + footer
    fig.text(0.5, 0.01, footer, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_contact_sheet(images: torch.Tensor, path, title: str, nrow: int = 25) -> None:
    display = (images.detach().cpu().clamp(-1, 1) + 1.0) / 2.0
    grid = make_grid(display, nrow=nrow, padding=1)
    array = grid.permute(1, 2, 0).numpy()
    fig_w = max(8, nrow * 0.28)
    fig_h = max(6, array.shape[0] / array.shape[1] * fig_w)
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_subplot(1, 1, 1)
    if array.shape[-1] == 1:
        ax.imshow(array[:, :, 0], cmap="gray", vmin=0, vmax=1)
    else:
        ax.imshow(np.clip(array, 0, 1), vmin=0, vmax=1)
    ax.axis("off")
    ax.set_title(title, fontsize=12)
    fig.text(
        0.5,
        0.01,
        "Display scaled from [-1, 1] to [0, 1] for the sheet. Same samples are stored in generated_1000.npz.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_milestone_figure(milestones: dict, path, title: str, n_show: int) -> None:
    epochs = sorted(milestones.keys())
    if not epochs:
        return
    ncols = min(n_show, milestones[epochs[0]].size(0))
    fig, axes = plt.subplots(
        len(epochs), ncols, figsize=(ncols * 1.15, len(epochs) * 1.35 + 0.6), squeeze=False
    )
    for row, epoch in enumerate(epochs):
        images = milestones[epoch]
        for col in range(ncols):
            ax = axes[row, col]
            _hide_axis(ax)
            ax.imshow(images[col, 0].numpy(), cmap="gray", vmin=-1, vmax=1)
            if col == 0:
                ax.set_ylabel(f"Epoch {epoch}", fontsize=9)
    fig.suptitle(title, fontsize=12)
    fig.text(
        0.5,
        0.01,
        "Each column is the same fixed noise vector. Compare down a column to see training progress.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_loss_curves(history: dict, epoch_path, iter_path, run_name: str, smooth_window: int, include_scores: bool = True) -> None:
    epochs = np.arange(1, len(history["d_loss_epoch"]) + 1)
    fig, axes = plt.subplots(1, 2 if include_scores else 1, figsize=(11 if include_scores else 6, 4), squeeze=False)
    axes[0, 0].plot(epochs, history["d_loss_epoch"], label="Discriminator loss")
    axes[0, 0].plot(epochs, history["g_loss_epoch"], label="Generator loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Mean batch loss (real BCE + fake BCE for D)")
    axes[0, 0].set_title(f"{run_name}: loss by epoch")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    if include_scores:
        axes[0, 1].plot(epochs, history["d_real_epoch"], label="Mean D(real)")
        axes[0, 1].plot(epochs, history["d_fake_epoch"], label="Mean D(fake) before D step")
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].set_ylabel("Discriminator probability")
        axes[0, 1].set_ylim(0, 1)
        axes[0, 1].set_title(f"{run_name}: discriminator scores")
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    fig.text(0.5, 0.01, LOSS_CAVEAT, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(epoch_path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    iterations = np.arange(1, len(history["d_loss_iter"]) + 1)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(iterations, history["d_loss_iter"], color="C0", alpha=0.25, label="Discriminator (batch)")
    ax.plot(iterations, history["g_loss_iter"], color="C1", alpha=0.25, label="Generator (batch)")
    window = min(smooth_window, max(1, len(iterations) // 5))
    if len(iterations) >= window:
        kernel = np.ones(window) / window
        smooth_d = np.convolve(history["d_loss_iter"], kernel, mode="valid")
        smooth_g = np.convolve(history["g_loss_iter"], kernel, mode="valid")
        smooth_x = np.arange(window, len(iterations) + 1)
        ax.plot(smooth_x, smooth_d, color="C0", label=f"Discriminator ({window}-batch mean)")
        ax.plot(smooth_x, smooth_g, color="C1", label=f"Generator ({window}-batch mean)")
    ax.set_xlabel("Training iteration (batch)")
    ax.set_ylabel("Batch loss")
    ax.set_title(f"{run_name}: loss by iteration")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.text(0.5, 0.01, LOSS_CAVEAT, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(iter_path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_run_comparison(
    rows: list[tuple[str, torch.Tensor]],
    path,
    title: str,
    n_show: int,
    footer: str,
) -> None:
    ncols = n_show
    fig, axes = plt.subplots(len(rows), ncols, figsize=(ncols * 1.15, len(rows) * 1.35 + 0.7), squeeze=False)
    for row, (label, images) in enumerate(rows):
        images = images.detach().cpu()
        for col in range(ncols):
            ax = axes[row, col]
            _hide_axis(ax)
            ax.imshow(images[col, 0].numpy(), cmap="gray", vmin=-1, vmax=1)
            if col == 0:
                ax.set_ylabel(label, fontsize=8)
    fig.suptitle(title, fontsize=12)
    fig.text(0.5, 0.01, footer, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_loss_comparison(histories: dict[str, dict], path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, history in histories.items():
        epochs = np.arange(1, len(history["d_loss_epoch"]) + 1)
        axes[0].plot(epochs, history["d_loss_epoch"], label=f"{name} D")
        axes[1].plot(epochs, history["g_loss_epoch"], label=f"{name} G")
    axes[0].set_title("Discriminator loss")
    axes[1].set_title("Generator loss")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Mean batch loss")
        ax.legend()
        ax.grid(True, alpha=0.3)
    fig.suptitle("Baseline vs label smoothing (only the real target changed: 1.0 vs 0.9)")
    fig.text(0.5, 0.01, LOSS_CAVEAT, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_distribution_chart(real_freq, gen_freq, path, title: str) -> None:
    digits = np.arange(10)
    width = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(digits - width / 2, real_freq, width, label="Real MNIST training labels")
    ax.bar(digits + width / 2, gen_freq, width, label="Generated images (classifier estimates)")
    ax.set_xticks(digits)
    ax.set_xlabel("Digit")
    ax.set_ylabel("Frequency")
    ax.set_ylim(0, max(0.35, float(np.max(real_freq)), float(np.max(gen_freq)) + 0.05))
    ax.set_title(title)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.text(
        0.5,
        0.01,
        "Generated bars are approximate classifier estimates, not ground truth.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_captioned_grid(
    images: torch.Tensor,
    captions: torch.Tensor,
    path,
    title: str,
    footer: str,
    caption_prefix: str,
) -> None:
    images = images.detach().cpu()
    captions = captions.detach().cpu()
    count = images.size(0)
    ncols = 8
    nrows = int(np.ceil(count / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.2, nrows * 1.35), squeeze=False)
    for index, ax in enumerate(axes.ravel()):
        _hide_axis(ax)
        if index < count:
            ax.imshow(images[index, 0].numpy(), cmap="gray", vmin=-1, vmax=1)
            ax.set_title(f"{caption_prefix}{int(captions[index])}", fontsize=8)
    fig.suptitle(title, fontsize=12)
    fig.text(0.5, 0.01, footer, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_multi_distribution(series: list[tuple[str, list]], path, title: str) -> None:
    digits = np.arange(10)
    width = 0.8 / max(len(series), 1)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for index, (label, freq) in enumerate(series):
        offset = (index - (len(series) - 1) / 2) * width
        ax.bar(digits + offset, freq, width, label=label)
    ax.set_xticks(digits)
    ax.set_xlabel("Digit")
    ax.set_ylabel("Frequency")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.text(
        0.5,
        0.01,
        "Real bars use MNIST labels. Generated bars are approximate classifier estimates, not ground truth.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
