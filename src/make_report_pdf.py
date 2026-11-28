from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ROOT / "outputs" / "summary.json"
PDF_PATH = ROOT / "report.pdf"

DPI = 160
PAGE_W = int(8.5 * DPI)
PAGE_H = int(11 * DPI)
MARGIN_X = int(0.62 * DPI)
MARGIN_TOP = int(0.52 * DPI)
MARGIN_BOTTOM = int(0.48 * DPI)

NAVY = (22, 52, 84)
BODY = (28, 28, 28)
MUTED = (55, 55, 55)
RULE = (186, 196, 206)
ZEBRA = (241, 245, 248)
HEADER_BG = (22, 52, 84)
WHITE = (255, 255, 255)


def font_path(weight: str) -> Path:
    name = {
        "regular": "DejaVuSans.ttf",
        "bold": "DejaVuSans-Bold.ttf",
        "italic": "DejaVuSans-Oblique.ttf",
        "bolditalic": "DejaVuSans-BoldOblique.ttf",
    }[weight]
    path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def load_fonts() -> dict[str, ImageFont.FreeTypeFont]:
    return {
        "title": ImageFont.truetype(str(font_path("bold")), int(15.5 * DPI / 72)),
        "h": ImageFont.truetype(str(font_path("bold")), int(11.5 * DPI / 72)),
        "body": ImageFont.truetype(str(font_path("regular")), int(9.15 * DPI / 72)),
        "bold": ImageFont.truetype(str(font_path("bold")), int(9.15 * DPI / 72)),
        "small": ImageFont.truetype(str(font_path("regular")), int(8.1 * DPI / 72)),
        "caption": ImageFont.truetype(str(font_path("italic")), int(8.0 * DPI / 72)),
        "footer": ImageFont.truetype(str(font_path("regular")), int(8.0 * DPI / 72)),
        "table": ImageFont.truetype(str(font_path("regular")), int(8.0 * DPI / 72)),
        "table_bold": ImageFont.truetype(str(font_path("bold")), int(8.0 * DPI / 72)),
    }


def fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def pct(count: int, total: int) -> str:
    return f"{100.0 * count / total:.1f}%"


class Page:
    def __init__(self, fonts: dict[str, ImageFont.FreeTypeFont], number: int) -> None:
        self.fonts = fonts
        self.number = number
        self.image = Image.new("RGB", (PAGE_W, PAGE_H), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.y = MARGIN_TOP
        self.left = MARGIN_X
        self.right = PAGE_W - MARGIN_X
        self.width = self.right - self.left
        self.limit = PAGE_H - MARGIN_BOTTOM

    def gap(self, pixels: int) -> None:
        self.y += pixels
        if self.y > self.limit:
            raise RuntimeError(f"Page {self.number} overflow at y={self.y}")

    def rule(self) -> None:
        self.draw.line((self.left, self.y, self.right, self.y), fill=RULE, width=1)
        self.gap(8)

    def wrap(self, text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
        words = text.split()
        lines: list[str] = []
        current = ""
        for word in words:
            trial = word if not current else current + " " + word
            if font.getlength(trial) <= width:
                current = trial
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)
        return lines or [""]

    def paragraph(
        self,
        text: str,
        font_name: str = "body",
        fill: tuple[int, int, int] = BODY,
        indent: int = 0,
        leading: float = 1.28,
        space_after: int = 7,
    ) -> None:
        font = self.fonts[font_name]
        line_h = int(font.size * leading)
        for line in self.wrap(text, font, self.width - indent):
            if self.y + line_h > self.limit:
                raise RuntimeError(f"Page {self.number} text overflow")
            self.draw.text((self.left + indent, self.y), line, font=font, fill=fill)
            self.y += line_h
        self.gap(space_after)

    def heading(self, text: str) -> None:
        self.gap(2)
        font = self.fonts["h"]
        if self.y + font.size + 6 > self.limit:
            raise RuntimeError(f"Page {self.number} heading overflow")
        self.draw.text((self.left, self.y), text, font=font, fill=NAVY)
        self.y += font.size + 3
        self.draw.line((self.left, self.y, self.left + 168, self.y), fill=NAVY, width=2)
        self.gap(7)

    def caption(self, text: str) -> None:
        font = self.fonts["caption"]
        line_h = int(font.size * 1.25)
        lines = self.wrap(text, font, self.width - 16)
        block_h = line_h * len(lines)
        if self.y + block_h > self.limit:
            raise RuntimeError(f"Page {self.number} caption overflow")
        for index, line in enumerate(lines):
            width = font.getlength(line)
            x = self.left + (self.width - width) / 2
            self.draw.text((x, self.y), line, font=font, fill=MUTED)
            self.y += line_h
        self.gap(6)

    def paste_figure(self, path: Path, max_height: int) -> None:
        if not path.is_file():
            raise FileNotFoundError(path)
        figure = Image.open(path).convert("RGB")
        figure.load()
        scale = min(self.width / figure.width, max_height / figure.height)
        resized = figure.resize(
            (max(1, int(figure.width * scale)), max(1, int(figure.height * scale))),
            Image.Resampling.LANCZOS,
        )
        if self.y + resized.height > self.limit:
            raise RuntimeError(
                f"Page {self.number} figure overflow for {path.name}: "
                f"need {resized.height}, have {self.limit - self.y}"
            )
        x = self.left + (self.width - resized.width) // 2
        self.image.paste(resized, (x, self.y))
        self.draw.rectangle(
            (x, self.y, x + resized.width - 1, self.y + resized.height - 1),
            outline=RULE,
            width=1,
        )
        self.y += resized.height + 4

    def paste_side_by_side(self, paths: list[Path], max_height: int, gap: int = 10) -> None:
        opened = []
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
            image = Image.open(path).convert("RGB")
            image.load()
            opened.append(image)
        slots = len(opened)
        slot_w = (self.width - gap * (slots - 1)) / slots
        scales = [min(slot_w / image.width, max_height / image.height) for image in opened]
        resized = [
            image.resize(
                (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                Image.Resampling.LANCZOS,
            )
            for image, scale in zip(opened, scales)
        ]
        row_h = max(image.height for image in resized)
        if self.y + row_h > self.limit:
            raise RuntimeError(f"Page {self.number} side-by-side overflow")
        x = self.left
        for image in resized:
            y = self.y + (row_h - image.height) // 2
            self.image.paste(image, (int(x), int(y)))
            self.draw.rectangle(
                (int(x), int(y), int(x) + image.width - 1, int(y) + image.height - 1),
                outline=RULE,
                width=1,
            )
            x += slot_w + gap
        self.y += row_h + 4

    def table(self, headers: list[str], rows: list[list[str]], col_fracs: list[float]) -> None:
        font = self.fonts["table"]
        header_font = self.fonts["table_bold"]
        row_h = int(font.size * 1.55)
        widths = [int(self.width * frac) for frac in col_fracs]
        widths[-1] = self.width - sum(widths[:-1])
        x0 = self.left

        def cell_x(index: int) -> int:
            return x0 + sum(widths[:index])

        def draw_row(cells: list[str], y: int, bg: tuple[int, int, int], fg: tuple[int, int, int], used_font) -> None:
            self.draw.rectangle((x0, y, x0 + self.width, y + row_h), fill=bg)
            for index, cell in enumerate(cells):
                self.draw.text((cell_x(index) + 5, y + 3), cell, font=used_font, fill=fg)

        if self.y + row_h * (len(rows) + 1) > self.limit:
            raise RuntimeError(f"Page {self.number} table overflow")
        draw_row(headers, self.y, HEADER_BG, WHITE, header_font)
        self.y += row_h
        for rindex, row in enumerate(rows):
            bg = ZEBRA if rindex % 2 == 0 else WHITE
            draw_row(row, self.y, bg, BODY, font)
            self.y += row_h
        self.draw.rectangle((x0, self.y - row_h * (len(rows) + 1), x0 + self.width, self.y), outline=RULE, width=1)
        self.gap(8)

    def footer(self, total: int) -> None:
        font = self.fonts["footer"]
        y = PAGE_H - int(0.32 * DPI)
        self.draw.line((self.left, y - 5, self.right, y - 5), fill=RULE, width=1)
        left = "MNIST GAN assessment"
        right = f"{self.number} / {total}"
        self.draw.text((self.left, y), left, font=font, fill=MUTED)
        self.draw.text((self.right - font.getlength(right), y), right, font=font, fill=MUTED)


def load_summary() -> dict:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    required = ["config", "experiment", "classifier", "baseline", "label_smoothing", "cgan"]
    missing = [key for key in required if key not in summary or summary[key] is None]
    if missing:
        raise RuntimeError(f"summary.json is missing {missing}")
    return summary


def count_table(summary: dict) -> tuple[list[str], list[list[str]]]:
    base = summary["baseline"]["evaluation"]
    smooth = summary["label_smoothing"]["evaluation"]
    headers = ["Digit", "Real train", "Baseline est. n", "Baseline est.", "Smooth est. n", "Smooth est."]
    rows = []
    for digit in range(10):
        rows.append(
            [
                str(digit),
                pct(base["real_train_counts"][digit], sum(base["real_train_counts"])),
                str(base["estimated_class_counts"][digit]),
                pct(base["estimated_class_counts"][digit], base["n_generated"]),
                str(smooth["estimated_class_counts"][digit]),
                pct(smooth["estimated_class_counts"][digit], smooth["n_generated"]),
            ]
        )
    return headers, rows


def build_pages(summary: dict, fonts: dict[str, ImageFont.FreeTypeFont]) -> list[Page]:
    cfg = summary["config"]
    experiment = summary["experiment"]
    clf = summary["classifier"]
    base = summary["baseline"]
    smooth = summary["label_smoothing"]
    bloss = base["loss"]
    sloss = smooth["loss"]
    beval = base["evaluation"]
    seval = smooth["evaluation"]
    cgan = summary["cgan"]
    figures = ROOT / "outputs"

    pages: list[Page] = []

    page = Page(fonts, 1)
    page.draw.text((page.left, page.y), "MNIST Generative Adversarial Network", font=fonts["title"], fill=NAVY)
    page.y += fonts["title"].size + 2
    page.paragraph(
        "Assessment report. Every number below is read from outputs/summary.json for the saved seed-42 CPU run. The models were not retrained for this PDF.",
        "small",
        MUTED,
        space_after=5,
    )
    page.rule()

    page.heading("1. Introduction")
    page.paragraph(
        "A generative adversarial network (Goodfellow et al., 2014) trains two models against each other. The generator turns random noise into an image. The discriminator returns a probability that the image came from the data rather than from the generator. The discriminator is trained to tell the two sources apart. The generator is trained so that the discriminator calls its images real."
    )
    page.paragraph(
        "This project trains that pair on MNIST: grayscale 28×28 digits, normalized to [−1, 1] so they match the generator’s final Tanh. The body of the report is a baseline GAN, its loss and sample record, a diversity check, and one controlled change: one-sided label smoothing. A conditional GAN is trained as well, but only as an optional bonus, because it changes the architecture."
    )
    page.paragraph(
        "The training objective is binary cross-entropy. That loss is not classification accuracy. A lower loss does not by itself mean the images are better. The grids and the class comparison are there for that reason."
    )

    page.heading("2. Generator and discriminator")
    page.paragraph(
        "The generator takes a 100-dimensional standard-normal vector and outputs a tensor of shape [batch, 1, 28, 28]. Transposed convolutions expand the code to 7×7, then 14×14, then 28×28. Hidden layers use ReLU. The last layer uses Tanh. Batch normalization on the hidden maps follows the DCGAN design (Radford, Metz, and Chintala, 2015). Both required runs use this generator. Batch normalization is part of the shared architecture, not the experiment."
    )
    page.paragraph(
        "The discriminator takes [batch, 1, 28, 28] and returns one sigmoid probability. Convolutions reduce the image to 14×14 and then 7×7. Hidden layers use LeakyReLU with negative slope 0.2. The first convolution has no batch normalization; the second one does. Convolution weights are initialized from a normal distribution with standard deviation 0.02, the DCGAN scheme, adapted from the PyTorch DCGAN example."
    )
    page.paragraph(
        "A separate small convolutional classifier is used only at evaluation. It is trained with cross-entropy on the real MNIST training split and is never trained on generated images. It is not the discriminator."
    )

    page.heading("3. Training procedure and hyperparameters")
    page.paragraph(
        "Each minibatch has four recorded steps. The discriminator is trained on real images toward the real target. The generator then draws fakes; those fakes are detached and the discriminator is trained toward the fake target, with one Adam step on the sum of the two losses. Detaching blocks generator updates in that step. Discriminator parameters are then frozen (requires_grad is false, and its optimizer is not stepped) while the generator is trained so the same, still-attached fakes are classified as real. That is the non-saturating generator loss from Goodfellow et al. (2014). Both losses are stored."
    )
    page.paragraph(
        f"Sixty-four noise vectors are drawn once and reused at the end of every epoch. The summary records same_fixed_noise_tensor = {experiment['same_fixed_noise_tensor']}. Only the discriminator’s real-image target changes between runs: {experiment['baseline_real_label']} in the baseline and {experiment['experiment_real_label']} with label smoothing. The fake target stays {experiment['fake_label_both_runs']} and the generator target stays {experiment['generator_target_both_runs']}."
    )
    page.table(
        ["Setting", "Value"],
        [
            ["Learning rate", str(cfg["learning_rate"])],
            ["Adam betas", f"{cfg['beta1']}, {cfg['beta2']}"],
            ["Batch size", str(cfg["batch_size"])],
            ["Epochs", str(cfg["epochs"])],
            ["Latent dimension", str(cfg["latent_dim"])],
            ["Seed", str(cfg["seed"])],
            ["Baseline real / fake / generator targets", "1.0 / 0.0 / 1.0"],
            ["Smoothing real / fake / generator targets", "0.9 / 0.0 / 1.0"],
            ["Device", summary["environment"]["device"]],
        ],
        [0.62, 0.38],
    )
    page.paragraph(
        f"A pre-training check passed: generator shape [4, 1, 28, 28], outputs inside the Tanh and sigmoid ranges, the discriminator step updates only the discriminator, and the generator step updates only the generator. The evaluation classifier was trained for {clf['epochs']} epochs. Its real test accuracy, measured after those fixed epochs and not used to choose weights, was {clf['test_accuracy']:.4f} ({clf['test_correct']} / {clf['test_total']}). {clf['warning']}"
    )
    page.heading("4. Loss curves and training stability")
    page.paragraph(
        "Discriminator loss is the sum of the mean binary-cross-entropy on the real batch and on the fake batch. Generator loss is the mean binary-cross-entropy that pushes fakes toward the real target. Figure 1, on the next page, plots the epoch means. Raw batch losses are saved in each run’s history.json. Iteration plots in those folders show every batch, with a 50-batch average drawn on top as a visual aid only.",
        space_after=4,
    )
    pages.append(page)

    page = Page(fonts, 2)
    page.paragraph(
        f"Baseline, {bloss['n_iterations']} batches, every recorded loss finite. Mean discriminator loss moved from {fmt(bloss['first_epoch_d_loss'])} in epoch 1 to {fmt(bloss['last_epoch_d_loss'])} in epoch 20 (epoch minimum {fmt(bloss['min_epoch_d_loss'])}, maximum {fmt(bloss['max_epoch_d_loss'])}). Mean generator loss moved from {fmt(bloss['first_epoch_g_loss'])} to {fmt(bloss['last_epoch_g_loss'])} (epoch minimum {fmt(bloss['min_epoch_g_loss'])}, maximum {fmt(bloss['max_epoch_g_loss'])}). Batch discriminator loss ranged from {fmt(bloss['min_iter_d_loss'])} to {fmt(bloss['max_iter_d_loss'])}, and batch generator loss from {fmt(bloss['min_iter_g_loss'])} to {fmt(bloss['max_iter_g_loss'])}. Mean D(real) moved from {fmt(bloss['first_epoch_d_real'])} to {fmt(bloss['last_epoch_d_real'])}; mean D(fake) moved from {fmt(bloss['first_epoch_d_fake'])} to {fmt(bloss['last_epoch_d_fake'])}."
    )
    page.paragraph(
        f"Label smoothing, also {sloss['n_iterations']} batches, every recorded loss finite. Mean discriminator loss moved from {fmt(sloss['first_epoch_d_loss'])} to {fmt(sloss['last_epoch_d_loss'])}. Mean generator loss moved from {fmt(sloss['first_epoch_g_loss'])} to {fmt(sloss['last_epoch_g_loss'])}. Final mean D(real) was {fmt(sloss['last_epoch_d_real'])} and final mean D(fake) was {fmt(sloss['last_epoch_d_fake'])} (epoch-1 values {fmt(sloss['first_epoch_d_real'])} and {fmt(sloss['first_epoch_d_fake'])}). The smoothing discriminator loss sits higher partly because the real target is 0.9: binary cross-entropy is still positive at a prediction of 0.9, and a prediction of 1.0 is penalized. The two discriminator losses are not on the same scale, so the higher curve is not by itself a worse discriminator."
    )
    page.paste_figure(figures / "comparison" / "loss_curves_comparison.png", max_height=int(2.55 * DPI))
    page.caption(
        "Figure 1. Epoch loss for the baseline and label smoothing. These curves are not classification accuracy. A lower loss does not by itself mean better images."
    )
    page.paragraph(
        "After the first few epochs both losses stay in a band. They do not diverge, and no saved batch loss is non-finite. Final discriminator scores remain away from 0 and 1: the discriminator still prefers real images, but it has not collapsed to a perfect separation. That pattern fits an ongoing contest. It does not prove that a later epoch is a better generator. Figure 3 shows why: the visible change is largest from epoch 1, where strokes are speckled and incomplete, to epoch 5, where the same noise vectors are already recognizable digits. From epoch 5 to epoch 20 each fixed-noise column keeps its identity and the edges only tighten slightly, while the loss moves much less than it did in the first five epochs."
    )
    page.paste_figure(
        figures / "baseline" / "loss_curves_epoch.png",
        max_height=page.limit - page.y - int(0.42 * DPI),
    )
    page.caption(
        "Figure 2. Baseline loss and mean discriminator probabilities. The right panel is the D(real) and D(fake) series quoted above. A lower loss still does not by itself mean better images."
    )
    pages.append(page)

    page = Page(fonts, 3)
    page.heading("5. Generated-image results")
    page.paragraph(
        "A fixed-noise grid is saved after every epoch. Figure 3 compares the runs at epochs 1, 5, 10, 15, and 20. Each column is one shared noise index. Baseline rows are the first five; label-smoothing rows are the second five. Epoch 1 is noisy in both runs. By epoch 5 the baseline columns read as a loop, a vertical stroke, an angular 2, an oval, an open 6, a 3, a 2, and a 7, and those identities remain through epoch 20. The smoothing rows sharpen on the same schedule, but they do not draw the same digit in every column. Neither sheet collapses to a single repeated glyph."
    )
    page.paste_figure(
        figures / "comparison" / "progress_baseline_vs_label_smoothing.png",
        max_height=page.limit - page.y - int(0.55 * DPI),
    )
    page.caption(
        "Figure 3. Fixed-noise progress for the baseline (top five rows) and label smoothing (bottom five rows) at epochs 1, 5, 10, 15, and 20. Pixels are shown in [−1, 1]."
    )
    pages.append(page)

    page = Page(fonts, 4)
    page.heading("6. Diversity and quality")
    page.paragraph(
        f"Each final generator produced {beval['n_generated']} images, saved as generated_1000.npz and a contact sheet. The counts below are labels from the real-only classifier. {beval['label_warning']} With real-test accuracy {clf['test_accuracy']:.4f}, it reads clean digits well and is less reliable on soft strokes. Neither 1,000-image sample misses an estimated digit ({beval['n_distinct_estimated_digits']} and {seval['n_distinct_estimated_digits']} distinct labels)."
    )
    headers, rows = count_table(summary)
    page.table(headers, rows, [0.12, 0.16, 0.20, 0.18, 0.18, 0.16])
    page.paragraph(
        f"Baseline estimates are most often digit {beval['most_common_estimated_digit']} ({beval['most_common_estimated_count']} / {beval['n_generated']}, {pct(beval['most_common_estimated_count'], beval['n_generated'])}) and least often digit {beval['least_common_estimated_digit']} ({beval['least_common_estimated_count']}, {pct(beval['least_common_estimated_count'], beval['n_generated'])}). Smoothing is most often digit {seval['most_common_estimated_digit']} ({seval['most_common_estimated_count']}, {pct(seval['most_common_estimated_count'], seval['n_generated'])}) and least often digit {seval['least_common_estimated_digit']} ({seval['least_common_estimated_count']}, {pct(seval['least_common_estimated_count'], seval['n_generated'])}). Total variation against the real training frequencies is {beval['total_variation_vs_real_train']:.3f} for the baseline and {seval['total_variation_vs_real_train']:.3f} for smoothing. Digit 9 is over-represented relative to its real training share, and digits 2 and 1 are under-represented. On the baseline’s fixed 64-image grid the classifier marks only one cell as a 4 (counts {beval['fixed_grid_estimated_counts']}), even though the 1,000-image sample contains {beval['estimated_class_counts'][4]} estimated 4s. Smoothing’s fixed-grid estimates are {seval['fixed_grid_estimated_counts']}.",
        space_after=4,
    )
    page.paragraph(
        f"Mean nearest-neighbor L2 distance on 256 images is {beval['real_mean_nearest_neighbor_l2_256']:.3f} for real training digits, {beval['generated_mean_nearest_neighbor_l2_256']:.3f} for the baseline, and {seval['generated_mean_nearest_neighbor_l2_256']:.3f} for smoothing. Generated neighbors are not closer than real ones, so the sample is not a stack of copies. In Figure 4, real strokes are thinner and sharper; generated strokes are thicker, softer, and sometimes ambiguous.",
        space_after=3,
    )
    page.paste_figure(figures / "comparison" / "real_vs_generated.png", max_height=int(1.85 * DPI))
    page.caption("Figure 4. Eight real training digits (top) and eight random final samples from each run. The rows are not paired. Real labels are ground truth; generated digits have no ground truth.")
    row_h = page.limit - page.y - int(0.58 * DPI)
    page.paste_side_by_side(
        [
            figures / "evaluation" / "real_mnist_grid_64.png",
            figures / "comparison" / "class_distribution_comparison.png",
        ],
        max_height=row_h,
    )
    page.caption("Figure 5. Left: 64 real MNIST training images. Right: real training frequencies versus approximate classifier estimates on 1,000 generated images. Generated bars are not ground truth.")
    pages.append(page)

    page = Page(fonts, 5)
    page.heading("7. Label-smoothing experiment")
    page.paragraph(
        f"The only change is the discriminator target on real images, from {experiment['baseline_real_label']} to {experiment['experiment_real_label']}. The fake target stays {experiment['fake_label_both_runs']} and the generator target stays {experiment['generator_target_both_runs']}. Architecture, seed, learning rate, Adam betas, batch size, epoch count, latent size, and normalization are unchanged. The fixed-noise tensors matched ({experiment['same_fixed_noise_tensor']})."
    )
    page.paragraph(
        "The change is one-sided label smoothing (Salimans et al., 2016). Lowering the real target from 1.0 to 0.9 penalizes a discriminator that becomes certain about real images, without asking the generator to aim at a different label. It is one training component, which is why it is the controlled experiment. The conditional model is not that experiment."
    )
    page.paste_figure(figures / "comparison" / "baseline_vs_label_smoothing.png", max_height=int(1.62 * DPI))
    page.caption("Figure 6. Final epoch, same fixed-noise indices. Top: baseline. Bottom: label smoothing.")
    page.paragraph(
        f"In Figure 6 the last three cells are a 3, a 2, and a 7 in both rows. Earlier columns differ: the baseline row has a clearer open 0 and a 6 where the smoothing row has a heavier loop and a closed 0. Both rows stay recognizable and soft. Total variation is close ({beval['total_variation_vs_real_train']:.3f} versus {seval['total_variation_vs_real_train']:.3f}). The baseline nearest-neighbor distance ({beval['generated_mean_nearest_neighbor_l2_256']:.3f}) is slightly closer to the real distance ({beval['real_mean_nearest_neighbor_l2_256']:.3f}) than the smoothing distance ({seval['generated_mean_nearest_neighbor_l2_256']:.3f}). Final discriminator loss was {fmt(bloss['last_epoch_d_loss'])} versus {fmt(sloss['last_epoch_d_loss'])}; generator loss was {fmt(bloss['last_epoch_g_loss'])} versus {fmt(sloss['last_epoch_g_loss'])}. Those gaps do not rank image quality. On this single seed, smoothing does not remove the blur or the excess of estimated 9s and the shortage of estimated 2s. Another seed would be required before treating the difference as general.",
        space_after=4,
    )
    page.heading("8. Limitations and possible improvements")
    page.paragraph(
        "The comparison uses one seed and 20 epochs. Saved samples are drawn in evaluation mode, so batch-normalization running statistics are used rather than a training-batch forward pass. No Fréchet Inception Distance or Inception Score was computed. Nearest-neighbor distance and total variation do not measure whether a stroke is well formed. The class histogram inherits classifier mistakes: a distorted digit is recorded as the guess, not as a true label. Sigmoid outputs are clamped to [1e−7, 1−1e−7] only to avoid log(0); the loss is still binary cross-entropy. More seeds, a longer run, or a spectral-norm or gradient-penalty discriminator would be the direct next checks if the discriminator pulled further ahead."
    )
    page.heading("9. Conclusion")
    page.paragraph(
        f"Both required runs implement the assigned GAN: 100-dimensional noise, 28×28 Tanh images, a LeakyReLU discriminator with a sigmoid output, and a binary-cross-entropy loop that records both losses. Losses stayed finite, and final discriminator scores stayed in the middle of the range (baseline D(real) {fmt(bloss['last_epoch_d_real'])}, D(fake) {fmt(bloss['last_epoch_d_fake'])}). The grids show recognizable digits with thicker, softer strokes than real MNIST, full coverage of the ten estimated classes, and a tilt toward digit 9. Label smoothing changed only the real target and did not produce a clear gain in the images or in the class balance. A lower adversarial loss is not counted as a better generator.",
        space_after=4,
    )
    page.heading("Optional bonus: conditional GAN")
    page.paragraph(
        f"This section is not the controlled experiment. The conditional generator receives the noise vector and a digit embedding, and the conditional discriminator sees the image together with a label map. The seed and the baseline targets are unchanged; the architecture is not. Final-epoch discriminator loss was {fmt(cgan['loss']['last_epoch_d_loss'])} and generator loss was {fmt(cgan['loss']['last_epoch_g_loss'])}. {'Every recorded batch loss was finite.' if cgan['loss']['all_iteration_losses_finite'] else 'At least one recorded batch loss was not finite.'} Figure 7 shows ten samples of digit {cgan['selected_digit']}. Most are recognizable 7s. At least one is a weaker match and can be read as another digit. On the 10-by-10 sheet, each requested row is dominated by that digit, with occasional confusions such as a closed 5 that reads as a 6 or a 7 that reads as a 9.",
        space_after=3,
    )
    page.paste_figure(
        figures / "cgan" / "digit_7_ten_examples.png",
        max_height=min(int(1.15 * DPI), page.limit - page.y - int(1.05 * DPI)),
    )
    page.caption(f"Figure 7. Optional bonus only: ten conditional samples of digit {cgan['selected_digit']}, not the label-smoothing comparison.")
    page.paragraph(
        "References. Goodfellow et al. (2014), Generative Adversarial Nets. Radford, Metz, and Chintala (2015), Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks. Salimans et al. (2016), Improved Techniques for Training GANs. Mirza and Osindero (2014), Conditional Generative Adversarial Nets. LeCun, Cortes, and Burges, the MNIST database of handwritten digits.",
        "small",
        MUTED,
        space_after=0,
    )
    pages.append(page)
    return pages


def main() -> None:
    summary = load_summary()
    fonts = load_fonts()
    pages = build_pages(summary, fonts)
    total = len(pages)
    if not 3 <= total <= 5:
        raise RuntimeError(f"Expected 3 to 5 pages, got {total}")
    images = []
    for page in pages:
        page.footer(total)
        images.append(page.image)
    images[0].save(
        PDF_PATH,
        "PDF",
        resolution=float(DPI),
        save_all=True,
        append_images=images[1:],
    )
    print(f"Wrote {PDF_PATH} ({total} pages, {DPI} dpi)")


if __name__ == "__main__":
    main()
