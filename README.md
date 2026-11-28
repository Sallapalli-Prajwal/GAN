# MNIST GAN

A PyTorch GAN that learns to draw MNIST digits. The repo trains a baseline, then repeats the same run with one change: the discriminator’s real-image target goes from `1.0` to `0.9` (one-sided label smoothing). An optional conditional GAN can draw a requested digit.

Real images are scaled to `[-1, 1]`, matching the generator’s Tanh output. Recommended settings are unchanged: learning rate `0.0002`, Adam `beta1=0.5`, batch size `128`, `20` epochs, latent size `100`, seed `42`.

The checked-in figures and `report.md` come from that seeded CPU run. Generated digit labels in the charts are classifier estimates, not ground truth.

## Samples

Same fixed noise at the final epoch. Top row is the baseline. Bottom row is label smoothing.

![Final samples, baseline versus label smoothing](outputs/comparison/baseline_vs_label_smoothing.png)

Real training digits on the top row. The other two rows are random final fakes and are not paired with the real row.

![Real MNIST beside generated samples](outputs/comparison/real_vs_generated.png)

Epoch losses for both runs. These are adversarial losses, not classification accuracy. A lower loss does not by itself mean the pictures are better.

![Baseline and label-smoothing loss curves](outputs/comparison/loss_curves_comparison.png)

Approximate class mix of 1,000 generated images. The blue bars are real MNIST training frequencies. Orange and green bars are guesses from a classifier trained only on real training images (test accuracy 0.9901).

![Class frequency comparison](outputs/comparison/class_distribution_comparison.png)

On this run both generators produced all ten estimated digits. Digit 9 was the most common estimate (172 baseline, 167 smoothing, out of 1,000). Digit 2 was the least common (64 and 63). Strokes are recognizable but thicker and softer than real MNIST. The full write-up is in [report.md](report.md) and [report.pdf](report.pdf).

Fixed-noise sheets for epochs 1, 5, 10, 15, and 20 are in `outputs/comparison/progress_baseline_vs_label_smoothing.png`.

## How training works

```mermaid
flowchart LR
  z[Noise z, 100-d] --> G[Generator]
  G --> fake[Fake 28x28]
  x[Real MNIST] --> D[Discriminator]
  fake --> D
  D --> p[Probability the image is real]
```

Each batch:

1. Train the discriminator on real images.
2. Generate fakes, detach them, and train the discriminator on those fakes.
3. Freeze the discriminator weights and train the generator so those same fakes are scored as real.
4. Record both losses.

The generator uses transposed convolutions, batch norm, ReLU, and Tanh. The discriminator uses convolutions, LeakyReLU, and a sigmoid. Weight initialization follows the DCGAN normal scheme and is adapted from the PyTorch DCGAN example.

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS or Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

A CPU build of PyTorch is enough. If CUDA is available, the script uses it. This project was run with Python 3.13.7, torch 2.8.0+cpu, torchvision 0.23.0, NumPy 2.2.6, and Matplotlib 3.10.5.

The first run downloads MNIST into `data/`.

## Run

```bash
python -m src.run_all
```

That command checks shapes and the freeze rule, trains the evaluation classifier, trains both GAN runs, saves figures and checkpoints, trains the conditional bonus, and rewrites `outputs/summary.json` and `report.md`.

```bash
python -m src.run_all --sanity-only
python -m src.run_all --skip-cgan
python -m src.make_report_pdf
```

`--sanity-only` does not train. `--skip-cgan` skips the bonus. `make_report_pdf` rebuilds `report.pdf` from the saved metrics and figures.

On the machine used for the saved results the full command took about 45 minutes on CPU. A GPU is faster.

## Optional conditional GAN

Same seed and baseline targets, but the generator also receives a digit label and the discriminator sees the image together with that label. This is a bonus, not the controlled experiment.

![Ten conditional samples of digit 7](outputs/cgan/digit_7_ten_examples.png)

Most of these are 7s. At least one is a weaker match. A 10-by-10 sheet, one requested digit per row, is at `outputs/cgan/all_digits_grid.png`.

## Layout

```text
src/models.py           Generator, discriminator, cGAN, evaluation classifier
src/data.py             Seeds, device, MNIST
src/train.py            Adversarial loop and conditional loop
src/evaluate.py         64-image grids, 1,000-image sample, class frequencies
src/visualize.py        Figures
src/report.py           Builds report.md from outputs/summary.json
src/make_report_pdf.py  Builds report.pdf
src/run_all.py          End-to-end command
outputs/baseline/       Baseline samples, losses, checkpoints
outputs/label_smoothing/
outputs/comparison/     Side-by-side figures used above
outputs/cgan/           Bonus samples
report.md
report.pdf
```

## Load a checkpoint

```python
import torch
from src.models import Generator

generator = Generator(latent_dim=100)
state = torch.load(
    "outputs/baseline/checkpoints/generator.pt",
    map_location="cpu",
    weights_only=True,
)
generator.load_state_dict(state)
generator.eval()
```

The README images are the files under `outputs/`. They show up on GitHub only if that folder is part of the push.
