import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from src.config import TrainConfig
from src.data import class_counts, get_device, load_mnist, make_loader, set_seed
from src.models import (
    ConditionalDiscriminator,
    ConditionalGenerator,
    Discriminator,
    Generator,
    MNISTClassifier,
    weights_init,
)
from src.visualize import save_loss_curves, save_labeled_grid, save_milestone_figure


def bce_loss(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    predictions = predictions.clamp(1e-7, 1.0 - 1e-7)
    return F.binary_cross_entropy(predictions, targets)


def set_requires_grad(module: nn.Module, flag: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = flag


def _clone_params(module: nn.Module) -> list[torch.Tensor]:
    return [parameter.detach().clone() for parameter in module.parameters()]


def _params_equal(module: nn.Module, clones: list[torch.Tensor]) -> bool:
    return all(torch.equal(parameter, clone) for parameter, clone in zip(module.parameters(), clones))


def _params_changed(module: nn.Module, clones: list[torch.Tensor]) -> bool:
    return any(not torch.equal(parameter, clone) for parameter, clone in zip(module.parameters(), clones))


def discriminator_step(discriminator, generator, opt_d, real, cfg: TrainConfig, device):
    set_requires_grad(discriminator, True)
    opt_d.zero_grad(set_to_none=True)

    batch_size = real.size(0)
    real_targets = torch.full((batch_size,), cfg.real_label, device=device)
    pred_real = discriminator(real)
    loss_real = bce_loss(pred_real, real_targets)

    noise = torch.randn(batch_size, cfg.latent_dim, device=device)
    fake = generator(noise)
    fake_targets = torch.full((batch_size,), cfg.fake_label, device=device)
    pred_fake = discriminator(fake.detach())
    loss_fake = bce_loss(pred_fake, fake_targets)

    loss_d = loss_real + loss_fake
    loss_d.backward()
    opt_d.step()
    return loss_d, loss_real, loss_fake, fake, pred_real, pred_fake


def generator_step(discriminator, generator, opt_g, fake, cfg: TrainConfig, device):
    set_requires_grad(discriminator, False)
    opt_g.zero_grad(set_to_none=True)
    batch_size = fake.size(0)
    real_targets = torch.full((batch_size,), cfg.generator_target, device=device)
    pred_fake = discriminator(fake)
    loss_g = bce_loss(pred_fake, real_targets)
    loss_g.backward()
    opt_g.step()
    return loss_g, pred_fake


def run_sanity_check(device: torch.device) -> dict:
    cfg = TrainConfig(epochs=1, batch_size=8, seed=0)
    set_seed(cfg.seed)
    generator = Generator(cfg.latent_dim).to(device)
    discriminator = Discriminator().to(device)
    generator.apply(weights_init)
    discriminator.apply(weights_init)
    opt_g = torch.optim.Adam(generator.parameters(), lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2))

    noise = torch.randn(4, cfg.latent_dim, device=device)
    fake = generator(noise)
    probs = discriminator(fake.detach())
    shape_ok = tuple(fake.shape) == (4, 1, 28, 28) and tuple(probs.shape) == (4,)
    range_ok = bool(fake.min() >= -1.0 and fake.max() <= 1.0 and probs.min() >= 0.0 and probs.max() <= 1.0)

    real = torch.randn(8, 1, 28, 28, device=device).tanh()
    g_before_d = _clone_params(generator)
    d_before_d = _clone_params(discriminator)
    _, _, _, fake_batch, _, _ = discriminator_step(discriminator, generator, opt_d, real, cfg, device)
    d_updated = _params_changed(discriminator, d_before_d)
    g_untouched_by_d = _params_equal(generator, g_before_d)

    d_before_g = _clone_params(discriminator)
    g_before_g = _clone_params(generator)
    assert fake_batch.requires_grad, "Generator output lost its graph before the generator step."
    generator_step(discriminator, generator, opt_g, fake_batch, cfg, device)
    d_frozen = _params_equal(discriminator, d_before_g)
    g_updated = _params_changed(generator, g_before_g)

    cgan_g = ConditionalGenerator(cfg.latent_dim).to(device)
    cgan_d = ConditionalDiscriminator().to(device)
    labels = torch.randint(0, 10, (4,), device=device)
    cgan_fake = cgan_g(noise, labels)
    cgan_prob = cgan_d(cgan_fake.detach(), labels)
    cgan_ok = tuple(cgan_fake.shape) == (4, 1, 28, 28) and tuple(cgan_prob.shape) == (4,)

    checks = {
        "generator_output_shape_ok": shape_ok,
        "output_ranges_ok": range_ok,
        "discriminator_step_updates_discriminator": d_updated,
        "discriminator_step_leaves_generator_unchanged": g_untouched_by_d,
        "generator_step_updates_generator": g_updated,
        "generator_step_leaves_discriminator_unchanged": d_frozen,
        "conditional_shapes_ok": cgan_ok,
    }
    checks["passed"] = all(checks.values())
    if not checks["passed"]:
        raise RuntimeError(f"Sanity check failed: {checks}")
    return checks


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _epoch_averages(total: float, count: int) -> float:
    return total / max(count, 1)


def train_gan(cfg: TrainConfig, output_dir: Path, run_name: str) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = output_dir / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    set_seed(cfg.seed)
    device = get_device()
    dataset = load_mnist(train=True, data_root=cfg.data_root)
    if not dataset.train:
        raise RuntimeError("GAN training must use the MNIST training split.")
    loader = make_loader(dataset, cfg.batch_size, cfg.seed, shuffle=True)

    generator = Generator(cfg.latent_dim).to(device)
    discriminator = Discriminator().to(device)
    generator.apply(weights_init)
    discriminator.apply(weights_init)
    opt_g = torch.optim.Adam(
        generator.parameters(), lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2)
    )
    opt_d = torch.optim.Adam(
        discriminator.parameters(), lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2)
    )

    fixed_noise = torch.randn(cfg.n_fixed_samples, cfg.latent_dim, device=device)
    torch.save(fixed_noise.detach().cpu(), output_dir / "fixed_noise.pt")

    history = {
        "d_loss_iter": [],
        "g_loss_iter": [],
        "d_loss_epoch": [],
        "g_loss_epoch": [],
        "d_real_epoch": [],
        "d_fake_epoch": [],
    }
    milestones = {}
    milestone_epochs = set(cfg.milestone_epochs())
    _write_json(output_dir / "config.json", cfg.to_dict() | {"run_name": run_name, "device": str(device)})

    change_note = (
        f"Run: {run_name}\n"
        f"real_label (discriminator target on real images): {cfg.real_label}\n"
        f"fake_label (discriminator target on fake images): {cfg.fake_label}\n"
        f"generator_target (target when training the generator): {cfg.generator_target}\n"
        "The label-smoothing experiment changes only real_label, from 1.0 to 0.9.\n"
    )
    (output_dir / "experiment.txt").write_text(change_note, encoding="utf-8")

    print(f"[{run_name}] device={device} batches/epoch={len(loader)} epochs={cfg.epochs}", flush=True)
    started = time.time()
    for epoch in range(1, cfg.epochs + 1):
        generator.train()
        discriminator.train()
        sum_d = sum_g = sum_real = sum_fake = 0.0
        seen = 0
        epoch_started = time.time()
        for real, _labels in loader:
            real = real.to(device)
            batch_size = real.size(0)
            loss_d, loss_real, loss_fake, fake, pred_real, pred_fake = discriminator_step(
                discriminator, generator, opt_d, real, cfg, device
            )
            loss_g, _pred_for_g = generator_step(discriminator, generator, opt_g, fake, cfg, device)

            history["d_loss_iter"].append(loss_d.item())
            history["g_loss_iter"].append(loss_g.item())
            sum_d += loss_d.item() * batch_size
            sum_g += loss_g.item() * batch_size
            sum_real += pred_real.mean().item() * batch_size
            sum_fake += pred_fake.mean().item() * batch_size
            seen += batch_size

        history["d_loss_epoch"].append(_epoch_averages(sum_d, seen))
        history["g_loss_epoch"].append(_epoch_averages(sum_g, seen))
        history["d_real_epoch"].append(_epoch_averages(sum_real, seen))
        history["d_fake_epoch"].append(_epoch_averages(sum_fake, seen))

        generator.eval()
        with torch.no_grad():
            samples = generator(fixed_noise).cpu()
        title = f"{run_name} — epoch {epoch} of {cfg.epochs} (fixed noise)"
        save_labeled_grid(samples, sample_dir / f"epoch_{epoch:02d}.png", nrow=8, title=title)
        if epoch in milestone_epochs:
            milestones[epoch] = samples.clone()

        print(
            f"[{run_name}] epoch {epoch:02d}/{cfg.epochs} "
            f"D={history['d_loss_epoch'][-1]:.4f} G={history['g_loss_epoch'][-1]:.4f} "
            f"D(x)={history['d_real_epoch'][-1]:.3f} D(G(z))={history['d_fake_epoch'][-1]:.3f} "
            f"({time.time() - epoch_started:.1f}s)",
            flush=True,
        )
        _write_json(output_dir / "history.json", history)

    set_requires_grad(discriminator, True)
    torch.save(generator.state_dict(), ckpt_dir / "generator.pt")
    torch.save(discriminator.state_dict(), ckpt_dir / "discriminator.pt")
    torch.save({str(epoch): image for epoch, image in milestones.items()}, output_dir / "milestone_samples.pt")

    save_milestone_figure(
        milestones,
        output_dir / "milestone_comparison.png",
        title=f"{run_name}: same fixed noise at epochs {', '.join(str(e) for e in cfg.milestone_epochs())}",
        n_show=cfg.n_progress_shown,
    )
    save_loss_curves(
        history,
        output_dir / "loss_curves_epoch.png",
        output_dir / "loss_curves_iteration.png",
        run_name=run_name,
        smooth_window=cfg.smooth_window,
    )
    final_images = milestones[cfg.epochs]
    save_labeled_grid(
        final_images,
        output_dir / "final_grid_64.png",
        nrow=8,
        title=f"{run_name}: 64 final images from the fixed noise set",
    )
    elapsed = time.time() - started
    print(f"[{run_name}] finished in {elapsed:.1f}s", flush=True)
    return {
        "generator": generator,
        "device": device,
        "history": history,
        "elapsed_sec": elapsed,
        "final_fixed_images": final_images,
        "milestones": milestones,
        "fixed_noise": fixed_noise.detach().cpu(),
    }


def train_classifier(cfg: TrainConfig, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)
    device = get_device()
    train_ds = load_mnist(train=True, data_root=cfg.data_root)
    test_ds = load_mnist(train=False, data_root=cfg.data_root)
    if not train_ds.train or test_ds.train:
        raise RuntimeError("Classifier train/test splits are reversed.")
    train_loader = make_loader(train_ds, cfg.batch_size, cfg.seed, shuffle=True)
    test_loader = make_loader(test_ds, cfg.batch_size, cfg.seed, shuffle=False)

    model = MNISTClassifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.classifier_lr)
    criterion = nn.CrossEntropyLoss()
    started = time.time()
    for epoch in range(1, cfg.classifier_epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.size(0)
            seen += images.size(0)
        print(
            f"[classifier] epoch {epoch}/{cfg.classifier_epochs} train_loss={total_loss / seen:.4f}",
            flush=True,
        )

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            predicted = model(images).argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    accuracy = correct / total
    torch.save(model.state_dict(), output_dir / "classifier.pt")
    metrics = {
        "test_accuracy": accuracy,
        "test_correct": correct,
        "test_total": total,
        "epochs": cfg.classifier_epochs,
        "trained_on": "MNIST training split only",
        "evaluated_on": "MNIST test split",
        "elapsed_sec": time.time() - started,
        "warning": (
            "This accuracy is on real test images. Labels this model assigns to "
            "generated images are approximate estimates, not ground truth."
        ),
    }
    _write_json(output_dir / "metrics.json", metrics)
    print(f"[classifier] test accuracy={accuracy:.4f} ({correct}/{total})", flush=True)
    return {"model": model, "metrics": metrics, "device": device, "train_counts": class_counts(train_ds)}


def conditional_discriminator_step(discriminator, generator, opt_d, real, labels, cfg, device):
    set_requires_grad(discriminator, True)
    opt_d.zero_grad(set_to_none=True)
    batch_size = real.size(0)
    real_targets = torch.full((batch_size,), cfg.real_label, device=device)
    loss_real = bce_loss(discriminator(real, labels), real_targets)

    noise = torch.randn(batch_size, cfg.latent_dim, device=device)
    fake = generator(noise, labels)
    fake_targets = torch.full((batch_size,), cfg.fake_label, device=device)
    loss_fake = bce_loss(discriminator(fake.detach(), labels), fake_targets)
    loss_d = loss_real + loss_fake
    loss_d.backward()
    opt_d.step()
    return loss_d, fake


def conditional_generator_step(discriminator, generator, opt_g, fake, labels, cfg, device):
    set_requires_grad(discriminator, False)
    opt_g.zero_grad(set_to_none=True)
    batch_size = fake.size(0)
    targets = torch.full((batch_size,), cfg.generator_target, device=device)
    loss_g = bce_loss(discriminator(fake, labels), targets)
    loss_g.backward()
    opt_g.step()
    return loss_g


def train_conditional_gan(cfg: TrainConfig, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)
    device = get_device()
    dataset = load_mnist(train=True, data_root=cfg.data_root)
    loader = make_loader(dataset, cfg.batch_size, cfg.seed, shuffle=True)

    generator = ConditionalGenerator(cfg.latent_dim).to(device)
    discriminator = ConditionalDiscriminator().to(device)
    generator.apply(weights_init)
    discriminator.apply(weights_init)
    opt_g = torch.optim.Adam(generator.parameters(), lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2))
    opt_d = torch.optim.Adam(
        discriminator.parameters(), lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2)
    )

    digit = cfg.selected_digit
    fixed_noise = torch.randn(cfg.n_cgan_examples, cfg.latent_dim, device=device)
    fixed_labels = torch.full((cfg.n_cgan_examples,), digit, device=device, dtype=torch.long)
    history = {"d_loss_iter": [], "g_loss_iter": [], "d_loss_epoch": [], "g_loss_epoch": [], "d_real_epoch": [], "d_fake_epoch": []}
    milestones = {}
    _write_json(
        output_dir / "config.json",
        cfg.to_dict()
        | {
            "run_name": "conditional_gan_bonus",
            "device": str(device),
            "note": "Optional bonus. Not part of the baseline or label-smoothing comparison.",
        },
    )
    print(f"[cgan] device={device} epochs={cfg.epochs} demo digit={digit}", flush=True)
    started = time.time()
    for epoch in range(1, cfg.epochs + 1):
        generator.train()
        discriminator.train()
        sum_d = sum_g = 0.0
        seen = 0
        epoch_started = time.time()
        for real, labels in loader:
            real = real.to(device)
            labels = labels.to(device)
            loss_d, fake = conditional_discriminator_step(
                discriminator, generator, opt_d, real, labels, cfg, device
            )
            loss_g = conditional_generator_step(
                discriminator, generator, opt_g, fake, labels, cfg, device
            )
            history["d_loss_iter"].append(loss_d.item())
            history["g_loss_iter"].append(loss_g.item())
            sum_d += loss_d.item() * real.size(0)
            sum_g += loss_g.item() * real.size(0)
            seen += real.size(0)
        history["d_loss_epoch"].append(sum_d / seen)
        history["g_loss_epoch"].append(sum_g / seen)
        history["d_real_epoch"].append(0.0)
        history["d_fake_epoch"].append(0.0)

        generator.eval()
        with torch.no_grad():
            demo = generator(fixed_noise, fixed_labels).cpu()
        if epoch in set(cfg.milestone_epochs()):
            milestones[epoch] = demo.clone()
            save_labeled_grid(
                demo,
                output_dir / f"digit_{digit}_epoch_{epoch:02d}.png",
                nrow=cfg.n_cgan_examples,
                title=f"Optional bonus cGAN — digit {digit} — epoch {epoch} (fixed noise)",
            )
        print(
            f"[cgan] epoch {epoch:02d}/{cfg.epochs} "
            f"D={history['d_loss_epoch'][-1]:.4f} G={history['g_loss_epoch'][-1]:.4f} "
            f"({time.time() - epoch_started:.1f}s)",
            flush=True,
        )
        _write_json(output_dir / "history.json", history)

    set_requires_grad(discriminator, True)
    generator.eval()
    with torch.no_grad():
        demo = generator(fixed_noise, fixed_labels).cpu()
        rows = []
        for class_id in range(10):
            z = torch.randn(10, cfg.latent_dim, device=device)
            y = torch.full((10,), class_id, device=device, dtype=torch.long)
            rows.append(generator(z, y).cpu())
        all_digits = torch.cat(rows, dim=0)
    save_labeled_grid(
        demo,
        output_dir / f"digit_{digit}_ten_examples.png",
        nrow=cfg.n_cgan_examples,
        title=f"Optional bonus — conditional GAN — ten generated examples of digit {digit}",
    )
    save_labeled_grid(
        all_digits,
        output_dir / "all_digits_grid.png",
        nrow=10,
        title="Optional bonus — conditional GAN — 10 samples per requested digit (rows 0 through 9)",
    )
    save_milestone_figure(
        milestones,
        output_dir / f"digit_{digit}_progress.png",
        title=f"Optional bonus cGAN: digit {digit} from the same noise across epochs",
        n_show=cfg.n_cgan_examples,
    )
    save_loss_curves(
        history,
        output_dir / "loss_curves_epoch.png",
        output_dir / "loss_curves_iteration.png",
        run_name="Optional bonus conditional GAN",
        smooth_window=cfg.smooth_window,
        include_scores=False,
    )
    torch.save(generator.state_dict(), ckpt_dir / "generator.pt")
    torch.save(discriminator.state_dict(), ckpt_dir / "discriminator.pt")
    elapsed = time.time() - started
    print(f"[cgan] finished in {elapsed:.1f}s", flush=True)
    return {"elapsed_sec": elapsed, "history": history, "selected_digit": digit}
