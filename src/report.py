from pathlib import Path


def _pct(fraction: float) -> str:
    return f"{100.0 * fraction:.1f}%"


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def _freq_table(real_freq, base_counts, base_freq, smooth_counts, smooth_freq) -> str:
    lines = [
        "| Digit | Real train frequency | Baseline estimated count | Baseline estimated frequency | Smoothing estimated count | Smoothing estimated frequency |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for digit in range(10):
        lines.append(
            "| {d} | {real} | {bc} | {bf} | {sc} | {sf} |".format(
                d=digit,
                real=_pct(real_freq[digit]),
                bc=base_counts[digit],
                bf=_pct(base_freq[digit]),
                sc=smooth_counts[digit],
                sf=_pct(smooth_freq[digit]),
            )
        )
    return "\n".join(lines)


def _loss_paragraph(name: str, loss: dict) -> str:
    finite = "Every recorded batch loss was finite." if loss["all_iteration_losses_finite"] else (
        "At least one batch loss was NaN or infinite, so the optimization was numerically unstable."
    )
    last_real = loss["last_epoch_d_real"]
    last_fake = loss["last_epoch_d_fake"]
    if last_real > 0.85 and last_fake < 0.15:
        score_note = (
            f"By epoch end, mean D(real) was {_fmt(last_real)} and mean D(fake) was {_fmt(last_fake)}. "
            "The discriminator was still assigning much higher probabilities to real images than to fakes."
        )
    elif 0.25 <= last_real <= 0.85 and 0.15 <= last_fake <= 0.75:
        score_note = (
            f"By epoch end, mean D(real) was {_fmt(last_real)} and mean D(fake) was {_fmt(last_fake)}. "
            "Both scores remained away from the extremes 0 and 1, which is consistent with an ongoing contest "
            "rather than a discriminator that has fully separated the two sources."
        )
    else:
        score_note = (
            f"By epoch end, mean D(real) was {_fmt(last_real)} and mean D(fake) was {_fmt(last_fake)}."
        )
    return (
        f"For the {name} run, mean discriminator loss moved from {_fmt(loss['first_epoch_d_loss'])} "
        f"in epoch 1 to {_fmt(loss['last_epoch_d_loss'])} in the final epoch "
        f"(epoch minimum {_fmt(loss['min_epoch_d_loss'])}, maximum {_fmt(loss['max_epoch_d_loss'])}). "
        f"Mean generator loss moved from {_fmt(loss['first_epoch_g_loss'])} to {_fmt(loss['last_epoch_g_loss'])} "
        f"(epoch minimum {_fmt(loss['min_epoch_g_loss'])}, maximum {_fmt(loss['max_epoch_g_loss'])}). "
        f"Across {loss['n_iterations']} batches, discriminator batch loss ranged from "
        f"{_fmt(loss['min_iter_d_loss'])} to {_fmt(loss['max_iter_d_loss'])}, and generator batch loss ranged from "
        f"{_fmt(loss['min_iter_g_loss'])} to {_fmt(loss['max_iter_g_loss'])}. {finite} {score_note}"
    )


def _diversity_paragraph(name: str, metrics: dict) -> str:
    missing = metrics["missing_estimated_digits"]
    if missing:
        coverage = (
            "The classifier assigned no images to digit(s) "
            + ", ".join(str(digit) for digit in missing)
            + ". That is a warning of missing modes in this 1,000-image sample, keeping in mind the labels are estimates."
        )
    else:
        coverage = (
            f"All 10 digits appeared at least once among the {metrics['n_generated']} estimated labels "
            f"({metrics['n_distinct_estimated_digits']} distinct digits)."
        )
    return (
        f"{name}: the most common estimated digit was {metrics['most_common_estimated_digit']} "
        f"({metrics['most_common_estimated_count']} of {metrics['n_generated']}, "
        f"{_pct(metrics['estimated_class_frequency'][metrics['most_common_estimated_digit']])}). "
        f"The least common was {metrics['least_common_estimated_digit']} "
        f"({metrics['least_common_estimated_count']} images, "
        f"{_pct(metrics['estimated_class_frequency'][metrics['least_common_estimated_digit']])}). "
        f"{coverage} Total variation against the real training frequencies was "
        f"{metrics['total_variation_vs_real_train']:.3f} "
        "(0 would mean the estimated frequencies match the real training frequencies exactly). "
        f"Mean nearest-neighbor L2 distance on 256 generated images was "
        f"{metrics['generated_mean_nearest_neighbor_l2_256']:.3f}, compared with "
        f"{metrics['real_mean_nearest_neighbor_l2_256']:.3f} on 256 real training images. "
        "A smaller generated distance means those samples have closer copies. It is a diversity statistic, "
        "not a measure of whether a digit is drawn well."
    )


def _experiment_conclusion(baseline: dict, smoothing: dict) -> str:
    base_tv = baseline["evaluation"]["total_variation_vs_real_train"]
    smooth_tv = smoothing["evaluation"]["total_variation_vs_real_train"]
    base_nn = baseline["evaluation"]["generated_mean_nearest_neighbor_l2_256"]
    smooth_nn = smoothing["evaluation"]["generated_mean_nearest_neighbor_l2_256"]
    real_nn = baseline["evaluation"]["real_mean_nearest_neighbor_l2_256"]
    if abs(base_tv - smooth_tv) < 0.02:
        tv_sentence = (
            f"The total-variation distances are close ({base_tv:.3f} baseline, {smooth_tv:.3f} smoothing)."
        )
    elif smooth_tv < base_tv:
        tv_sentence = (
            f"On this seed, label smoothing has the smaller total variation "
            f"({smooth_tv:.3f} versus {base_tv:.3f}), so its estimated digit frequencies are closer to real MNIST."
        )
    else:
        tv_sentence = (
            f"On this seed, the baseline has the smaller total variation "
            f"({base_tv:.3f} versus {smooth_tv:.3f}), so its estimated digit frequencies are closer to real MNIST."
        )
    base_gap = abs(base_nn - real_nn)
    smooth_gap = abs(smooth_nn - real_nn)
    if abs(base_gap - smooth_gap) < 0.05:
        nn_sentence = (
            f"Both generated nearest-neighbor distances "
            f"(baseline {base_nn:.3f}, smoothing {smooth_nn:.3f}) are similarly far from the real distance ({real_nn:.3f})."
        )
    elif smooth_gap < base_gap:
        nn_sentence = (
            f"The smoothing run's nearest-neighbor distance ({smooth_nn:.3f}) is closer to the real distance "
            f"({real_nn:.3f}) than the baseline's ({base_nn:.3f})."
        )
    else:
        nn_sentence = (
            f"The baseline nearest-neighbor distance ({base_nn:.3f}) is closer to the real distance "
            f"({real_nn:.3f}) than the smoothing run's ({smooth_nn:.3f})."
        )
    return (
        f"{tv_sentence} {nn_sentence} "
        f"Final-epoch discriminator loss was {_fmt(baseline['loss']['last_epoch_d_loss'])} for the baseline and "
        f"{_fmt(smoothing['loss']['last_epoch_d_loss'])} for smoothing; generator loss was "
        f"{_fmt(baseline['loss']['last_epoch_g_loss'])} and {_fmt(smoothing['loss']['last_epoch_g_loss'])}. "
        "Those loss differences do not decide which images are better. The grids and the frequency table are the comparison."
    )


def write_report(summary: dict, destination: Path, root: Path) -> Path:
    cfg = summary["config"]
    env = summary["environment"]
    clf = summary["classifier"]
    base = summary["baseline"]
    smooth = summary["label_smoothing"]
    experiment = summary["experiment"]
    files = summary["files"]
    base_metrics = base["evaluation"]
    smooth_metrics = smooth["evaluation"]
    notes_path = root / "src" / "visual_notes.md"
    if notes_path.exists():
        visual = notes_path.read_text(encoding="utf-8").strip()
    else:
        visual = (
            "The saved grids are the visual evidence for recognizability, artifacts, and repeated patterns. "
            "This section is filled from `src/visual_notes.md` after those figures are inspected, so the prose "
            "does not claim stroke-level details before that inspection."
        )

    cgan = summary.get("cgan")
    if cgan:
        cgan_section = f"""
## Optional bonus: conditional GAN

This section is the optional bonus. It is not the controlled experiment. The conditional generator receives the same 100-dimensional noise plus a digit embedding, and the conditional discriminator receives the image plus a label map. Hyperparameters and the seed match the baseline, including real target 1.0. The architecture is necessarily different, which is why label smoothing — not the conditional model — is the one-component experiment above.

The required demonstration is ten samples of digit {cgan['selected_digit']}, saved at `{cgan['files']['digit_examples']}`. The same ten noise vectors are shown across epochs in `{cgan['files']['progress']}`. A 10-by-10 sheet with one requested digit per row is at `{cgan['files']['all_digits']}`.

Conditional training took {cgan['elapsed_sec'] / 60:.1f} minutes. Final-epoch discriminator loss was {_fmt(cgan['loss']['last_epoch_d_loss'])} and generator loss was {_fmt(cgan['loss']['last_epoch_g_loss'])}. Batch losses were {"all finite" if cgan['loss']['all_iteration_losses_finite'] else "not all finite"}.

![Ten conditional samples of the selected digit]({cgan['files']['digit_examples']})

![Conditional GAN loss by epoch]({cgan['files']['loss_epoch']})
"""
    else:
        cgan_section = """
## Optional bonus: conditional GAN

The conditional GAN was not run. Re-run `python -m src.run_all` without `--skip-cgan` to create `outputs/cgan/`.
"""

    sanity = summary["sanity_check"]
    text = f"""# MNIST Generative Adversarial Network

## 1. Introduction

A generative adversarial network (Goodfellow et al., 2014) trains two models against each other. The generator turns random noise into an image. The discriminator looks at an image and returns a probability that the image came from the real dataset rather than from the generator. The discriminator is trained to tell those sources apart. The generator is trained to make the discriminator call its images real. If training goes well, the generator's samples start to look like the data the discriminator was shown.

This project trains that pair on MNIST handwritten digits. Images are grayscale and 28 by 28. Real images are normalized to [-1, 1], and the generator's last layer is a Tanh, so both sides use the same pixel range. The work covers a baseline GAN, loss and sample tracking, a diversity check that includes a separate digit classifier, and one controlled experiment: one-sided label smoothing. An optional conditional GAN is trained afterward and is labeled as a bonus, because it changes the architecture.

GAN loss is binary cross-entropy in this adversarial game. It is not classification accuracy. A lower loss does not by itself prove that the images are better. Image grids, class coverage, and the comparison with real MNIST are part of the evaluation for that reason.

## 2. Generator and discriminator

The generator takes a 100-dimensional standard-normal vector and outputs a tensor of shape `[batch_size, 1, 28, 28]`. It uses transposed convolutions rather than a flat fully connected stack: a 7x7 map, then 14x14, then 28x28. Hidden layers use ReLU. The output layer uses Tanh. Batch normalization is applied on the hidden transposed convolutions, following the DCGAN design (Radford, Metz, and Chintala, 2015). Both the baseline and the label-smoothing run use this same generator. Batch normalization is part of that shared architecture, not the experimental change.

The discriminator takes `[batch_size, 1, 28, 28]` and returns one sigmoid probability per image. Convolution reduces 28x28 to 14x14 and then to 7x7. Hidden activations are LeakyReLU with negative slope 0.2. A final linear layer plus Sigmoid produces the probability that the image is real. The first convolution has no batch normalization; the second one does.

Weight initialization uses the small normal distribution from the DCGAN paper (standard deviation 0.02). That initialization routine is adapted from the PyTorch DCGAN tutorial. The training loop, evaluation, and report wiring were written for this assignment.

A separate classifier, used only for evaluation, is a small convolutional network trained with cross-entropy. It is not the discriminator, and it is never trained on generated images.

## 3. Training procedure and hyperparameters

Each minibatch does four recorded things:

1. The discriminator is trained on real MNIST images with binary cross-entropy toward the real target.
2. The generator builds fake images from new noise. Those fakes are detached, and the discriminator is trained toward the fake target. Detaching blocks gradients into the generator, so this step cannot update it. One Adam step is taken on the sum of the real and fake losses.
3. Discriminator parameters are frozen (`requires_grad` is set to false, and the discriminator optimizer is not stepped). The generator is then trained with binary cross-entropy so the discriminator scores the same fake images as real. The fakes are not detached, so the gradient still flows through the discriminator into the generator. This is the non-saturating generator objective from Goodfellow et al. (2014).
4. Batch losses and the discriminator's mean probabilities on real and fake images are stored.

A fixed set of 64 noise vectors is drawn once per run and reused at the end of every epoch. The two runs draw that set at the same point in the random stream. This run recorded `same_fixed_noise_tensor = {experiment['same_fixed_noise_tensor']}`.

The assignment's recommended settings are used unchanged:

| Setting | Value |
| --- | --- |
| Learning rate | {cfg['learning_rate']} |
| Adam beta1 | {cfg['beta1']} |
| Adam beta2 | {cfg['beta2']} |
| Batch size | {cfg['batch_size']} |
| Epochs | {cfg['epochs']} |
| Latent dimension | {cfg['latent_dim']} |
| Seed | {cfg['seed']} |
| Baseline real / fake / generator targets | {experiment['baseline_real_label']} / {experiment['fake_label_both_runs']} / {experiment['generator_target_both_runs']} |
| Smoothing real / fake / generator targets | {experiment['experiment_real_label']} / {experiment['fake_label_both_runs']} / {experiment['generator_target_both_runs']} |

No hyperparameter besides the real-image target was changed for the experiment. Device for this run: `{env['device']}` (`cuda_available={env['cuda_available']}`). Python {env['python']}, PyTorch {env['torch']}, torchvision {env['torchvision']}, NumPy {env['numpy']}, Matplotlib {env['matplotlib']}. Seeds were set for Python, NumPy, PyTorch, and CUDA when CUDA is present.

Before training, a sanity check confirmed the generator shape `[4, 1, 28, 28]`, the Tanh and Sigmoid ranges, that the discriminator step updates only the discriminator, and that the generator step updates only the generator. Result: `passed = {sanity['passed']}`.

The evaluation classifier was trained for {clf['epochs']} epochs on the MNIST training split only. Its test-set accuracy, measured after those fixed epochs and not used to pick weights, was {clf['test_accuracy']:.4f} ({clf['test_correct']} / {clf['test_total']}). {clf['warning']}

Baseline training took {base['elapsed_sec'] / 60:.1f} minutes. Label-smoothing training took {smooth['elapsed_sec'] / 60:.1f} minutes. Checkpoints are `outputs/baseline/checkpoints/` and `outputs/label_smoothing/checkpoints/`. The config and full loss history for each run are `config.json` and `history.json` in that run's folder.

## 4. Loss curves

Discriminator loss in the plots is the sum of two mean binary-cross-entropy terms (real batch plus fake batch). Generator loss is the mean binary cross-entropy that pushes fake images toward the real target. Iteration plots show the raw batch loss in a light line and a 50-batch moving average on top of it. The average is only a visual aid. The raw values are saved in `history.json`.

{_loss_paragraph("baseline", base["loss"])}

{_loss_paragraph("label-smoothing", smooth["loss"])}

Mean D(real) and mean D(fake) start at {_fmt(base['loss']['first_epoch_d_real'])} and {_fmt(base['loss']['first_epoch_d_fake'])} for the baseline, and at {_fmt(smooth['loss']['first_epoch_d_real'])} and {_fmt(smooth['loss']['first_epoch_d_fake'])} for label smoothing. At a theoretical equilibrium where the discriminator cannot tell the sources apart, those probabilities sit near 0.5. The plotted scores are a rough guide to whether one network is dominating. They are still not an accuracy number, and a loss that falls over epochs is not evidence that later images are better.

![Baseline loss and discriminator scores by epoch]({files['baseline_loss_epoch']})

![Baseline loss by training iteration]({files['baseline_loss_iteration']})

![Label-smoothing loss and discriminator scores by epoch]({files['smooth_loss_epoch']})

![Baseline and label-smoothing losses on the same axes]({files['comparison_loss']})

## 5. Generated-image results

A snapshot from the fixed noise set is saved at the end of every epoch under `outputs/baseline/samples/` and `outputs/label_smoothing/samples/` (`epoch_01.png` through the final epoch). The required comparison figure uses epochs 1, 5, 10, 15, and the final epoch, with the same noise vectors in each column.

![Baseline samples from epochs 1, 5, 10, 15, and the final epoch]({files['baseline_milestone']})

![Label-smoothing samples from the same epoch list]({files['smooth_milestone']})

The final 64-image grids and the real 64-image reference:

![Baseline final 64 images]({files['baseline_grid64']})

![Label-smoothing final 64 images]({files['smooth_grid64']})

![Real MNIST reference grid]({files['real_grid']})

The baseline grid is repeated with a classifier guess printed on each cell at `{files['baseline_grid64_estimates']}`. The smoothing version is `{files['smooth_grid64_estimates']}`. Those titles are approximate estimates, not ground truth. The real reference with dataset labels is `{files['real_grid_labels']}`.

Each run also generated {base_metrics['n_generated']} images. They are stored as `outputs/baseline/generated_1000.npz` and `outputs/label_smoothing/generated_1000.npz`, with the estimated labels in the same files, and as contact sheets:

![Baseline contact sheet of 1,000 generated images]({files['baseline_contact']})

![Label-smoothing contact sheet of 1,000 generated images]({files['smooth_contact']})

Random real training images are shown next to random final fakes (these rows are not paired) in `{files['comparison_real']}`.

## 6. Training stability and diversity

Section 4 is the stability evidence: whether losses stayed finite, how far epoch losses moved, and whether discriminator scores collapsed to 0 and 1. Early snapshots are expected to be noisy because batch-normalization running statistics and the generator both have little training behind them. Later columns of the milestone figure are the right place to judge whether structure improved. Loss moving down, by itself, is not that judgment.

Diversity is measured on the {base_metrics['n_generated']} generated images. A classifier trained only on real training images assigns an estimated digit to each fake. The warning on those estimates is: {base_metrics['label_warning']} The classifier's real-test accuracy was {clf['test_accuracy']:.4f}, so it is a strong reader of real digits and a weaker authority on distorted fakes. Frequencies below are estimates.

{_diversity_paragraph("Baseline", base_metrics)}

{_diversity_paragraph("Label smoothing", smooth_metrics)}

{_freq_table(base_metrics['real_train_frequency'], base_metrics['estimated_class_counts'], base_metrics['estimated_class_frequency'], smooth_metrics['estimated_class_counts'], smooth_metrics['estimated_class_frequency'])}

![Baseline estimated class distribution]({files['baseline_distribution']})

![Both runs against the real training distribution]({files['comparison_distribution']})

The fixed 64-image grids have their own estimated counts (not the 1,000-image sample). Baseline: {base_metrics['fixed_grid_estimated_counts']}. Label smoothing: {smooth_metrics['fixed_grid_estimated_counts']}. A 64-image grid can miss a digit by chance even when the larger sample contains it.

### Visual inspection of the saved figures

{visual}

## 7. Additional experiment

**Change.** Discriminator target on real images: 1.0 in the baseline, 0.9 in the experiment. Fake target stayed {experiment['fake_label_both_runs']}. Generator target stayed {experiment['generator_target_both_runs']}. Architecture, seed, learning rate, Adam betas, batch size, epoch count, latent size, and data normalization were unchanged. The fixed-noise tensors matched: `{experiment['same_fixed_noise_tensor']}`.

**Reason.** {experiment['reason']}

**Comparison.** Sample sheets for both runs are in section 5. The side-by-side final samples are below, and the loss overlay is in section 4.

The smoothing discriminator loss sits higher than the baseline loss. Part of that gap is the target itself: with a real target of 0.9, binary cross-entropy is positive even when the discriminator outputs 0.9, and an output of 1.0 is penalized. The two discriminator losses are therefore not on an identical scale. A higher smoothing loss is not, by itself, a worse discriminator.

![Final fixed-noise samples, baseline versus label smoothing]({files['comparison_final']})

![Progress comparison across the required epochs]({files['comparison_progress']})

{_experiment_conclusion(base, smooth)}

**Conclusion.** On this single seed, label smoothing is a small change in the discriminator's real target. The loss table, the total-variation numbers, the nearest-neighbor distances, and the two image grids are the evidence for what that change did. A lower adversarial loss is not counted as a win. Repeating the pair of runs with other seeds would be required before treating the difference as a general result.

## 8. Limitations and possible improvements

The run uses one seed and {cfg['epochs']} epochs. A second seed could move the class histogram even if the code is unchanged. Batch normalization makes each training step depend on the other images in the batch, and the saved samples are drawn in evaluation mode with running statistics, so they are not identical to a training-mode forward pass.

The sigmoid and binary cross-entropy can saturate. Predictions are clamped to `[1e-7, 1-1e-7]` only to avoid `log(0)`; the loss is still binary cross-entropy. No Fréchet Inception Distance or Inception Score is reported, because those metrics were not computed. Nearest-neighbor distance and total variation do not score visual quality.

The class histogram inherits the classifier's mistakes. If the generator draws a digit the classifier does not recognize, the bar chart records the guess, not the intended digit. There is no ground-truth label for a generated image.

Useful next steps would be several random seeds, a longer schedule, and a gradient-penalty or spectral-norm discriminator if the score plots show the discriminator pulling far ahead. The conditional model in the bonus section is the direct way to request a missing digit instead of hoping the unconditional generator covers it.

## 9. Conclusion

The baseline and the label-smoothing run both implement the assignment's GAN: a 100-dimensional noise input, 28x28 Tanh outputs, a LeakyReLU discriminator with a sigmoid probability, and an adversarial binary-cross-entropy loop that records both losses. Samples were saved from shared fixed noise at every epoch, including the required milestone figure. Each run produced a 64-image grid and a 1,000-image set. Estimated digit frequencies are explicitly classifier output, checked against a model whose real MNIST test accuracy was {clf['test_accuracy']:.4f}.

{_experiment_conclusion(base, smooth)}

The figures to read with this conclusion are `{files['comparison_final']}`, `{files['comparison_loss']}`, and `{files['comparison_distribution']}`.
{cgan_section}
## References

- Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A., and Bengio, Y. (2014). Generative Adversarial Nets.
- Radford, A., Metz, L., and Chintala, S. (2015). Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks.
- Salimans, T., Goodfellow, I., Zaremba, W., Cheung, V., Radford, A., and Chen, X. (2016). Improved Techniques for Training GANs.
- Mirza, M., and Osindero, S. (2014). Conditional Generative Adversarial Nets.
- LeCun, Y., Cortes, C., and Burges, C. J. C. The MNIST database of handwritten digits.
"""
    destination.write_text(text, encoding="utf-8")
    return destination
