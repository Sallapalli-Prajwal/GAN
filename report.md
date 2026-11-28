# MNIST Generative Adversarial Network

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

A fixed set of 64 noise vectors is drawn once per run and reused at the end of every epoch. The two runs draw that set at the same point in the random stream. This run recorded `same_fixed_noise_tensor = True`.

The assignment's recommended settings are used unchanged:

| Setting | Value |
| --- | --- |
| Learning rate | 0.0002 |
| Adam beta1 | 0.5 |
| Adam beta2 | 0.999 |
| Batch size | 128 |
| Epochs | 20 |
| Latent dimension | 100 |
| Seed | 42 |
| Baseline real / fake / generator targets | 1.0 / 0.0 / 1.0 |
| Smoothing real / fake / generator targets | 0.9 / 0.0 / 1.0 |

No hyperparameter besides the real-image target was changed for the experiment. Device for this run: `cpu` (`cuda_available=False`). Python 3.13.7, PyTorch 2.8.0+cpu, torchvision 0.23.0+cpu, NumPy 2.2.6, Matplotlib 3.10.5. Seeds were set for Python, NumPy, PyTorch, and CUDA when CUDA is present.

Before training, a sanity check confirmed the generator shape `[4, 1, 28, 28]`, the Tanh and Sigmoid ranges, that the discriminator step updates only the discriminator, and that the generator step updates only the generator. Result: `passed = True`.

The evaluation classifier was trained for 4 epochs on the MNIST training split only. Its test-set accuracy, measured after those fixed epochs and not used to pick weights, was 0.9901 (9901 / 10000). This accuracy is on real test images. Labels this model assigns to generated images are approximate estimates, not ground truth.

Baseline training took 14.1 minutes. Label-smoothing training took 14.9 minutes. Checkpoints are `outputs/baseline/checkpoints/` and `outputs/label_smoothing/checkpoints/`. The config and full loss history for each run are `config.json` and `history.json` in that run's folder.

## 4. Loss curves

Discriminator loss in the plots is the sum of two mean binary-cross-entropy terms (real batch plus fake batch). Generator loss is the mean binary cross-entropy that pushes fake images toward the real target. Iteration plots show the raw batch loss in a light line and a 50-batch moving average on top of it. The average is only a visual aid. The raw values are saved in `history.json`.

For the baseline run, mean discriminator loss moved from 0.4420 in epoch 1 to 0.6922 in the final epoch (epoch minimum 0.4420, maximum 0.7611). Mean generator loss moved from 2.6641 to 1.9604 (epoch minimum 1.7175, maximum 2.6641). Across 9380 batches, discriminator batch loss ranged from 0.0581 to 6.6835, and generator batch loss ranged from 0.0541 to 12.6718. Every recorded batch loss was finite. By epoch end, mean D(real) was 0.7561 and mean D(fake) was 0.2442. Both scores remained away from the extremes 0 and 1, which is consistent with an ongoing contest rather than a discriminator that has fully separated the two sources.

For the label-smoothing run, mean discriminator loss moved from 0.6383 in epoch 1 to 0.8442 in the final epoch (epoch minimum 0.6383, maximum 0.8797). Mean generator loss moved from 2.6820 to 1.9341 (epoch minimum 1.7275, maximum 2.6820). Across 9380 batches, discriminator batch loss ranged from 0.3670 to 5.0817, and generator batch loss ranged from 0.0505 to 7.7041. Every recorded batch loss was finite. By epoch end, mean D(real) was 0.6775 and mean D(fake) was 0.2224. Both scores remained away from the extremes 0 and 1, which is consistent with an ongoing contest rather than a discriminator that has fully separated the two sources.

Mean D(real) and mean D(fake) start at 0.8422 and 0.1655 for the baseline, and at 0.7621 and 0.1449 for label smoothing. At a theoretical equilibrium where the discriminator cannot tell the sources apart, those probabilities sit near 0.5. The plotted scores are a rough guide to whether one network is dominating. They are still not an accuracy number, and a loss that falls over epochs is not evidence that later images are better.

![Baseline loss and discriminator scores by epoch](outputs/baseline/loss_curves_epoch.png)

![Baseline loss by training iteration](outputs/baseline/loss_curves_iteration.png)

![Label-smoothing loss and discriminator scores by epoch](outputs/label_smoothing/loss_curves_epoch.png)

![Baseline and label-smoothing losses on the same axes](outputs/comparison/loss_curves_comparison.png)

## 5. Generated-image results

A snapshot from the fixed noise set is saved at the end of every epoch under `outputs/baseline/samples/` and `outputs/label_smoothing/samples/` (`epoch_01.png` through the final epoch). The required comparison figure uses epochs 1, 5, 10, 15, and the final epoch, with the same noise vectors in each column.

![Baseline samples from epochs 1, 5, 10, 15, and the final epoch](outputs/baseline/milestone_comparison.png)

![Label-smoothing samples from the same epoch list](outputs/label_smoothing/milestone_comparison.png)

The final 64-image grids and the real 64-image reference:

![Baseline final 64 images](outputs/baseline/final_grid_64.png)

![Label-smoothing final 64 images](outputs/label_smoothing/final_grid_64.png)

![Real MNIST reference grid](outputs/evaluation/real_mnist_grid_64.png)

The baseline grid is repeated with a classifier guess printed on each cell at `outputs/baseline/final_grid_64_estimated_labels.png`. The smoothing version is `outputs/label_smoothing/final_grid_64_estimated_labels.png`. Those titles are approximate estimates, not ground truth. The real reference with dataset labels is `outputs/evaluation/real_mnist_grid_64_true_labels.png`.

Each run also generated 1000 images. They are stored as `outputs/baseline/generated_1000.npz` and `outputs/label_smoothing/generated_1000.npz`, with the estimated labels in the same files, and as contact sheets:

![Baseline contact sheet of 1,000 generated images](outputs/baseline/contact_sheet_1000.png)

![Label-smoothing contact sheet of 1,000 generated images](outputs/label_smoothing/contact_sheet_1000.png)

Random real training images are shown next to random final fakes (these rows are not paired) in `outputs/comparison/real_vs_generated.png`.

## 6. Training stability and diversity

Section 4 is the stability evidence: whether losses stayed finite, how far epoch losses moved, and whether discriminator scores collapsed to 0 and 1. Early snapshots are expected to be noisy because batch-normalization running statistics and the generator both have little training behind them. Later columns of the milestone figure are the right place to judge whether structure improved. Loss moving down, by itself, is not that judgment.

Diversity is measured on the 1000 generated images. A classifier trained only on real training images assigns an estimated digit to each fake. The warning on those estimates is: Generated-sample labels and class frequencies are approximate estimates from a classifier trained only on the real MNIST training split. They are not ground truth. The classifier's real-test accuracy was 0.9901, so it is a strong reader of real digits and a weaker authority on distorted fakes. Frequencies below are estimates.

Baseline: the most common estimated digit was 9 (172 of 1000, 17.2%). The least common was 2 (64 images, 6.4%). All 10 digits appeared at least once among the 1000 estimated labels (10 distinct digits). Total variation against the real training frequencies was 0.123 (0 would mean the estimated frequencies match the real training frequencies exactly). Mean nearest-neighbor L2 distance on 256 generated images was 13.187, compared with 12.337 on 256 real training images. A smaller generated distance means those samples have closer copies. It is a diversity statistic, not a measure of whether a digit is drawn well.

Label smoothing: the most common estimated digit was 9 (167 of 1000, 16.7%). The least common was 2 (63 images, 6.3%). All 10 digits appeared at least once among the 1000 estimated labels (10 distinct digits). Total variation against the real training frequencies was 0.119 (0 would mean the estimated frequencies match the real training frequencies exactly). Mean nearest-neighbor L2 distance on 256 generated images was 13.681, compared with 12.337 on 256 real training images. A smaller generated distance means those samples have closer copies. It is a diversity statistic, not a measure of whether a digit is drawn well.

| Digit | Real train frequency | Baseline estimated count | Baseline estimated frequency | Smoothing estimated count | Smoothing estimated frequency |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 9.9% | 124 | 12.4% | 120 | 12.0% |
| 1 | 11.2% | 88 | 8.8% | 81 | 8.1% |
| 2 | 9.9% | 64 | 6.4% | 63 | 6.3% |
| 3 | 10.2% | 97 | 9.7% | 100 | 10.0% |
| 4 | 9.7% | 77 | 7.7% | 85 | 8.5% |
| 5 | 9.0% | 74 | 7.4% | 72 | 7.2% |
| 6 | 9.9% | 97 | 9.7% | 107 | 10.7% |
| 7 | 10.4% | 129 | 12.9% | 126 | 12.6% |
| 8 | 9.8% | 78 | 7.8% | 79 | 7.9% |
| 9 | 9.9% | 172 | 17.2% | 167 | 16.7% |

![Baseline estimated class distribution](outputs/baseline/class_distribution.png)

![Both runs against the real training distribution](outputs/comparison/class_distribution_comparison.png)

The fixed 64-image grids have their own estimated counts (not the 1,000-image sample). Baseline: [9, 6, 5, 4, 1, 3, 7, 10, 6, 13]. Label smoothing: [7, 5, 6, 4, 2, 3, 7, 11, 3, 16]. A 64-image grid can miss a digit by chance even when the larger sample contains it.

### Visual inspection of the saved figures

These notes were written by inspecting the PNG files from the seeded run, not by assuming a typical GAN result.

On the baseline milestone sheet (`outputs/baseline/milestone_comparison.png`), epoch 1 is speckled and the strokes are incomplete. By epoch 5 the same eight noise vectors have become recognizable digits, and from epoch 5 through epoch 20 each column keeps the same identity (a loop, a vertical stroke, an angular 2, an oval, an open 6, a 3, a 2, and a 7) while the edges tighten slightly. The loss curves are much flatter over that later stretch than the visual change from epoch 1 to epoch 5. The pictures improve most while the generator loss is falling quickly; after that, a small drift in loss does not describe a new kind of sample. That is the concrete reason these curves cannot be read as accuracy.

The baseline 64-image grid is not one repeated digit. Zeros, ones, threes, sevens, eights, and nines are easy to find. Fours are not: the classifier marks only one of those 64 cells as a 4, and several strokes sit between two classes (a 4-like shape that also reads as a 9, or a broken loop). Compared with the real 64-image reference, generated strokes are thicker and softer. Real MNIST digits in that grid are thinner, sharper, and more varied in slant. The eight random baseline fakes next to real digits in `outputs/comparison/real_vs_generated.png` show the same gap: the real row has a crisp 4 and a thin 1, while the generated row is blurrier, even when the digit is recognizable. Nothing in the 64-grid is an exact copy of its neighbor. The nearest-neighbor distance being slightly larger than the real subset agrees with that look: the failure mode here is soft, ambiguous strokes and an uneven class mix, not a sheet of identical images.

The label-smoothing 64-grid has the same overall look: recognizable digits, thick strokes, and a few ambiguous cells. On the shared noise vectors, the two runs do not draw the same digit in every column. The last three of the eight comparison cells are a 3, a 2, and a 7 in both rows. Earlier columns diverge (for example the baseline's open 0 and 6 versus a heavier loop and a 0 in the smoothing row). Smoothing does not remove the blur, and it does not fix the shortage of estimated 2s or the excess of estimated 9s. Those two estimated frequencies stay the outlier classes in both 1,000-image samples. Visually and on the saved distances, this single seed does not show a clear image-quality win for either target.

The conditional bonus sheet (`outputs/cgan/all_digits_grid.png`) does follow the requested label on most cells: each row is dominated by one digit, including the digit-7 row used for the required ten-example figure. Control is not perfect. A requested 7 in that row can close up and read as a 9, and a requested 5 can close into a 6. The ten digit-7 examples are mostly 7s, with at least one weaker sample that is easy to read as a different digit. Those misses are visible in the bonus figures; they are not a claim that conditioning failed.

## 7. Additional experiment

**Change.** Discriminator target on real images: 1.0 in the baseline, 0.9 in the experiment. Fake target stayed 0.0. Generator target stayed 1.0. Architecture, seed, learning rate, Adam betas, batch size, epoch count, latent size, and data normalization were unchanged. The fixed-noise tensors matched: `True`.

**Reason.** One-sided label smoothing (Salimans et al., 2016) lowers the discriminator's target on real images from 1.0 to 0.9 so it is penalized for becoming overconfident. Fake targets and the generator target stay unchanged, so only one training component moves.

**Comparison.** Sample sheets for both runs are in section 5. The side-by-side final samples are below, and the loss overlay is in section 4.

The smoothing discriminator loss sits higher than the baseline loss. Part of that gap is the target itself: with a real target of 0.9, binary cross-entropy is positive even when the discriminator outputs 0.9, and an output of 1.0 is penalized. The two discriminator losses are therefore not on an identical scale. A higher smoothing loss is not, by itself, a worse discriminator.

![Final fixed-noise samples, baseline versus label smoothing](outputs/comparison/baseline_vs_label_smoothing.png)

![Progress comparison across the required epochs](outputs/comparison/progress_baseline_vs_label_smoothing.png)

The total-variation distances are close (0.123 baseline, 0.119 smoothing). The baseline nearest-neighbor distance (13.187) is closer to the real distance (12.337) than the smoothing run's (13.681). Final-epoch discriminator loss was 0.6922 for the baseline and 0.8442 for smoothing; generator loss was 1.9604 and 1.9341. Those loss differences do not decide which images are better. The grids and the frequency table are the comparison.

**Conclusion.** On this single seed, label smoothing is a small change in the discriminator's real target. The loss table, the total-variation numbers, the nearest-neighbor distances, and the two image grids are the evidence for what that change did. A lower adversarial loss is not counted as a win. Repeating the pair of runs with other seeds would be required before treating the difference as a general result.

## 8. Limitations and possible improvements

The run uses one seed and 20 epochs. A second seed could move the class histogram even if the code is unchanged. Batch normalization makes each training step depend on the other images in the batch, and the saved samples are drawn in evaluation mode with running statistics, so they are not identical to a training-mode forward pass.

The sigmoid and binary cross-entropy can saturate. Predictions are clamped to `[1e-7, 1-1e-7]` only to avoid `log(0)`; the loss is still binary cross-entropy. No Fréchet Inception Distance or Inception Score is reported, because those metrics were not computed. Nearest-neighbor distance and total variation do not score visual quality.

The class histogram inherits the classifier's mistakes. If the generator draws a digit the classifier does not recognize, the bar chart records the guess, not the intended digit. There is no ground-truth label for a generated image.

Useful next steps would be several random seeds, a longer schedule, and a gradient-penalty or spectral-norm discriminator if the score plots show the discriminator pulling far ahead. The conditional model in the bonus section is the direct way to request a missing digit instead of hoping the unconditional generator covers it.

## 9. Conclusion

The baseline and the label-smoothing run both implement the assignment's GAN: a 100-dimensional noise input, 28x28 Tanh outputs, a LeakyReLU discriminator with a sigmoid probability, and an adversarial binary-cross-entropy loop that records both losses. Samples were saved from shared fixed noise at every epoch, including the required milestone figure. Each run produced a 64-image grid and a 1,000-image set. Estimated digit frequencies are explicitly classifier output, checked against a model whose real MNIST test accuracy was 0.9901.

The total-variation distances are close (0.123 baseline, 0.119 smoothing). The baseline nearest-neighbor distance (13.187) is closer to the real distance (12.337) than the smoothing run's (13.681). Final-epoch discriminator loss was 0.6922 for the baseline and 0.8442 for smoothing; generator loss was 1.9604 and 1.9341. Those loss differences do not decide which images are better. The grids and the frequency table are the comparison.

The figures to read with this conclusion are `outputs/comparison/baseline_vs_label_smoothing.png`, `outputs/comparison/loss_curves_comparison.png`, and `outputs/comparison/class_distribution_comparison.png`.

## Optional bonus: conditional GAN

This section is the optional bonus. It is not the controlled experiment. The conditional generator receives the same 100-dimensional noise plus a digit embedding, and the conditional discriminator receives the image plus a label map. Hyperparameters and the seed match the baseline, including real target 1.0. The architecture is necessarily different, which is why label smoothing — not the conditional model — is the one-component experiment above.

The required demonstration is ten samples of digit 7, saved at `outputs/cgan/digit_7_ten_examples.png`. The same ten noise vectors are shown across epochs in `outputs/cgan/digit_7_progress.png`. A 10-by-10 sheet with one requested digit per row is at `outputs/cgan/all_digits_grid.png`.

Conditional training took 15.5 minutes. Final-epoch discriminator loss was 1.1092 and generator loss was 1.1517. Batch losses were all finite.

![Ten conditional samples of the selected digit](outputs/cgan/digit_7_ten_examples.png)

![Conditional GAN loss by epoch](outputs/cgan/loss_curves_epoch.png)

## References

- Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A., and Bengio, Y. (2014). Generative Adversarial Nets.
- Radford, A., Metz, L., and Chintala, S. (2015). Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks.
- Salimans, T., Goodfellow, I., Zaremba, W., Cheung, V., Radford, A., and Chen, X. (2016). Improved Techniques for Training GANs.
- Mirza, M., and Osindero, S. (2014). Conditional Generative Adversarial Nets.
- LeCun, Y., Cortes, C., and Burges, C. J. C. The MNIST database of handwritten digits.
