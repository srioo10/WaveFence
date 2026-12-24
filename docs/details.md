# WaveFence in detail

## MeanLip

Take an image, add a tiny bit of noise from one frequency band only, and see how far the classifier's output moves. Do that for every band and average. That average is MeanLip. A calm model has a low one.

The 24 ImageNet models, the images, the attack strengths and the pass rule were written down before the run ([PREREG_meanlip.md](PREREG_meanlip.md)), and it was run once (`results/evaluation/e1_v3_meanlip.json`). The rank correlation with accuracy under attack is -0.93, with a 95% interval of -0.97 to -0.80. It replaces an earlier test on 7 models that was too small to mean much.

It was tested with weak attacks (up to 1/255). Stronger ones take every one of these models to about zero and leave nothing to rank.

## The three CIFAR-10 models

ResNet18, attacked with PGD at 8/255:

| Model | Right on clean images | Right under attack | MeanLip |
|---|---|---|---|
| normal training | 92.1% | 0.0% | 0.227 |
| adversarial training (PGD) | 78.0% | 48.3% | 0.036 |
| adversarial training (LAT) | 77.2% | 47.8% | 0.032 |

RobuScan's grades come from these: A up to 0.04, B up to 0.08, C below 0.2, F from there. The borders between the known models are a judgement call.

## The denoiser (PCSD)

It sits in front of a classifier and cleans the image, using the image's own frequency profile. In front of an adversarially trained model it lifts accuracy on attacked CIFAR-10 images from 48.5% to 78.8% (best of 10 epochs, `results/evaluation/e4_ablation_pcsd.json`). The attacker didn't know about the denoiser. One who does is a harder test, and that hasn't been run.

The gain comes from the loss. Training the denoiser with the classifier's loss instead of the pixel loss takes it from +12.7 to +30.2 points. A plain DnCNN trained the same way reaches +30.7, so the special architecture adds nothing here.

## Training and experiments

These need a GPU to finish in reasonable time.

```bash
python -m caat.evaluate --checkpoint checkpoints/resnet18_cifar10_pgd_at.pth --name PGD-AT
python -m pcsd.train_pcsd --model pcsd --epochs 20
python -m experiments.e1_v2_gse_sli --n_images 200
```

Data, checkpoints and results are kept next to the code. Set `WAVEFENCE_ROOT` to keep them somewhere else. Datasets and weights are not in git.

## Folders

```text
caat/          classifiers, attacks, the score, training and evaluation
pcsd/          the denoiser
robuscan/      the scanner
experiments/   experiment runners and plots
results/       saved scores as JSON
reports/       the full write-up
```

`results/` also holds an earlier line of work (PRI/VCI scores, CAAT models), and the [report](../reports/dip_combined_report.pdf) separates the two. The report was written before the 24-model test, so it still has the older, weaker number.
