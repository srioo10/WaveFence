# WaveFence

**Tells you how easy an image classifier is to fool, without attacking it.**

Change an image a little, too little for you to notice, and some classifiers change their answer. WaveFence measures how strongly a model reacts to changes like that and turns it into one score, called MeanLip. Lower is safer.

## Try it

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/robuscan-dark.png">
  <img src="figures/robuscan-light.png" width="800" alt="RobuScan's report on a normally trained ResNet18: grade F, easy to fool. Its score of 0.27 sits next to the undefended model, far from the adversarially trained ones, and it reacts mostly to fine texture.">
</picture>

This is RobuScan, the scanner that comes with it. Give it a CIFAR-10 ResNet18 and it grades it in about half a minute.

You need Python 3.10 or newer.

```bash
git clone https://github.com/srioo10/WaveFence.git
cd WaveFence
python -m venv .venv && source .venv/bin/activate
pip install -e .
robuscan                    # opens on http://127.0.0.1:7860
wavefence densenet169       # scores any torchvision model against 24 others
```

The first start downloads test images: 170 MB for `robuscan`, 340 MB for `wavefence`.

## Does the score mean anything?

I scored 24 ImageNet models, from AlexNet to ViT, and attacked them all afterwards. The score had put them in nearly the same order as the attacks did (rank correlation -0.93, where -1 is perfect). The usual shortcut, the size of the gradient, got -0.60.

![Two scatter plots of 24 models. With MeanLip the dots fall along a tight curve, with the plain gradient norm they are scattered](figures/meanlip.png)

## There's also a denoiser

It cleans an image before the classifier sees it. On attacked CIFAR-10 images it took a hardened model from 48.5% right to 78.8%, against an attacker who didn't know it was there.

## Limits

- The score compares models. It doesn't prove that one is safe.
- Only compare models that see the same images at the same size.
- RobuScan's grades rest on three models I trained and attacked.

[More detail](docs/details.md) · [Full report (PDF)](reports/dip_combined_report.pdf) · Sister project: [Blind-Spectral-Defense](https://github.com/srioo10/Blind-Spectral-Defense)

MIT licence. By Sooraj S.
