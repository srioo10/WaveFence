# Re-testing MeanLip: the rules, written before the run

The first test (`e1_v2_gse_sli.json`) ranked 7 models by PGD accuracy at 4/255. Four of them scored 0%, and the other three
0.5, 1 and 2.5% of 200 images. So its rho of -0.79 (p = 0.035) comes from the order of 8 images. It also tried several scores
and reported the best one without correcting for that.

MeanLip has a second problem. It measures how much the raw outputs move, so dividing a model's outputs by 10 makes MeanLip
10 times lower and changes none of its predictions. Models trained in different ways have outputs of different sizes.

**The new test** (`experiments/e1_v3_meanlip.py`)

- 24 pretrained ImageNet models from torchvision, fixed in the script.
- 200 ImageNette validation images, seed 42.
- PGD, 10 steps, at 0.25/255, 0.5/255 and 1/255, weak enough that models differ. A model's robustness is its mean accuracy over the
  three, divided by its clean accuracy.
- Four scores, none of which runs an attack: MeanLip as shipped, MeanLip divided by the median gap between the two highest outputs
  (this cancels output size), the plain input-gradient norm of the loss, and clean accuracy.

**Pass rule.** A score "predicts robustness" if its Spearman rho with robustness is at least 0.5 in the expected direction and the 95%
bootstrap interval over models (10,000 resamples) excludes 0. MeanLip is only worth its cost if it passes and is at least as
strong as the gradient norm, which is far cheaper. If shipped MeanLip fails, the README and RobuScan stop calling it validated.

The test is run once. Whatever comes out goes in the README.
