# CV1 image-detection model comparison (2026-12-15)

These are **validation-set exploratory results**. Source data are the nine 1,000-row prediction CSV files in Google Drive school account, collected in `GenImage_processed/model_comparison_20261215`.

Dataset: `CV_test` 1,000 images (Real 500, BigGAN 250, SD V1.4 250). Labels: Real=0, Fake=1. The files are aligned by `image_id`, and all 9 sources pass uniqueness, ID, and true-label checks.

- `overall_metrics.csv`: Accuracy, Fake-class F1 and confusion counts by model / condition.
- `generator_metrics.csv`: Per-generator accuracy in each condition.
- `pairwise_complementarity.csv`: Pairwise correct/wrong contingency, pair Oracle upper bound and prediction disagreement.
- `three_model_patterns.csv`: Three-model correctness mask (order ResNet, ViT, FFT), including generator breakdown.
- `ensemble_methods.csv`: Majority voting and naive mean probabilities vs three-model Oracle upper bound.
- `critical_cases.csv`: Per-image records with exactly 0 or 1 correct model, across all conditions.
- `per_image_{original,jpeg50,resize112}.csv`: Aligned model predictions and confidence per image.

## Summary

| Model | Original | JPEG50 | Resize112 |
|---|---:|---:|---:|
| ResNet-18 | 92.7% | 81.5% | 52.1% |
| ViT-B/16 | 96.1% | 61.8% | 52.9% |
| FFT-CNN | 71.7% | 65.7% | 50.0% |

Original: 675 all correct, 271 two correct, 38 one correct, 16 all wrong. The three-model Oracle upper bound is 98.4%, compared with the best single model ViT at 96.1%. Naive majority voting on original is 94.6%; mean-probability ResNet+ViT is 96.6%. On JPEG50, mean-probability ResNet+FFT is 85.6%, vs ResNet alone 81.5%. Resize112 gives all-model-shared errors on 450 images, all Real.

**CAUTION:** `CV_test` was also used for validation and selecting the checkpoint. These are not untouched final-test results. Oracle is an unrealizable perfect-selector ceiling. Simple average-probability ensembles were **explored on the validation set**; do not report their accuracy as an independent unbiased test. Do not conclude that a specific feature caused model failure without an image/pixel-level test.

**Definitions:** Accuracy=(TP+TN)/N; Fake F1=2TP/(2TP+FP+FN); Correctness mask `resnet,vit,fft` contains 1 for correct, 0 for wrong; pairwise Oracle=(both+onlyA+onlyB)/N; three-model Oracle=(N-all_wrong)/N. JPEG50=image encoded with JPEG quality 50; Resize112=resize to 112x112 and restore to 224x224.

GitHub branch is a review branch: do not merge this into default without teammate review. Source links listed in Notion notes and the Google Drive folder.
