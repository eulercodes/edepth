# Literature and how it shaped the design

A short map from the research to the code. Papers are listed at the end.

## Where the field is

Monocular depth is ill-posed: one image is consistent with many scenes. Modern systems handle that in two ways.

1. **Relative (affine-invariant) depth** - predict depth up to an unknown scale and shift per image, trained on large
   mixed datasets with scale-shift-invariant losses (MiDaS). This is what generalises zero-shot. Depth Anything V1/V2
   pushed it with DINOv2 encoders, large pseudo-labelled corpora (V1) and synthetic ground truth with a teacher-student
   scheme (V2).
2. **Metric depth** - predict absolute depth in metres, usually by fine-tuning a strong relative model on a
   specific sensor/domain (BTS, AdaBins, ZoeDepth), or by canonicalising camera intrinsics (Metric3D, UniDepth,
   Depth Pro). Metric depth is tied to the camera; it transfers across cameras only if intrinsics are modelled.

Newer work keeps the same ingredients (a large pretrained ViT, a DPT-style or similarly simple decoder) and changes
data, targets and training: diffusion-based priors (Marigold), joint geometry prediction (Depth Anything 3), focal-length
estimation (Depth Pro, UniDepth). edepth deliberately stays at the "ViT encoder + DPT decoder" baseline that the best of
these build on.

## Decisions traced to papers

| Decision | Source | Where |
|---|---|---|
| ViT tokens -> *Reassemble* to 4 strides -> RefineNet fusion -> head | DPT (Ranftl 2021); RefineNet (Lin 2017) | `models/decoder.py` |
| Readout "project": concat [CLS] to each token, Linear + GELU | DPT | `Reassemble` |
| Taps at evenly spaced blocks ending at the last | DPT / Depth Anything configs | `default_out_indices` |
| DINOv2 encoder, 14-pixel patches, any resolution via position-embedding interpolation | DINOv2 (Oquab 2023); Depth Anything | `models/encoder.py` |
| Relative model predicts **disparity**, trained with median/MAD-normalised L1 | MiDaS (Ranftl 2022); Depth Anything V1/V2 L_ssi | `ScaleShiftInvariantLoss` |
| Multi-scale gradient matching on the aligned residual | MiDaS Eq. 11; Depth Anything L_gm (weight 2.0 relative to L_ssi) | `GradientMatchingLoss`, default `gm: 2.0` |
| Optional trimmed L1 (ignore worst fraction of pixels) | MiDaS (20 %); Depth Anything pseudo-labels (10 %) | `loss.ssi_trim` |
| Metric loss: `alpha*sqrt(mean g^2 - lambda mean(g)^2)`, lambda 0.85, alpha 10 | Eigen 2014; BTS (Lee 2019); AdaBins | `SiLogLoss` |
| Metric depth bounded by a sigmoid over `[min, max]` | BTS / AdaBins / Depth Anything metric head | `EDepth._activate` |
| Log-uniform depth range for the sigmoid | log-depth parameterisations in AdaBins / ZoeDepth bin designs | `depth_param="log"` |
| Encoder LR = 0.1 x decoder LR | Depth Anything fine-tuning recipe (5e-6 vs 5e-5) | `optim.encoder_lr_mult` |
| Disparity-space least-squares alignment before metrics | MiDaS / Depth Anything zero-shot protocol | `metrics.relative_to_depth` |
| Eigen / Garg crops, depth caps (NYU 10 m, KITTI 80 m) | Eigen 2014; Garg 2016 | `metrics.eval_crop_mask` |
| SiLog metric = 100 x sqrt(var of log error) | KITTI benchmark | `metrics.depth_metrics` |
| Horizontal flip only for TTA and augmentation | gravity prior; standard practice | `Predictor`, `TrainTransform` |
| No rescaling augmentation for metric training | metric depth depends on focal length (Metric3D, UniDepth) | `configs/*metric*.yaml` |

## What edepth does *not* do (and the literature suggests)

- **Large-scale mixed-dataset training.** The strength of MiDaS / Depth Anything comes mostly from data, not the
  architecture. A fine-tune on one dataset will not match them zero-shot.
- **Teacher-student distillation with synthetic labels** (Depth Anything V2).
- **Camera-aware metric depth** (focal length conditioning or canonical camera space).
- **Edge-preserving refinement / diffusion priors** (Marigold) and **temporal consistency** for video.

These are the honest next steps for anyone who wants state of the art, and are listed on the roadmap.

## References

1. R. Ranftl, A. Bochkovskiy, V. Koltun. *Vision Transformers for Dense Prediction.* ICCV 2021. arXiv:2103.13413
2. R. Ranftl, K. Lasinger, D. Hafner, K. Schindler, V. Koltun. *Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-shot Cross-dataset Transfer.* TPAMI 2022. arXiv:1907.01341
3. M. Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision.* 2023. arXiv:2304.07193
4. L. Yang et al. *Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data.* CVPR 2024. arXiv:2401.10891
5. L. Yang et al. *Depth Anything V2.* NeurIPS 2024. arXiv:2406.09414
6. *Depth Anything 3.* 2025. arXiv:2511.10647
7. D. Eigen, C. Puhrsch, R. Fergus. *Depth Map Prediction from a Single Image using a Multi-Scale Deep Network.* NeurIPS 2014. arXiv:1406.2283
8. J. H. Lee et al. *From Big to Small: Multi-Scale Local Planar Guidance for Monocular Depth Estimation (BTS).* 2019. arXiv:1907.10326
9. S. F. Bhat, I. Alhashim, P. Wonka. *AdaBins: Depth Estimation using Adaptive Bins.* CVPR 2021. arXiv:2011.14141
10. S. F. Bhat et al. *ZoeDepth: Zero-shot Transfer by Combining Relative and Metric Depth.* 2023. arXiv:2302.12288
11. I. Laina et al. *Deeper Depth Prediction with Fully Convolutional Residual Networks.* 3DV 2016. arXiv:1606.00373
12. R. Garg et al. *Unsupervised CNN for Single View Depth Estimation: Geometry to the Rescue.* ECCV 2016. arXiv:1603.04992
13. G. Lin et al. *RefineNet: Multi-Path Refinement Networks for High-Resolution Semantic Segmentation.* CVPR 2017. arXiv:1611.06612
14. C. Godard et al. *Unsupervised Monocular Depth Estimation with Left-Right Consistency.* CVPR 2017. arXiv:1609.03677
15. W. Yin et al. *Metric3D: Towards Zero-shot Metric 3D Prediction from A Single Image.* ICCV 2023. arXiv:2307.10984
16. L. Piccinelli et al. *UniDepth: Universal Monocular Metric Depth Estimation.* CVPR 2024. arXiv:2403.18913
17. A. Bochkovskii et al. *Depth Pro: Sharp Monocular Metric Depth in Less Than a Second.* 2024. arXiv:2410.02073
18. B. Ke et al. *Repurposing Diffusion-Based Image Generators for Monocular Depth Estimation (Marigold).* CVPR 2024. arXiv:2312.02145

> Implementation details that are attributed to papers above (loss weights, learning-rate ratios, tap layers) were
> checked against the papers where they were accessible and otherwise reflect common public implementations; consult
> the originals before citing a number.
