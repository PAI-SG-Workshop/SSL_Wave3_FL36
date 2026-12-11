# SSL_Wave3_FL36

**PAI-SG SSL / SemiSL Wave 3: 19 more self- and semi-supervised methods on FashionLetters36**

Part of the *Physical AI* reference series of the **Statera Working Group**. Wave 3 of the study that started with
[SSL_Wave1_FL36](https://github.com/Statera-Workshop/SSL_Wave1_FL36) (6 SSL methods) and
[SemiSL_Wave2_FL36](https://github.com/Statera-Workshop/SemiSL_Wave2_FL36) (5 semi-supervised methods). Same data,
splits, backbone and evaluation code; each new method also has a repository of its own (below).

## Tracks and repositories

| Track | Methods | Protocol | Status |
| --- | --- | --- | --- |
| G - graph / classical on frozen SSL features | Label Propagation, Label Spreading, GCN, Co-Training, Tri-Training, SS-GMM EM, Seeded K-Means | 5 feature sets x 1 / 5 / 10 % labels x 3 seeds, CPU | done |
| C - semi-supervised classification | Pi-Model, VAT, UDA, MixMatch, ReMixMatch, FreeMatch, SoftMatch | Crop36, 10 % labels, from scratch, 10k steps (one run per method) | done |
| S - self-supervised pre-training | MoCo v2+, SwAV, DenseCL, DINO with the collapse fixes | 50 epochs, kNN / probe (one run per method) | done |
| D - semi-supervised detection | Dense Teacher style, Soft Teacher style (CenterNet) | FL36, 10 % labels, Barlow Twins init, 30 epochs (one run per mode) | done |

Track G repositories: [SemiSL_Graph_LabelPropagation](https://github.com/Statera-Workshop/SemiSL_Graph_LabelPropagation)
(LP, LS), [SemiSL_Graph_GCN](https://github.com/Statera-Workshop/SemiSL_Graph_GCN),
[SemiSL_MultiView_CoTraining](https://github.com/Statera-Workshop/SemiSL_MultiView_CoTraining),
[SemiSL_MultiView_TriTraining](https://github.com/Statera-Workshop/SemiSL_MultiView_TriTraining),
[SemiSL_Generative_GMM_EM](https://github.com/Statera-Workshop/SemiSL_Generative_GMM_EM) (SS-GMM EM, Seeded K-Means).
Track C repositories: [SemiSL_Consistency_PiModel](https://github.com/Statera-Workshop/SemiSL_Consistency_PiModel), [SemiSL_Consistency_VAT](https://github.com/Statera-Workshop/SemiSL_Consistency_VAT), [SemiSL_Consistency_UDA](https://github.com/Statera-Workshop/SemiSL_Consistency_UDA), [SemiSL_Consistency_FreeMatch](https://github.com/Statera-Workshop/SemiSL_Consistency_FreeMatch), [SemiSL_Consistency_SoftMatch](https://github.com/Statera-Workshop/SemiSL_Consistency_SoftMatch), [SemiSL_Hybrid_MixMatch](https://github.com/Statera-Workshop/SemiSL_Hybrid_MixMatch), [SemiSL_Hybrid_ReMixMatch](https://github.com/Statera-Workshop/SemiSL_Hybrid_ReMixMatch).
Track S repositories: [SSL_Contrastive_MoCo](https://github.com/Statera-Workshop/SSL_Contrastive_MoCo), [SSL_Clustering_SwAV](https://github.com/Statera-Workshop/SSL_Clustering_SwAV), [SSL_Dense_DenseCL](https://github.com/Statera-Workshop/SSL_Dense_DenseCL), [SSL_Distillation_DINO](https://github.com/Statera-Workshop/SSL_Distillation_DINO) (v1.1).
Track D repositories: [SemiSL_Detection_DenseTeacher](https://github.com/Statera-Workshop/SemiSL_Detection_DenseTeacher), [SemiSL_Detection_SoftTeacher](https://github.com/Statera-Workshop/SemiSL_Detection_SoftTeacher).

## Track G results (Crop36 test top-1)

Frozen ResNet-18 features of the 26,716 train / 6,699 test Crop36 crops (BN re-estimated on the train crops,
L2-normalised); labeled = the crops of the labeled images of the Wave 2 nested splits (1 % = 258 crops, 5 % = 1,340,
10 % = 2,653); test crops are unlabeled graph / EM nodes, their labels used only for the score. Seeded methods: mean
of seeds 777 / 778 / 779 (range in brackets).

**VICReg 200 features** (Barlow Twins 200 and SimCLR 200 in `results/graph/g_sweep/summary.md` and the per-method
repositories)

| Method | 1 % | 5 % | 10 % |
| --- | --- | --- | --- |
| kNN (labeled only, k 10) | 0.605 | 0.807 | 0.850 |
| Label Propagation | 0.760 | 0.848 | 0.868 |
| Label Spreading | 0.744 | 0.829 | 0.855 |
| GCN | 0.794 (0.012) | 0.874 (0.003) | 0.886 (0.002) |
| Tri-Training | 0.718 (0.005) | 0.843 (0.003) | 0.857 (0.000) |
| SS-GMM EM | 0.702 | 0.707 | 0.718 |
| Seeded K-Means | 0.636 | 0.632 | 0.629 |
| Co-Training (Barlow + VICReg) | 0.757 (0.005) | 0.853 (0.001) | 0.876 (0.001) |

**Random-init features**

| Method | 1 % | 5 % | 10 % |
| --- | --- | --- | --- |
| kNN (labeled only, k 10) | 0.209 | 0.388 | 0.454 |
| Label Propagation | 0.104 | 0.345 | 0.453 |
| Label Spreading | 0.311 | 0.423 | 0.481 |
| GCN | 0.350 (0.013) | 0.463 (0.015) | 0.484 (0.010) |
| Tri-Training | 0.205 (0.005) | 0.337 (0.002) | 0.396 (0.001) |
| SS-GMM EM | 0.286 | 0.325 | 0.351 |
| Seeded K-Means | 0.196 | 0.241 | 0.237 |

**Supervised features** (backbone trained on all Crop36 labels: an upper reference)

| Method | 1 % | 5 % | 10 % |
| --- | --- | --- | --- |
| kNN (labeled only, k 10) | 0.851 | 0.929 | 0.930 |
| Label Propagation | 0.904 | 0.926 | 0.931 |
| Label Spreading | 0.905 | 0.923 | 0.927 |
| GCN | 0.928 (0.001) | 0.932 (0.001) | 0.933 (0.000) |
| Tri-Training | 0.908 (0.006) | 0.926 (0.001) | 0.928 (0.002) |
| SS-GMM EM | 0.926 | 0.926 | 0.927 |
| Seeded K-Means | 0.909 | 0.910 | 0.910 |

- With SSL features the graph methods help most when labels are scarce: at 1 % GCN gains +0.19 and Label
  Propagation +0.16 over labeled-only kNN on VICReg features; at 10 % the gain is +0.02 to +0.04.
- The feature set matters more than the method: on random features every method stays below 0.49, on the
  supervised features all are at 0.85-0.93 already with 1 % labels.
- Label Propagation's hard clamping fails on random features at 1 % (0.104, below kNN); Label Spreading and GCN do not.
- Co-Training with Barlow Twins + VICReg views does not beat a GCN on one view; SS-GMM EM and Seeded K-Means stay at
  the cluster quality of the features (0.63-0.72 and 0.57-0.64 on SSL features at every ratio).

## Track C results (Crop36 test top-1, 10 % labels, from scratch)

Same data, labeled split (10 % of the images = 2,653 labeled crops), ResNet-18, optimiser, 10k steps, seed 777 and
evaluation as the Wave 2 runs in [SemiSL_Wave2_FL36](https://github.com/Statera-Workshop/SemiSL_Wave2_FL36); method
hyper-parameters from USB (details in `code/semisl_cls.py`). Wave 3 records the online model next to the EMA
(0.999) model that Wave 2 reported; the Wave 2 rows are EMA.

| Method | top-1 online | top-1 EMA | macro F1 online | minutes (RTX 4070 Laptop) |
| --- | --- | --- | --- | --- |
| [Pi-Model](https://github.com/Statera-Workshop/SemiSL_Consistency_PiModel) | 0.898 | 0.873 | 0.897 | 7 |
| [VAT](https://github.com/Statera-Workshop/SemiSL_Consistency_VAT) | 0.903 | 0.899 | 0.901 | 11 |
| [UDA](https://github.com/Statera-Workshop/SemiSL_Consistency_UDA) | 0.918 | 0.921 | 0.915 | 64 |
| [FreeMatch](https://github.com/Statera-Workshop/SemiSL_Consistency_FreeMatch) | 0.918 | 0.917 | 0.917 | 36 |
| [SoftMatch](https://github.com/Statera-Workshop/SemiSL_Consistency_SoftMatch) | 0.917 | 0.917 | 0.916 | 36 |
| [MixMatch](https://github.com/Statera-Workshop/SemiSL_Hybrid_MixMatch) | 0.919 | 0.915 | 0.916 | 10 |
| [ReMixMatch](https://github.com/Statera-Workshop/SemiSL_Hybrid_ReMixMatch) | 0.928 | 0.928 | 0.927 | 19 |
| Wave 2 supervised (labeled only) | - | 0.873 | - | - |
| Wave 2 FixMatch | - | 0.919 | - | - |
| Wave 2 FlexMatch | - | 0.913 | - | - |

One run per method: these numbers show that each method works in this setting; they are not a ranking. Minutes are
wall-clock; the UDA run shared the GPU with another job for most of its time. Per-run files: `results/cls/` (result JSON with the EMA curve and the
pseudo-label diagnostics, log).

## Track S results (Crop36, after 50 epochs of SSL on FL36)

Same data, views, batch, schedule, evaluation code and seed as the Wave 1 runs in
[SSL_Wave1_FL36](https://github.com/Statera-Workshop/SSL_Wave1_FL36); recipes from the solo-learn CIFAR configs
(DenseCL from the paper). kNN (k 20) and linear probe after BN re-estimation on the train crops (`code/final_eval.py`).

| Backbone (50 epochs) | Crop36 kNN (BN re-est.) | linear probe top-1 | probe macro F1 | training hours |
| --- | --- | --- | --- | --- |
| [MoCo v2+](https://github.com/Statera-Workshop/SSL_Contrastive_MoCo) | 0.799 | 0.878 | 0.876 | 0.35 |
| [SwAV](https://github.com/Statera-Workshop/SSL_Clustering_SwAV) | 0.710 | 0.857 | 0.855 | 0.29 |
| [DenseCL](https://github.com/Statera-Workshop/SSL_Dense_DenseCL) | 0.757 | 0.862 | 0.860 | 0.31 |
| [DINO with the Wave 3 fixes](https://github.com/Statera-Workshop/SSL_Distillation_DINO) | 0.706 | 0.762 | 0.761 | 0.35 |
| Wave 1 random init | 0.642 | 0.605 | - | - |
| Wave 1 SimCLR | 0.844 | 0.890 | - | - |
| Wave 1 VICReg | 0.871 | 0.905 | - | - |
| Wave 1 Barlow Twins | 0.867 | 0.896 | - | - |
| Wave 1 DINO (collapsed) | 0.708 | 0.754 | - | - |

One run per method: the numbers show that each method trains in this setting, not a ranking. MoCo v2+ is the
highest of the four (kNN 0.799, probe 0.878) but below SimCLR, VICReg and Barlow Twins; SwAV and DenseCL are lower
on kNN (0.710, 0.757), while their probes (0.857, 0.862) are within 0.035 of SimCLR's 0.890. DINO with the Wave 3 fixes (fewer prototypes, teacher-temperature warm-up, gradient clipping) still collapses
to a near-uniform teacher output (details in [SSL_Distillation_DINO](https://github.com/Statera-Workshop/SSL_Distillation_DINO) v1.1).
Per-run files: `results/ssl/`.

## Track D results (FL36 test mAP50)

CenterNet ResNet-18 from Barlow Twins 200 epochs, 10 % labeled images (410), the other train images unlabeled; same
updates, burn-in, EMA, pseudo threshold and evaluation as the Wave 2 Unbiased-Teacher-style runs in
[SemiSL_Detection_UnbiasedTeacher](https://github.com/Statera-Workshop/SemiSL_Detection_UnbiasedTeacher); only the
unsupervised loss differs (`code/semisl_det_v3.py --mode dense / soft`).

| Run (FL36, 10 % labels, Barlow Twins 200 init) | teacher mAP50 | student mAP50 | pseudo boxes / image | pseudo precision | pseudo recall | minutes |
| --- | --- | --- | --- | --- | --- | --- |
| [Dense Teacher style](https://github.com/Statera-Workshop/SemiSL_Detection_DenseTeacher), 30 epochs, burn-in 30 % | 0.703 | 0.699 | 6.17 | 0.679 | 0.689 | 85 |
| [Soft Teacher style](https://github.com/Statera-Workshop/SemiSL_Detection_SoftTeacher), 30 epochs, burn-in 30 % | 0.788 | 0.784 | 6.18 | 0.763 | 0.776 | 87 |
| Wave 2 labeled only, 30 epochs | 0.771 | - | - | - | - | - |
| Wave 2 Unbiased Teacher style (v2), 30 epochs, burn-in 30 % | 0.778 | - | - | - | - | - |
| Wave 2 Unbiased Teacher style (v2), 90 epochs, burn-in 60 % | 0.821 | - | - | - | - | - |

One run per mode. The Soft Teacher style weighting is 0.010 above the Wave 2 Unbiased-Teacher-style run of the
same budget (repeated Wave 2 runs differed by up to 0.008, so this is not yet a confirmed gain); the Dense Teacher
style distillation is 0.068 below the labeled-only baseline at 30 epochs. Per-run files: `results/det/` (pseudo-label
precision / recall against the unlabeled ground truth are logged, never trained on).

## Code

| File | Content |
| --- | --- |
| `code/graph_semisl.py` | Track G: feature extraction and the seven graph / classical methods |
| `code/semisl_cls.py` | Wave 2 file + the seven Track C methods (`--method`); Wave 2 methods unchanged |
| `code/ssl_train_ext.py` | Wave 1 file + MoCo v2+, SwAV, DenseCL, DINO-fix (`--method`); SimSiam / Barlow Twins unchanged |
| `code/semisl_det_v3.py` | `semisl_det_v2.py` + `--mode dense / soft` (generated by `code/tools/make_det_v3.py`) |
| `code/ssl_train.py`, `knn_diag.py`, `final_eval.py`, `make_label_splits.py`, `queue_runner.sh` | Wave 1 / 2 files (`final_eval.py`: 4 more backbones in its list) |
| `code/wave3_tests.py`, `smoke_all.sh` | unit tests of every new loss / operation against its paper definition, CPU smoke |
| `code/gpu_wait.sh`, `jobs_wave3_min.txt` | queue jobs of the runs (every GPU job waits for a free GPU) |
| `code/tools/` | generators of `semisl_cls.py`, `ssl_train_ext.py` and `semisl_det_v3.py` from the Wave 1 / 2 files (exact replacements) |

Protocol notes for all tracks: same data, splits and evaluation code as Waves 1 and 2; last step / epoch reported;
deviations from the original papers or reference code are marked `[Unified]` in the code. Third-party code:
[THIRD_PARTY.md](THIRD_PARTY.md) (USB and solo-learn MIT notices in `licenses/`).
