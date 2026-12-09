# Third-party code and data

| Component | Use here | License |
| --- | --- | --- |
| [USB - Unified Semi-supervised Learning Benchmark](https://github.com/microsoft/Semi-supervised-learning) (Microsoft) | default hyper-parameters of the classification methods in `code/semisl_cls.py` (Pi-Model, VAT, UDA, MixMatch, ReMixMatch, FreeMatch, SoftMatch, and the Wave 2 methods); the BN freeze of unlabeled forwards, the FreeMatch / SoftMatch hooks and the VAT / MixMatch helpers follow its code | MIT |
| [solo-learn](https://github.com/vturrisi/solo-learn) | LARS (`code/ssl_train.py`, ported), CIFAR recipe values of MoCo v2+, SwAV and DINO, Sinkhorn-Knopp, MoCo queue (`code/ssl_train_ext.py`) | MIT |
| Pi-Model (Laine & Aila 2017), VAT (Miyato et al. 2018), UDA (Xie et al. 2020), MixMatch (Berthelot et al. 2019), ReMixMatch (Berthelot et al. 2020), FreeMatch (Wang et al. 2023), SoftMatch (Chen et al. 2023), MoCo v2 (Chen et al. 2020), SwAV (Caron et al. 2020), DenseCL (Wang et al. 2021), DINO (Caron et al. 2021), Dense Teacher (Zhou et al. 2022), Soft Teacher (Xu et al. 2021) | algorithms re-implemented from the papers (DenseCL, Dense Teacher and Soft Teacher without copying code) | - |
| Label Propagation, Label Spreading, GCN, Co-Training, Tri-Training, Seeded K-Means, semi-supervised Gaussian-mixture EM | see `code/graph_semisl.py`; LP / LS through scikit-learn | - |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn), [SciPy](https://github.com/scipy/scipy) | graph and classical methods (library calls) | BSD-3-Clause |
| [OD_Image_1-Stage_CenterNet](https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet) | CenterNet model, loss, data pipeline, PreciseBN, evaluation (imported by `code/semisl_det_v3.py`, not copied) | see that repository |
| [torchvision](https://github.com/pytorch/vision) | ResNet-18, box_iou | BSD-3-Clause |
| [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), [EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) | glyphs of FashionLetters36 | MIT / NIST terms of use |

All weights in the Releases of the Wave 3 repositories were trained from scratch by the Working Group on
FashionLetters36 only.
