"""Build the Wave 3 ssl_train_ext.py: the Wave 1 file unchanged + MoCo v2+, SwAV, DenseCL, DINO-fix (from the Wave 3
block file ssl_w3_block.py) + an optimizer wrapper with per-step hooks + main() with the CPU smoke.
    python make_ssl_train_ext_w3.py <Wave 1 ssl_train_ext.py> <ssl_w3_block.py> ssl_train_ext.py
"""
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text()
block = Path(sys.argv[2]).read_text()
dst = Path(sys.argv[3])
DOC = '''
Wave 3 (Track S) adds four more methods the same way (solo-learn CIFAR recipes; DenseCL written from the paper):
    moco     MoCo v2+: projector 512-2048-256, queue 32,768, t 0.2, symmetric loss, EMA tau 0.99 -> 1,
             SGD lr 0.3 momentum 0.9 wd 1e-4, symmetric_weak aug
    swav     projector 512-2048(BN)-128, 3,000 prototypes (weight-normalised), t 0.1, Sinkhorn 3 iterations eps 0.05,
             queue 3,840 from epoch round(0.05 x epochs) [Unified] (solo-learn: 50 of 1,000), prototypes frozen
             2 epochs, LARS lr 0.6 wd 1e-6, symmetric aug
    densecl  MoCo v2 global branch + dense branch (1x1 conv 512-2048-256 on the 3 x 3 layer4 map), positive = key
             cell with the highest backbone-feature cosine, dense queue of mean-pooled keys, 0.5 / 0.5, t 0.2,
             queues 32,768, tau 0.99, SGD lr 0.3 wd 1e-4, symmetric_weak aug
    dinofix  ssl_train.DINO with the Wave 3 fixes for the Wave 1 head collapse (loss = ln 4096): 256 prototypes,
             teacher temperature 0.04 -> 0.07 over the first 30 % of epochs, gradient clipping 3.0 per parameter;
             last layer frozen in epoch 1, LARS lr 0.3 wd 1e-6, EMA 0.9995, asymmetric aug
Wave 3 diagnostics (one "diag epoch" line per epoch in the ssl log): swav assignment entropy, densecl global / dense
loss, dinofix teacher temperature / entropy / prototypes used.

    PHYSICAL_AI_ROOT=~/SSL_Wave3 python ssl_train_ext.py --method moco --epochs 50 --workers 8
    python ssl_train_ext.py --method moco --cpu-smoke --tag smoke_s_moco          # 3 CPU steps, no GPU
"""
'''
R = [
    ("    python ssl_train_ext.py --method simsiam --epochs 50 --workers 2 --gate-margin -1 --knn-every 10\n\"\"\"\n",
     "    python ssl_train_ext.py --method simsiam --epochs 50 --workers 2 --gate-margin -1 --knn-every 10\n" + DOC),
    ("import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\nimport ssl_train as S\n",
     "import argparse\nimport copy\nimport json\nimport math\nimport os\nimport sys\nimport time\nfrom pathlib import Path\n\n"
     "if \"--cpu-smoke\" in sys.argv:\n    os.environ.setdefault(\"PHYSICAL_AI_ROOT\", str(Path.home() / \"SSL_Wave1\"))\n\n"
     "import torch                                            # noqa: E402\nimport torch.nn as nn                                   # noqa: E402\n"
     "import torch.nn.functional as F                         # noqa: E402\n\nimport ssl_train as S                                   # noqa: E402\n"),
    ("S.MODELS[\"simsiam\"] = SimSiam\nS.MODELS[\"barlow\"] = BarlowTwins\nS.LARS = make_optimizer          # ssl_train.main() builds its optimizer through this name\n\nif __name__ == \"__main__\":\n    S.main()\n",
     "S.MODELS[\"simsiam\"] = SimSiam\nS.MODELS[\"barlow\"] = BarlowTwins\nS.LARS = make_optimizer          # ssl_train.main() builds its optimizer through this name\n\n\n"
     + block),
]
for old, new in R:
    n = src.count(old)
    if n != 1:
        raise SystemExit(f"pattern found {n} times:\n{old[:200]}")
    src = src.replace(old, new)
dst.write_text(src)
print(f"wrote {dst}")
