"""Build semisl_det_v3.py from semisl_det_v2.py by exact replacements (each must match exactly once)."""
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text()
dst = Path(sys.argv[2])
blk = Path(sys.argv[3]).read_text()       # det_losses_block.py: the [v3] losses, inlined below
blk = blk[blk.index("import math"):]

R = [
    ("semisl_det_v2.py - Wave 2-C v2: semi-supervised CenterNet on FashionLetters36 (Unbiased-Teacher style).\n",
     "semisl_det_v3.py - SSL Wave 3 Track D: semisl_det_v2.py + two more teacher-student modes (--mode).\n"
     "\n"
     "  --mode ut     = v2 unchanged (Unbiased Teacher style; the v2 baseline, rerun with seed 778 in Phase 5)\n"
     "  --mode dense  Dense Teacher style: teacher dense heat / size / offset distilled directly (det_w3_losses.py)\n"
     "  --mode soft   Soft Teacher style: score-weighted pseudo heat-map, background weighted by 1 - teacher heat\n"
     "  --gate        Phase 0 GPU gate: 128 test images; right after burn-in the teacher and the student are evaluated\n"
     "                (must give the same mAP50: teacher = copy of student). Epochs / burn-in from --epochs / --burnin\n"
     "                (12-10: the 1-epoch scratch gate gave mAP 0 on both, so the check was empty)\n"
     "Generated from v2 by tools/make_det_v3.py (exact replacements; the [v3] losses come from\n"
     "tools/det_losses_block.py); everything else is the v2 code. Writes to\n"
     "~/SSL_Wave3 (runs/<tag>, logs/<tag>.log). The v2 description follows.\n"
     "\n"
     "semisl_det_v2.py - Wave 2-C v2: semi-supervised CenterNet on FashionLetters36 (Unbiased-Teacher style).\n"),
    ('ap.add_argument("--smoke", action="store_true", help="1 epoch on 16 labeled samples, burn-in 0.5, 8 test images")\n',
     'ap.add_argument("--smoke", action="store_true", help="1 epoch on 16 labeled samples, burn-in 0.5, 8 test images")\n'
     'ap.add_argument("--mode", choices=["ut", "dense", "soft"], default="ut")\n'
     'ap.add_argument("--dt-topk", type=float, default=0.01, help="dense: foreground fraction of cells per image")\n'
     'ap.add_argument("--gate", action="store_true", help="128 test images + teacher = student check at burn-in")\n'
     'ap.add_argument("--max-test", type=int, default=None)\n'),
    ("sys.path.insert(0, str(Path(__file__).resolve().parent))\n",
     "sys.path.insert(0, str(HOME / \"SSL_Wave1\" / \"code\" / \"OD_Image_1-Stage_CenterNet\"))   # CenterNet repository\n"
     "if a.gate:\n"
     "    a.max_test = a.max_test or 128\n"),
    ("from train_image_centernet_ssl import CenterNetSSL                    # noqa: E402\n",
     "from train_image_centernet_ssl import CenterNetSSL                    # noqa: E402\n"
     "\n\n# ------------------------------------------------------------------------------------------------ [v3] losses\n"
     + blk.replace("import math\n\nimport torch\nimport torch.nn.functional as F\n\n\n", "")
     + "\n"),
    ('OUT = HOME / "SSL_Wave2"\n', 'OUT = HOME / "SSL_Wave3"\n'),
    ("        t = torch.zeros((len(k), 6), device=raw.device)\n",
     "        t = torch.zeros((len(k), 7), device=raw.device)                # [v3] column 6 = teacher score\n"),
    ("        t[:, 2:6] = (p[:, :4] / IMG).clamp(0, 1)\n",
     "        t[:, 2:6] = (p[:, :4] / IMG).clamp(0, 1)\n"
     "        t[:, 6] = conf[k]\n"),
    ("    return torch.cat(rows) if rows else torch.zeros((0, 6), device=raw.device)\n",
     "    return torch.cat(rows) if rows else torch.zeros((0, 7), device=raw.device)\n"
     "\n"
     "\n"
     "def scores_split(pt, B):\n"
     "    \"\"\"[v3] teacher scores per image in the order and with the keep rule of split_targets.\"\"\"\n"
     "    out = []\n"
     "    for b in range(B):\n"
     "        t = pt[pt[:, 0] == b]\n"
     "        wh = t[:, 4:6] * IMG\n"
     "        out.append(t[(wh[:, 0] > 1e-3) & (wh[:, 1] > 1e-3), 6])\n"
     "    return out\n"),
    ('test_set = VOCDetection(C.VOC_ROOT, "test", IMG, names, train=False, max_samples=8 if a.smoke else None)\n',
     'test_set = VOCDetection(C.VOC_ROOT, "test", IMG, names, train=False,\n'
     '                            max_samples=8 if a.smoke else a.max_test)\n'),
    ("    epochs, burnin = (1, 0.5) if a.smoke else (a.epochs, a.burnin)\n",
     "    epochs, burnin = (1, 0.5) if a.smoke else (a.epochs, a.burnin)\n"
     "    burnin_check = None\n"),
    ('f"ema {a.ema}, device {device}")\n', 'f"ema {a.ema}, mode {a.mode}, device {device}")\n'),
    ("                    raw_t, heat_t = decode(teacher.net(img_u))\n",
     "                    out_t = teacher.net(img_u)\n"
     "                    raw_t, heat_t = decode(out_t)\n"),
    ("                if has.any():\n                    keep_b = torch.nonzero(has).flatten()\n",
     "                if a.mode == \"dense\":                                  # [v3] every unlabeled image\n"
     "                    out = student.net(strong(img_u))\n"
     "                    loss_unsup, dstats = DL.dense_teacher_loss(out, out_t, a.dt_topk)\n"
     "                    loss = loss + a.lam * loss_unsup\n"
     "                    sums[\"unsup\"] += float(loss_unsup.detach())\n"
     "                    sums[\"fg_score\"] = sums.get(\"fg_score\", 0.0) + dstats[\"fg_score\"]\n"
     "                elif has.any():\n"
     "                    keep_b = torch.nonzero(has).flatten()\n"),
    ("                    loss_unsup = unsup_hm_loss(out[\"hm\"], hm_t, ignore)\n",
     "                    if a.mode == \"soft\":                              # [v3] Soft Teacher weighting\n"
     "                        per = split_targets(ptk[:, :6], len(keep_b), IMG)\n"
     "                        w_pos = DL.soft_pos_weights(per, scores_split(ptk, len(keep_b)), hm_t.shape[1], H, W,\n"
     "                                                    DOWN_RATIO, device)\n"
     "                        loss_unsup = DL.soft_hm_loss(out[\"hm\"], hm_t, w_pos, 1.0 - heat_t[keep_b])\n"
     "                    else:\n"
     "                        loss_unsup = unsup_hm_loss(out[\"hm\"], hm_t, ignore)\n"),
    ('                    log(f"burn-in done at update {update}: teacher = student, semi-supervised training starts")\n',
     '                    log(f"burn-in done at update {update}: teacher = student, semi-supervised training starts")\n'
     "                    if a.gate:                                          # [v3] teacher = student check\n"
     "                        mt, _ = evaluate(teacher, lab_set, test_set, device, a.tag)\n"
     "                        ms, _ = evaluate(student, lab_set, test_set, device, a.tag)\n"
     "                        burnin_check = {\"teacher_map50\": mt, \"student_map50\": ms}\n"
     "                        log(f\"GATE burn-in check: teacher mAP50 {mt:.4f} student {ms:.4f} \"\n"
     "                            f\"diff {abs(mt - ms):.4f}\")\n"
     "                        teacher_mode(teacher)\n"
     "                        student.train()\n"),
    ('f"pseudo precision {prec:.3f} recall {rec:.3f} ({(time.time() - t0) / 60:.1f} min)")\n',
     'f"pseudo precision {prec:.3f} recall {rec:.3f}"\n'
     '            + (f" dense fg score {sums[\'fg_score\'] / nu:.3f}" if "fg_score" in sums else "")\n'
     '            + f" ({(time.time() - t0) / 60:.1f} min)")\n'),
    ('           "version": 2,\n',
     '           "version": 3, "mode": a.mode, "dt_topk": a.dt_topk, "burnin_check": burnin_check,\n'),
]
R = [(o, n.replace("DL.", "")) for o, n in R]
for old, new in R:
    n = src.count(old)
    if n != 1:
        raise SystemExit(f"pattern found {n} times (need 1):\n{old}")
    src = src.replace(old, new)
dst.write_text(src)
print(f"wrote {dst} ({len(R)} replacements)")
