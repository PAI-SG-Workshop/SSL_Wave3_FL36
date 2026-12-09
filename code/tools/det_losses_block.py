"""
det_w3_losses.py - unsupervised losses of semisl_det_v3.py (SSL Wave 3 Track D), kept in a module of their own so
that wave3_tests.py can test them (semisl_det_v3.py parses its arguments at import, as v2 does).

CenterNet adaptation of two teacher-student detectors (written from the papers; no code copied):

  dense   Dense Teacher (Zhou et al., ECCV 2022): no box thresholding. The teacher's dense output on the weak view is
          the target of the student on the strong view (same geometry). Foreground = the top --dt-topk (1 %) cells
          of each image by the teacher's max class score ("feature richness"); there the student heat-map is
          trained with Quality Focal Loss (beta 2) toward the teacher's per-class scores, everywhere else toward 0.
          Size / offset are distilled with L1 on the foreground cells, weighted by the teacher score
          (CenterNet weights 0.1 / 1). Normalised by the sum of the foreground teacher scores.
  soft    Soft Teacher (Xu et al., ICCV 2021): pseudo boxes from the teacher (score >= --tau, NMS) drawn as the usual
          CenterNet Gaussians, but each positive centre is weighted by its teacher score and each negative cell by the
          teacher's background score 1 - heat (the paper's "soft teacher" weighting of background by reliability).
          Size / offset losses are dropped as in v2 (Soft Teacher's box-jitter reliability is not adapted).
          [Unified] the v2 rule "images without a pseudo box are left out" is kept so that only the weighting differs.
"""
import math

import torch
import torch.nn.functional as F


def clamp_sigmoid(x):                                      # = detectors.centernet.build._sigmoid without in-place
    return torch.clamp(x.sigmoid(), min=1e-4, max=1 - 1e-4)


def topk_foreground(heat_t, frac):
    """heat_t [B, C, H, W] teacher sigmoid -> bool fg [B, H, W] with ceil(frac * H * W) cells per image."""
    B, _, H, W = heat_t.shape
    k = max(1, int(math.ceil(frac * H * W)))
    score = heat_t.max(dim=1).values.flatten(1)                                   # [B, HW]
    idx = score.topk(k, dim=1).indices
    fg = torch.zeros_like(score, dtype=torch.bool).scatter_(1, idx, True)
    return fg.view(B, H, W)


def quality_focal_loss(logits, target, beta=2.0):
    """QFL (Li et al. 2020), element-wise sum: BCE(sigmoid(logit), target) x |sigmoid(logit) - target|^beta."""
    p = logits.sigmoid()
    return (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * (p - target).abs().pow(beta)).sum()


def dense_teacher_loss(out_s, out_t, topk=0.01, beta=2.0, wh_w=0.1, off_w=1.0):
    """out_s / out_t: CenterNet net outputs {"hm", "wh", "reg"} (student on strong, teacher on weak). -> loss, stats."""
    heat_t = out_t["hm"].sigmoid()
    fg = topk_foreground(heat_t, topk)                                           # [B, H, W]
    target = heat_t * fg.unsqueeze(1).float()
    w = (heat_t.max(dim=1).values * fg.float())                                  # [B, H, W]
    norm = w.sum().clamp_min(1.0)
    cls = quality_focal_loss(out_s["hm"], target, beta) / norm
    wsum = w.sum().clamp_min(1e-6)
    wh = ((out_s["wh"] - out_t["wh"]).abs().sum(1) * w).sum() / wsum
    off = ((out_s["reg"] - out_t["reg"]).abs().sum(1) * w).sum() / wsum
    loss = cls + wh_w * wh + off_w * off
    return loss, {"cls": float(cls), "wh": float(wh), "off": float(off), "fg_score": float(w.sum() / fg.sum())}


def center_cells(boxes_xyxy_px, down, H, W):
    """build_targets' centre cell of input-pixel XYXY boxes: clip to the output grid, centre, int -> (cy, cx)."""
    b = boxes_xyxy_px / down
    x1, x2 = b[:, 0].clamp(0, W - 1), b[:, 2].clamp(0, W - 1)
    y1, y2 = b[:, 1].clamp(0, H - 1), b[:, 3].clamp(0, H - 1)
    cx, cy = ((x1 + x2) / 2).floor().long(), ((y1 + y2) / 2).floor().long()
    valid = (x2 - x1 > 0) & (y2 - y1 > 0)
    return cy, cx, valid


def soft_pos_weights(per_image, scores_per_image, C, H, W, down, device):
    """per_image: list of {"boxes" xyxy px, "labels"}; scores_per_image: list of [n] -> w_pos [B, C, H, W] (max score)."""
    w = torch.zeros(len(per_image), C, H, W, device=device)
    for b, (t, s) in enumerate(zip(per_image, scores_per_image)):
        if len(t["labels"]) == 0:
            continue
        cy, cx, valid = center_cells(t["boxes"], down, H, W)
        lab = t["labels"].long()
        for k in torch.nonzero(valid).flatten().tolist():
            w[b, lab[k], cy[k], cx[k]] = torch.maximum(w[b, lab[k], cy[k], cx[k]], s[k])
    return w


def soft_hm_loss(logits, gt, w_pos, w_neg):
    """CenterNet focal loss with per-positive weights (teacher score) and per-cell negative weights (1 - heat)."""
    pred = clamp_sigmoid(logits)
    pos = gt.eq(1).float()
    neg = gt.lt(1).float()
    pos_loss = (torch.log(pred) * torch.pow(1 - pred, 2) * pos * w_pos).sum()
    neg_loss = (torch.log(1 - pred) * torch.pow(pred, 2) * torch.pow(1 - gt, 4) * neg * w_neg).sum()
    return -(pos_loss + neg_loss) / pos.sum().clamp_min(1.0)
