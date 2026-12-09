"""Build the Wave 3 semisl_cls.py from the Wave 2 semisl_cls.py by exact replacements (each must match once).
Every Wave 2 line stays; Wave 3 adds 7 methods, --out, the online top-1 and the diagnostics.
    python make_semisl_cls_w3.py ~/SSL_Wave2/semisl_cls.py semisl_cls.py
"""
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text()
dst = Path(sys.argv[2])

HELPERS = '''# ------------------------------------------------------------------------------------------------ Wave 3 helpers
@contextlib.contextmanager
def bn_frozen(model):
    """USB bn_controller: forward in train mode (batch statistics) but keep the running statistics unchanged."""
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    with torch.no_grad():
        saved = [(m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone()) for m in bns]
    try:
        yield
    finally:                                  # .data assignment as USB: no in-place op on tensors saved for backward
        for m, (rm, rv, nb) in zip(bns, saved):
            m.running_mean.data = rm
            m.running_var.data = rv
            m.num_batches_tracked.data = nb


def forward_feat(m, x):
    """torchvision ResNet-18 forward that also returns the 512-d pooled feature."""
    x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
    x = m.layer4(m.layer3(m.layer2(m.layer1(x))))
    f = torch.flatten(m.avgpool(x), 1)
    return f, m.fc(f)


def soft_ce(logits, target):                                  # USB ce_loss with a soft target, per sample
    return torch.sum(-target * F.log_softmax(logits, dim=-1), dim=1)


def mse_consistency(logits, target_prob):                     # USB consistency_loss 'mse', mean
    return F.mse_loss(torch.softmax(logits, dim=-1), target_prob, reduction="none").mean(dim=1).mean()


def sharpen(p, t):
    p = p ** (1.0 / t)
    return p / p.sum(dim=-1, keepdim=True)


def l2_normalize(d):
    return d / (d.flatten(1).norm(dim=1).view(-1, *([1] * (d.ndim - 1))) + 1e-16)


def kl_div_with_logit(q_logit, p_logit):                      # USB VAT: KL(q || p), mean over the batch
    q = F.softmax(q_logit, dim=1)
    return ((q * F.log_softmax(q_logit, dim=1)).sum(1) - (q * F.log_softmax(p_logit, dim=1)).sum(1)).mean()


def entropy(logits):
    return -(F.softmax(logits, 1) * F.log_softmax(logits, 1)).sum(1).mean()


def vat_lds(f, x, ul_y, xi=1e-6, eps=6.0):
    """Local distributional smoothness with one power iteration (USB vat_loss, vat_embed False)."""
    d = (xi * l2_normalize(torch.randn_like(x))).requires_grad_(True)
    g, = torch.autograd.grad(kl_div_with_logit(ul_y.detach(), f(x + d)), d)
    r_adv = eps * l2_normalize(g.detach())
    return kl_div_with_logit(ul_y.detach(), f(x + r_adv)), r_adv


def mixup_one_target(x, y, alpha, is_bias=True):              # USB mixup_one_target
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    if is_bias:
        lam = max(lam, 1 - lam)
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], lam * y + (1 - lam) * y[idx], lam


def rotate4(x, rv):
    out = x.clone()
    for k in range(1, 4):
        sel = rv == k
        if sel.any():
            out[sel] = torch.rot90(x[sel], k, dims=(2, 3))
    return out


class DistAlignEMA:                                           # USB DistAlignEMAHook (p_target fixed)
    def __init__(self, p_target, m=0.999):
        self.p_target, self.m, self.p_model = p_target, m, None

    @torch.no_grad()
    def __call__(self, probs):
        mean = probs.mean(0)
        self.p_model = mean if self.p_model is None else self.p_model * self.m + mean * (1 - self.m)
        a = probs * (self.p_target + 1e-6) / (self.p_model + 1e-6)
        return a / a.sum(dim=-1, keepdim=True)


class FreeMatchSAT:                                           # USB FreeMatchThresholingHook (no quantile, no clip)
    def __init__(self, nc, device, m=0.999):
        self.m = m
        self.p_model = torch.ones(nc, device=device) / nc
        self.label_hist = torch.ones(nc, device=device) / nc
        self.time_p = self.p_model.mean()

    @torch.no_grad()
    def mask(self, probs):
        max_p, idx = probs.max(dim=-1)
        self.time_p = self.time_p * self.m + (1 - self.m) * max_p.mean()
        self.p_model = self.p_model * self.m + (1 - self.m) * probs.mean(dim=0)
        hist = torch.bincount(idx, minlength=self.p_model.shape[0]).to(self.p_model.dtype)
        self.label_hist = self.label_hist * self.m + (1 - self.m) * (hist / hist.sum())
        mod = self.p_model / self.p_model.max()
        return max_p.ge(self.time_p * mod[idx]).to(max_p.dtype)


def _inf_to_zero(t):
    return torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)


def freematch_fairness(mask, logits_s, p_model, label_hist):  # USB freematch.entropy_loss (same sign)
    logits_s = logits_s[mask.bool()]
    prob_s = logits_s.softmax(dim=-1)
    hist_s = torch.bincount(prob_s.argmax(-1), minlength=logits_s.shape[1]).to(logits_s.dtype)
    hist_s = hist_s / hist_s.sum()
    mod_p = p_model.reshape(1, -1) * _inf_to_zero(1 / label_hist.reshape(1, -1)).detach()
    mod_p = mod_p / mod_p.sum(dim=-1, keepdim=True)
    mod_s = prob_s.mean(dim=0, keepdim=True) * _inf_to_zero(1 / hist_s).detach()
    mod_s = mod_s / mod_s.sum(dim=-1, keepdim=True)
    return (mod_p * torch.log(mod_s + 1e-12)).sum(dim=1).mean()


class SoftMatchWeight:                                        # USB SoftMatchWeightingHook (per_class False)
    def __init__(self, nc, device, m=0.999, n_sigma=2):
        self.m, self.n_sigma = m, n_sigma
        self.mu = torch.tensor(1.0 / nc, device=device)
        self.var = torch.tensor(1.0, device=device)

    @torch.no_grad()
    def mask(self, probs):
        max_p = probs.max(dim=-1).values
        self.mu = self.m * self.mu + (1 - self.m) * max_p.mean()
        self.var = self.m * self.var + (1 - self.m) * max_p.var(unbiased=True)
        return torch.exp(-((torch.clamp(max_p - self.mu, max=0.0) ** 2) / (2 * self.var / (self.n_sigma ** 2))))


'''

NEW_BRANCHES = '''            elif a.method == "meanteacher":                                    # meanteacher
                with torch.no_grad():
                    ema.train()
                    target = torch.softmax(ema(to_input(weak(xu))), 1)
                logits = model(to_input(torch.cat([weak(xl), weak(xu)])))
                ll, lu_ = logits[:B], logits[B:]
                lu = F.mse_loss(torch.softmax(lu_, 1), target, reduction="none").mean(1).mean()
                loss = F.cross_entropy(ll, yl) + 50.0 * ramp * lu
            # ---------------------------------------------------------------- Wave 3 methods (yu: diagnostics only)
            elif a.method in ("uda", "freematch", "softmatch"):           # FixMatch layout (8 GB)
                yu = d["y"][ui]
                with torch.no_grad():
                    lw = model(to_input(weak(xu)))
                logits = model(to_input(torch.cat([weak(xl), strong(xu)])))
                ll, ls = logits[:B], logits[B:]
                probs = torch.softmax(lw, 1)
                conf, pseudo = probs.max(1)
                if a.method == "uda":
                    mask = (conf >= 0.8).float()
                    lu = (soft_ce(ls, torch.softmax(lw / 0.4, 1)) * mask).mean()
                elif a.method == "freematch":
                    mask = sat.mask(probs)
                    lu = (F.cross_entropy(ls, pseudo, reduction="none") * mask).mean()
                    if mask.sum() > 0:
                        lu = lu + 0.001 * freematch_fairness(mask, ls, sat.p_model, sat.label_hist)
                    stats["time_p"] = float(sat.time_p)
                else:
                    mask = smw.mask(da_soft(probs))
                    lu = (F.cross_entropy(ls, pseudo, reduction="none") * mask).mean()
                    stats["mu"] = float(smw.mu)
                loss = F.cross_entropy(ll, yl) + lu
                stats.update(mask=float(mask.mean()), pseudo_acc=float((pseudo == yu).float().mean()))
            elif a.method == "pimodel":
                yu = d["y"][ui]
                ll = model(to_input(weak(xl)))
                with bn_frozen(model):
                    with torch.no_grad():
                        lw = model(to_input(weak(xu)))
                    l2 = model(to_input(weak(xu)))
                lu = mse_consistency(l2, torch.softmax(lw, 1))
                loss = F.cross_entropy(ll, yl) + 10.0 * ramp * lu
                stats["pseudo_acc"] = float((lw.argmax(1) == yu).float().mean())
            elif a.method == "vat":
                yu = d["y"][ui]
                ll = model(to_input(weak(xl)))
                xin = to_input(weak(xu)).contiguous()
                with bn_frozen(model):
                    ul_y = model(xin)
                    lu, r_adv = vat_lds(model, xin, ul_y)
                loss = F.cross_entropy(ll, yl) + 1.0 * ramp * lu + 0.06 * entropy(ul_y)
                stats.update(pseudo_acc=float((ul_y.detach().argmax(1) == yu).float().mean()),
                             r_adv_px=float(r_adv.abs().mean()))
            elif a.method == "mixmatch":
                yu = d["y"][ui]
                w1, w2 = weak(xu), weak(xu)
                with torch.no_grad(), bn_frozen(model):
                    q = sharpen((torch.softmax(model(to_input(w1)), 1) + torch.softmax(model(to_input(w2)), 1)) / 2,
                                0.5)
                mx, my, lam = mixup_one_target(torch.cat([weak(xl), w1, w2]),
                                               torch.cat([F.one_hot(yl, NC).float(), q, q]), 0.5)
                chunks = list(torch.split(mx, B))
                lgs = [model(to_input(chunks[0]))]
                with bn_frozen(model):
                    lgs += [model(to_input(c)) for c in chunks[1:]]
                lu = mse_consistency(torch.cat(lgs[1:]), my[B:])
                loss = soft_ce(lgs[0], my[:B]).mean() + 100.0 * ramp * lu
                stats.update(pseudo_acc=float((q.argmax(1) == yu).float().mean()), lam=lam)
            else:                                                              # remixmatch
                yu = d["y"][ui]
                ramp_r = min(1.0, step / ((1 / 64) * a.steps))
                xw = weak(xu)
                with torch.no_grad(), bn_frozen(model):
                    q = sharpen(da_remix(torch.softmax(model(to_input(xw)), 1)), 0.5)
                s0, s1 = strong(xu), strong(xu)
                with bn_frozen(model):
                    u1_logits = model(to_input(s0))
                mx, my, lam = mixup_one_target(torch.cat([weak(xl), s0, s1, xw]),
                                               torch.cat([F.one_hot(yl, NC).float(), q, q, q]), 0.75)
                chunks = list(torch.split(mx, B))
                lgs = [model(to_input(chunks[0]))]
                with bn_frozen(model):
                    lgs += [model(to_input(c)) for c in chunks[1:]]
                lu = soft_ce(torch.cat(lgs[1:]), my[B:]).mean()
                u1 = soft_ce(u1_logits, q).mean()
                rv = torch.randint(0, 4, (BU,), device=device)
                with bn_frozen(model):
                    feat, _ = forward_feat(model, to_input(rotate4(s0, rv)))
                rot = F.cross_entropy(rot_head(feat), rv)
                loss = soft_ce(lgs[0], my[:B]).mean() + 0.5 * ramp_r * u1 + 1.5 * ramp_r * lu + 0.5 * rot
                stats.update(pseudo_acc=float((q.argmax(1) == yu).float().mean()), rot=float(rot), u1=float(u1))
'''

DOC_W3 = '''Wave 3 (Track C) adds, with the same data / model / optimiser / EMA / evaluation:
  pimodel      MSE(softmax(f(weak view 2)), softmax(f(weak view 1)).detach()) x 10, same ramp, uratio 1
               [Unified] two weak views as in the paper (USB feeds a strong view), as meanteacher above
  vat          KL(p(x) || p(x + r_adv)), one power iteration, xi 1e-6, eps 6 (on the 3 x 96 x 96 input in 0..1),
               x 1 with the ramp, + entropy minimisation x 0.06, uratio 1
  uda          CE(strong, softmax(weak / 0.4)) where max softmax(weak) >= 0.8, uratio 7, TSA none
               [Unified] target sharpened with T 0.4 as in the paper (USB's hook returns it unsharpened)
  mixmatch     K = 2 weak views, average + sharpen T 0.5, MixUp alpha 0.5 over [labeled, u1, u2],
               labeled soft CE + 100 x ramp x MSE, uratio 1   [Unified] two weak views as in the paper
  remixmatch   distribution alignment to the labeled class distribution, sharpen T 0.5, 2 strong views, MixUp
               alpha 0.75, soft CE x 1.5 + anchoring CE x 0.5 (ramp over 1/64) + rotation loss x 0.5, uratio 1
  freematch    self-adaptive threshold time_p x p_model(c) / max p_model (EMA 0.999), fairness x 0.001, uratio 7
  softmatch    uniform distribution alignment + truncated-Gaussian weight (n_sigma 2, EMA 0.999), uratio 7
  The unlabeled forwards of pimodel / vat / mixmatch / remixmatch keep the BN running statistics unchanged
  (USB bn_controller). uda / freematch / softmatch use the fixmatch layout above.
'''

R = [
    ("semisl_cls.py - Wave 2-B: semi-supervised classification on Crop36 (FashionLetters36 object crops, 36 classes).\n",
     "semisl_cls.py - Wave 2-B and Wave 3 Track C: semi-supervised classification on Crop36 (FashionLetters36 object\n"
     "crops, 36 classes).\n"),
    ("  flexmatch    fixmatch with class-wise thresholds 0.95 * M(beta_c), M(x) = x / (2 - x), with threshold warm-up\n",
     "  flexmatch    fixmatch with class-wise thresholds 0.95 * M(beta_c), M(x) = x / (2 - x), with threshold warm-up\n"
     + DOC_W3),
    ('Writes ~/SSL_Wave2/runs/<tag>/result.json and ~/SSL_Wave2/logs/<tag>.log (last line "DONE <tag>").\n',
     'Writes <--out>/runs/<tag>/result.json and <--out>/logs/<tag>.log (last line "DONE <tag>"); --out defaults to\n'
     '~/SSL_Wave2, Wave 3 runs use --out ~/SSL_Wave3. Since Wave 3 result.json also holds the online (non-EMA) top-1\n'
     'and the per-evaluation diagnostics (mask, accuracy of the pseudo-labels against the true labels - read for this\n'
     'log only, never for training).\n'),
    ("import argparse\nimport copy\n", "import argparse\nimport contextlib\nimport copy\n"),
    ("# ------------------------------------------------------------------------------------------------ main\ndef main():",
     HELPERS + "# ------------------------------------------------------------------------------------------------ main\ndef main():"),
    ('    ap.add_argument("--method", required=True, choices=["supervised", "pseudolabel", "meanteacher", "fixmatch",\n'
     '                                                         "flexmatch"])\n',
     '    ap.add_argument("--method", required=True, choices=["supervised", "pseudolabel", "meanteacher", "fixmatch",\n'
     '                                                         "flexmatch", "pimodel", "vat", "uda", "mixmatch",\n'
     '                                                         "remixmatch", "freematch", "softmatch"])\n'),
    ('    ap.add_argument("--smoke", action="store_true", help="5 steps, batch 8, 512 test crops (works on CPU)")\n',
     '    ap.add_argument("--smoke", action="store_true", help="5 steps, batch 8, 512 test crops (works on CPU)")\n'
     '    ap.add_argument("--out", default=str(OUT), help="output root (runs/, logs/); Wave 3: ~/SSL_Wave3")\n'),
    ('    run_dir, log_path = OUT / "runs" / a.tag, OUT / "logs" / f"{a.tag}.log"\n',
     '    out = Path(a.out).expanduser()\n'
     '    run_dir, log_path = out / "runs" / a.tag, out / "logs" / f"{a.tag}.log"\n'),
    ('    uratio = {"supervised": 0, "pseudolabel": 1, "meanteacher": 1, "fixmatch": 7, "flexmatch": 7}[a.method]\n',
     '    uratio = {"supervised": 0, "pseudolabel": 1, "meanteacher": 1, "fixmatch": 7, "flexmatch": 7, "pimodel": 1,\n'
     '              "vat": 1, "uda": 7, "mixmatch": 1, "remixmatch": 1, "freematch": 7, "softmatch": 7}[a.method]\n'),
    ('    selected = torch.full((n_u,), -1, dtype=torch.long, device=device)      # FlexMatch learning status\n',
     '    selected = torch.full((n_u,), -1, dtype=torch.long, device=device)      # FlexMatch learning status\n'
     '    NC = len(CLASSES)                                                       # Wave 3 state below\n'
     '    rot_head = None\n'
     '    if a.method == "remixmatch":             # rotation head, same optimiser groups (wd on the matrix only)\n'
     '        rot_head = nn.Linear(512, 4).to(device)\n'
     '        opt.param_groups[0]["params"].append(rot_head.weight)\n'
     '        opt.param_groups[1]["params"].append(rot_head.bias)\n'
     '    lb_dist = torch.bincount(d["y"][d["lab"]], minlength=NC).float()\n'
     '    da_remix = DistAlignEMA(lb_dist / lb_dist.sum())\n'
     '    da_soft = DistAlignEMA(torch.ones(NC, device=device) / NC)\n'
     '    sat, smw = FreeMatchSAT(NC, device), SoftMatchWeight(NC, device)\n'
     '    diags = []\n'),
    ('''            else:                                                              # meanteacher
                with torch.no_grad():
                    ema.train()
                    target = torch.softmax(ema(to_input(weak(xu))), 1)
                logits = model(to_input(torch.cat([weak(xl), weak(xu)])))
                ll, lu_ = logits[:B], logits[B:]
                lu = F.mse_loss(torch.softmax(lu_, 1), target, reduction="none").mean(1).mean()
                loss = F.cross_entropy(ll, yl) + 50.0 * ramp * lu
''', NEW_BRANCHES),
    ('            curve.append({"step": step + 1, "top1": t1, "macro_f1": f1})\n',
     '            curve.append({"step": step + 1, "top1": t1, "macro_f1": f1})\n'
     '            diags.append({"step": step + 1, **{k: round(float(v), 4) for k, v in stats.items()}})\n'),
    ('''    t1, f1 = evaluate(ema, d)
    res = {"tag": a.tag,''', '''    t1, f1 = evaluate(ema, d)
    o1, of1 = evaluate(model, d)                # online model (Wave 3): short runs are judged on it
    if stats:
        diags.append({"step": a.steps, **{k: round(float(v), 4) for k, v in stats.items()}})
    res = {"tag": a.tag,'''),
    ('"labeled_images": d["n_lab_imgs"], "labeled_crops": d["n_lab"], "ema_top1": t1, "ema_macro_f1": f1,\n'
     '           "minutes": round((time.time() - t0) / 60, 1), "curve": curve}\n',
     '"labeled_images": d["n_lab_imgs"], "labeled_crops": d["n_lab"], "ema_top1": t1, "ema_macro_f1": f1,\n'
     '           "minutes": round((time.time() - t0) / 60, 1), "curve": curve, "online_top1": o1, "online_macro_f1": of1,\n'
     '           "seed": a.seed, "diag": diags}\n'),
    ('    log(f"final EMA test top1 {t1:.4f} macro F1 {f1:.4f}")\n',
     '    log(f"final EMA test top1 {t1:.4f} macro F1 {f1:.4f} | online top1 {o1:.4f} macro F1 {of1:.4f}")\n'),
]
for old, new in R:
    n = src.count(old)
    if n != 1:
        raise SystemExit(f"pattern found {n} times (need 1):\n{old[:300]}")
    src = src.replace(old, new)
dst.write_text(src)
print(f"wrote {dst} ({len(R)} replacements)")
