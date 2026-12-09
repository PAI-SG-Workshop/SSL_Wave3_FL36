"""
wave3_tests.py - SSL Wave 3 unit tests (CPU, ~1 min) for semisl_cls.py, ssl_train_ext.py, graph_semisl.py and
semisl_det_v3.py. Each test checks one loss or core operation against
its paper / reference definition on small hand-made inputs. A FAIL means: do not queue that method.

    python wave3_tests.py            # all tracks
    python wave3_tests.py C S        # some tracks
Last line: "ALL PASS (n tests)" or "FAILED: <names>" (exit code 1).
"""
import math
import os
import sys
from pathlib import Path

HOME = Path.home()
HERE = Path(__file__).resolve().parent
os.environ.setdefault("PHYSICAL_AI_ROOT", str(HOME / "SSL_Wave1"))
sys.path[:0] = [str(HERE), str(HOME / "SSL_Wave1/code/OD_Image_1-Stage_CenterNet")]



import numpy as np                                  # noqa: E402
import torch                                        # noqa: E402
import torch.nn as nn                               # noqa: E402
import torch.nn.functional as F                     # noqa: E402


def det_v3_functions():
    """The [v3] loss functions of semisl_det_v3.py (which parses its arguments at import): exec only them."""
    import ast
    import types
    src = (HERE / "semisl_det_v3.py").read_text()
    names = {"clamp_sigmoid", "topk_foreground", "quality_focal_loss", "dense_teacher_loss", "center_cells",
             "soft_pos_weights", "soft_hm_loss"}
    tree = ast.parse(src)
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(body) == len(names), "semisl_det_v3.py: [v3] functions not found"
    mod = types.ModuleType("det_v3_losses")
    mod.__dict__.update(math=math, torch=torch, F=F)
    exec(compile(ast.Module(body=body, type_ignores=[]), "semisl_det_v3.py", "exec"), mod.__dict__)
    return mod


RESULTS = []


def check(name, cond, info=""):
    RESULTS.append((name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {info}", flush=True)


def close(a, b, tol=1e-5):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


# ------------------------------------------------------------------------------------------------ Track C
def tests_c():
    import semisl_cls as C
    torch.manual_seed(0)
    m = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.Flatten(), nn.LazyLinear(5))
    m(torch.randn(4, 3, 8, 8))
    bn = m[1]
    before = (bn.running_mean.clone(), bn.running_var.clone(), int(bn.num_batches_tracked))
    with C.bn_frozen(m):
        out = m(torch.randn(4, 3, 8, 8) * 5 + 3)
    out.sum().backward()
    same = torch.equal(before[0], bn.running_mean) and torch.equal(before[1], bn.running_var) \
        and before[2] == int(bn.num_batches_tracked)
    check("C.bn_frozen restores running stats, backward works", same and m[0].weight.grad is not None)

    p = torch.softmax(torch.randn(6, 36), 1)
    s = C.sharpen(p, 0.5)
    check("C.sharpen rows sum to 1, T=1 identity, T<1 sharper",
          torch.allclose(s.sum(1), torch.ones(6)) and torch.allclose(C.sharpen(p, 1.0), p, atol=1e-6)
          and bool((s.max(1).values >= p.max(1).values - 1e-7).all()))

    q, r = torch.randn(5, 7), torch.randn(5, 7)
    ref = F.kl_div(F.log_softmax(r, 1), F.softmax(q, 1), reduction="batchmean")
    check("C.kl_div_with_logit = KL(q||p) (torch reference), 0 for equal",
          close(C.kl_div_with_logit(q, r), ref) and abs(float(C.kl_div_with_logit(q, q))) < 1e-6)

    net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 6 * 6, 10))
    x = torch.rand(4, 3, 6, 6)
    lds, r_adv = C.vat_lds(net, x, net(x), eps=6.0)
    norms = r_adv.detach().flatten(1).norm(dim=1)
    check("C.vat r_adv has L2 norm eps per sample, LDS >= 0",
          torch.allclose(norms, torch.full((4,), 6.0), atol=1e-3) and float(lds) >= 0, f"norms {norms.tolist()}")

    np.random.seed(0)
    xx, yy = torch.rand(8, 1, 4, 4), F.one_hot(torch.arange(8) % 3, 3).float()
    mx, my, lam = C.mixup_one_target(xx, yy, 0.5)
    check("C.mixup lam >= 0.5 (is_bias), mixed targets sum to 1",
          lam >= 0.5 and torch.allclose(my.sum(1), torch.ones(8)))

    sat = C.FreeMatchSAT(4, "cpu", m=0.9)
    check("C.FreeMatch init time_p = 1/C", close(sat.time_p, 0.25))
    probs = torch.tensor([[0.7, 0.1, 0.1, 0.1], [0.2, 0.5, 0.2, 0.1], [0.25, 0.25, 0.25, 0.25]])
    mask = sat.mask(probs)
    tp = 0.9 * 0.25 + 0.1 * probs.max(1).values.mean()
    pm = 0.9 * torch.full((4,), 0.25) + 0.1 * probs.mean(0)
    manual = (probs.max(1).values >= tp * (pm / pm.max())[probs.argmax(1)]).float()
    check("C.FreeMatch self-adaptive threshold = tau_t * p_t(c) / max p_t", torch.equal(mask, manual),
          f"mask {mask.tolist()}")
    logits_s = torch.eye(4) * 1e-3                    # near-uniform probabilities, every class predicted once
    v = C.freematch_fairness(torch.ones(4), logits_s, torch.full((4,), 0.25), torch.full((4,), 0.25))
    check("C.FreeMatch fairness, uniform p_t / h_t / batch = sum u log u = -ln C", close(v, -math.log(4), 1e-3),
          f"{float(v):.5f}")
    v1 = C.freematch_fairness(torch.ones(3), torch.zeros(3, 4), torch.full((4,), 0.25), torch.full((4,), 0.25))
    check("C.FreeMatch fairness: classes absent from the batch get 1/h = 0 (USB replace_inf_to_zero)",
          close(v1, 0.75 * math.log(1e-12), 1e-4), f"{float(v1):.4f}")

    smw = C.SoftMatchWeight(4, "cpu", m=0.0)
    pr = torch.tensor([[0.9, 0.05, 0.03, 0.02], [0.4, 0.3, 0.2, 0.1], [0.3, 0.3, 0.2, 0.2]])
    w = smw.mask(pr)
    mx_ = pr.max(1).values
    mu, var = mx_.mean(), mx_.var(unbiased=True)
    ref = torch.exp(-(torch.clamp(mx_ - mu, max=0) ** 2) / (2 * var / 4))
    check("C.SoftMatch truncated Gaussian: 1 above mean, exp(-(p-mu)^2 / (2 sigma^2 / n^2)) below",
          torch.allclose(w, ref) and close(w[0], 1.0), f"w {w.tolist()}")

    da = C.DistAlignEMA(torch.full((4,), 0.25))
    a = da(pr)
    check("C.dist align: rows sum to 1, p_model = first batch mean", torch.allclose(a.sum(1), torch.ones(3))
          and torch.allclose(da.p_model, pr.mean(0)))
    lw = torch.randn(5, 36)
    check("C.UDA target softmax(l / T) = sharpen(softmax(l), T)",
          torch.allclose(torch.softmax(lw / 0.4, 1), C.sharpen(torch.softmax(lw, 1), 0.4), atol=1e-6))
    img = torch.arange(16.0).view(1, 1, 4, 4).repeat(4, 1, 1, 1)
    rot = C.rotate4(img, torch.tensor([0, 1, 2, 3]))
    check("C.rotate4 = rot90 k times per sample", torch.equal(rot[0], img[0]) and
          all(torch.equal(rot[k], torch.rot90(img[k], k, (1, 2))) for k in range(4)))
    lg = torch.randn(3, 5)
    check("C.mse_consistency 0 for identical, = USB mse definition",
          abs(float(C.mse_consistency(lg, torch.softmax(lg, 1)))) < 1e-7 and
          close(C.mse_consistency(lg, torch.zeros(3, 5)), (torch.softmax(lg, 1) ** 2).mean(1).mean()))
    t = torch.softmax(torch.randn(3, 5), 1)
    check("C.soft_ce = -sum t log softmax", torch.allclose(C.soft_ce(lg, t), -(t * F.log_softmax(lg, 1)).sum(1)))


# ------------------------------------------------------------------------------------------------ Track S
def tests_s():
    import ssl_train_ext as W
    torch.manual_seed(0)
    q = F.normalize(torch.randn(4, 8), dim=1)
    queue = F.normalize(torch.randn(8, 16), dim=0)
    t = 0.2
    manual = torch.stack([-torch.log(torch.exp(q[i] @ q[i] / t) /
                                     (torch.exp(q[i] @ q[i] / t) + torch.exp(q[i] @ queue / t).sum()))
                          for i in range(4)]).mean()
    check("S.infonce = -log(e^{q.k/t} / (e^{q.k/t} + sum_queue e^{q.n/t}))", close(W.infonce(q, q, queue, t), manual))

    sc = torch.randn(32, 10) * 0.3
    Qa = W.sinkhorn(sc, 3, 0.05)
    Qc = W.sinkhorn(sc, 200, 0.05)
    check("S.sinkhorn: assignments sum to 1 per sample; with many iterations prototype marginals -> B/K",
          torch.allclose(Qa.sum(1), torch.ones(32), atol=1e-5) and
          torch.allclose(Qc.sum(0), torch.full((10,), 3.2), atol=1e-3), f"3-iter col sums {Qa.sum(0)[:3].tolist()}")
    p = [torch.randn(6, 10), torch.randn(6, 10)]
    a = [torch.softmax(torch.randn(6, 10), 1), torch.softmax(torch.randn(6, 10), 1)]
    manual = (-(a[0] * F.log_softmax(p[1] / 0.1, 1)).sum(1).mean() - (a[1] * F.log_softmax(p[0] / 0.1, 1)).sum(1).mean()) / 2
    check("S.swav_loss = mean over swapped pairs of CE(assign, softmax(p / t))", close(W.swav_loss(p, a, 0.1), manual))

    qb = torch.randn(2, 16, 9)
    idx = W.dense_match(qb, qb)
    check("S.DenseCL match of identical maps = identity", torch.equal(idx, torch.arange(9).expand(2, 9)))
    qd = F.normalize(torch.randn(3, 8, 1), dim=1)
    check("S.dense_infonce with 1 cell = infonce", close(W.dense_infonce(qd, qd, queue, t),
                                                        W.infonce(qd[:, :, 0], qd[:, :, 0], queue, t)))

    W.CFG.update(spe=10, epochs=10)
    df = W.DINOFix()
    check("S.DINO-fix teacher t: 0.04 at step 0, 0.055 at 15 %, 0.07 from 30 % of steps",
          close(df.teacher_t(0), 0.04) and close(df.teacher_t(15), 0.055) and close(df.teacher_t(30), 0.07)
          and close(df.teacher_t(99), 0.07))
    check("S.DINO-fix has 256 prototypes", tuple(df.head.last.shape) == (256, 256))
    tt = F.softmax(torch.zeros(4, 256), 1)
    unif = torch.sum(-tt * F.log_softmax(torch.zeros(4, 256), -1), -1).mean()
    check("S.DINO loss of uniform teacher / student = ln K (the collapse value)", close(unif, math.log(256)))
    for prm in df.parameters():
        prm.grad = torch.randn_like(prm) * 10
    df.step.fill_(5)                                  # epoch 0 -> last layer frozen
    df._pre_step()
    big = max(float(prm.grad.norm()) for prm in df.parameters() if prm.grad is not None)
    check("S.DINO-fix per-parameter grad clip 3.0, last layer frozen in epoch 1",
          big <= 3.0 + 1e-4 and df.head.last.grad is None, f"max norm {big:.3f}")

    mc = W.MoCo(K=8)
    mc._enqueue(torch.ones(2, 6, 256))
    mc._enqueue(torch.full((2, 6, 256), 2.0))
    check("S.MoCo queue is a ring buffer (ptr wraps)", int(mc.ptr) == 4 and float(mc.queue[0, 0, 0]) == 2.0
          and float(mc.queue[0, 0, 5]) == 1.0)


# ------------------------------------------------------------------------------------------------ Track G
def tests_g():
    import graph_semisl as G
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(0, 0.1, (50, 2)) + [3, 0], rng.normal(0, 0.1, (50, 2)) + [-3, 0]])
    y = np.array([0] * 50 + [1] * 50)
    y_all = np.full(100, -1)
    y_all[[0, 50]] = [0, 1]
    pred = G.m_lp_ls(x, y_all, 0, "lp")
    check("G.label propagation separates two clusters from 1 label each", (pred == y).mean() == 1.0)
    from scipy.sparse import csr_matrix
    a = csr_matrix(np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.float32))
    ah = G.gcn_norm(a).toarray()
    deg = np.array([2, 3, 2])
    ref = np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1]]) / np.sqrt(np.outer(deg, deg))
    check("G.GCN propagation = D^-1/2 (A + I) D^-1/2", np.allclose(ah, ref))
    xs = G.l2n(np.vstack([rng.normal(0, 0.05, (20, 8)) + np.eye(8)[0], rng.normal(0, 0.05, (20, 8)) + np.eye(8)[1]]))
    G.NC = 2
    pk = G.m_skmeans(xs, np.array([0, 20]), np.array([0, 1]), 0)
    check("G.seeded k-means: cluster j = class j from the seeds", (pk == np.array([0] * 20 + [1] * 20)).all())
    pg = G.m_gmm(xs[:, :3] * 10, np.array([0, 1, 20, 21]), np.array([0, 0, 1, 1]), 0)
    check("G.SS-GMM EM recovers two Gaussians", (pg == np.array([0] * 20 + [1] * 20)).mean() >= 0.95)
    G.NC = 36


# ------------------------------------------------------------------------------------------------ Track D
def tests_d():
    D = det_v3_functions()
    from detectors.centernet.build import CenterNet, _neg_loss, _sigmoid
    torch.manual_seed(0)
    heat = torch.rand(2, 36, 152, 152)
    fg = D.topk_foreground(heat, 0.01)
    check("D.dense foreground = ceil(1 % of H x W) cells per image", fg.flatten(1).sum(1).tolist() == [232, 232])
    lt = torch.randn(2, 36, 8, 8)
    out_t = {"hm": lt, "wh": torch.rand(2, 2, 8, 8) * 20, "reg": torch.rand(2, 2, 8, 8)}
    tgt = lt.sigmoid() * D.topk_foreground(lt.sigmoid(), 0.05).unsqueeze(1).float()
    out_s = {"hm": torch.logit(tgt.clamp(1e-7, 1 - 1e-7)), "wh": out_t["wh"].clone(), "reg": out_t["reg"].clone()}
    loss, st = D.dense_teacher_loss(out_s, out_t, 0.05)
    check("D.dense loss ~ 0 when the student hits the target (teacher on fg, 0 on bg), size / offset equal",
          float(loss) < 1e-4, f"{float(loss):.2e}")
    out_s["wh"] = out_s["wh"] + 1.0
    loss2, st2 = D.dense_teacher_loss(out_s, out_t, 0.05)
    check("D.dense size term: +1 px on w and h -> wh L1 = 2, loss = 0.1 x 2", close(st2["wh"], 2.0, 1e-4)
          and close(loss2, 0.2, 1e-3))
    net = CenterNet(36)
    boxes = torch.tensor([[40.0, 60.0, 120.0, 100.0], [300.0, 300.0, 340.0, 380.0]])
    tg = [{"boxes": boxes, "labels": torch.tensor([3, 17])}]
    hm = net.build_targets(tg, 152, 152, "cpu")[0]
    cy, cx, valid = D.center_cells(boxes, 4, 152, 152)
    check("D.center_cells = CenterNet build_targets peak cells",
          bool(valid.all()) and float(hm[0, 3, cy[0], cx[0]]) == 1.0 and float(hm[0, 17, cy[1], cx[1]]) == 1.0
          and int(hm.eq(1).sum()) == 2)
    w_pos = D.soft_pos_weights(tg, [torch.tensor([0.8, 0.4])], 36, 152, 152, 4, "cpu")
    check("D.soft positive weights = teacher score at the peak cells", float(w_pos.sum()) > 1.2 - 1e-6
          and close(w_pos[0, 3, cy[0], cx[0]], 0.8) and close(w_pos[0, 17, cy[1], cx[1]], 0.4))
    logits = torch.randn(1, 36, 152, 152)
    ref = _neg_loss(_sigmoid(logits.clone()), hm)
    mine = D.soft_hm_loss(logits, hm, torch.ones_like(hm), torch.ones_like(hm))
    check("D.soft loss with weights 1 = CenterNet focal loss (_neg_loss)", close(mine, ref, 1e-5),
          f"{float(mine):.5f} vs {float(ref):.5f}")


def main():
    tracks = [t.upper() for t in sys.argv[1:]] or ["C", "S", "G", "D"]
    for t in tracks:
        print(f"--- Track {t}", flush=True)
        try:
            {"C": tests_c, "S": tests_s, "G": tests_g, "D": tests_d}[t]()
        except Exception as e:                                # an import / runtime error fails the whole track
            import traceback
            traceback.print_exc()
            check(f"{t}.tests ran without exception", False, repr(e))
    bad = [n for n, ok in RESULTS if not ok]
    if bad:
        print("FAILED: " + "; ".join(bad))
        sys.exit(1)
    print(f"ALL PASS ({len(RESULTS)} tests)")


if __name__ == "__main__":
    main()
