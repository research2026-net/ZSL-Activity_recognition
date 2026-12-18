"""Expert-gated GZSL decision rule + strictly inductive pseudo-unseen calibration.
Nothing here touches unseen-class videos except the final test evaluation."""
import torch, torch.nn.functional as F
from harness import *
from trainer import get_tv

GAMMA_GRID = [x*0.25 for x in range(-20, 61)]   # CLIP logit units (100*cos)

def pseudo_unseen_gamma(vs, tid, seen, protos):
    """For each seen class s, pretend s is unseen among the seen classes; CLIP is
    training-free, so seen trainval videos are unseen *to CLIP*. Pick the unseen-logit
    offset that maximises HM(detection of s, retention of others); average over s."""
    if len(seen) < 2: return 0.0
    vids = [(c, v) for c in seen for v in vs[c]['trainval']]
    X = torch.stack([pooled(c, v) for c, v in vids])
    lg = 100*X @ torch.stack([protos[c] for c in seen]).T
    lab = torch.tensor([seen.index(c) for c, v in vids])
    gs = []
    for si in range(len(seen)):
        best, bg = -1, 0.0
        for g in GAMMA_GRID:
            l2 = lg.clone(); l2[:, si] += g; p = l2.argmax(1)
            det = (p[lab == si] == si).float().mean().item()
            ret = (p[lab != si] != si).float().mean().item()
            h = hm(det, ret)
            if h > best + 1e-9: best, bg = h, g
        gs.append(bg)
    return sum(gs)/len(gs)

def gated_predict(clip_lg, seen_expert_logits, n_seen, gamma):
    """clip_lg [N, n_seen+n_unseen] (seen first). Unseen if argmax of the
    gamma-offset CLIP logits is an unseen class (then CLIP picks which unseen);
    otherwise the seen expert picks the seen class."""
    l = clip_lg.clone(); l[:, n_seen:] += gamma
    is_u = l.argmax(1) >= n_seen
    pu = n_seen + l[:, n_seen:].argmax(1)
    ps = seen_expert_logits.argmax(1)
    return torch.where(is_u, pu, ps)

def soft_gated_scores(clip_lg, seen_expert_logits, n_seen, gamma):
    """Probabilistic version: p(u_k) from offset CLIP softmax; seen mass split by expert."""
    l = clip_lg.clone(); l[:, n_seen:] += gamma
    p = F.softmax(l, 1); pU = p[:, n_seen:]; mass_s = 1 - pU.sum(1, keepdim=True)
    ps = F.softmax(seen_expert_logits, 1)*mass_s
    return torch.cat([ps, pU], 1)

def eval_pred(pred, lbl, n_seen):
    sm = lbl < n_seen; um = ~sm
    S = (pred[sm] == lbl[sm]).float().mean().item(); U = (pred[um] == lbl[um]).float().mean().item()
    return S, U, hm(S, U)
