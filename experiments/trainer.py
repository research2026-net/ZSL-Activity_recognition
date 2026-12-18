"""Re-implementation of gzsl_pipeline.py phase3 (NSCN) and phase4 (DCFA) training,
faithful to the original hyper-parameters, with OPTIONAL training-objective changes
(architecture untouched):
  kd   : lambda for KL(p_CLIP || p_model) over ALL classes (seen + unseen text only)
  allc : include unseen class prototypes in the training softmax
No unseen-class VIDEO is ever used in training.
"""
import random, torch, torch.nn as nn, torch.nn.functional as F
from harness import *

def graphs_for(K_intra=3, K_cross=2, no_edges=False):
    ne, nc = SEM['node_embeddings'], SEM['node_categories']
    g = {}
    for c in CLASSES:
        if no_edges:
            n = ne[c].size(0); g[c] = torch.stack([torch.arange(n), torch.arange(n)])
        else:
            g[c] = gp.build_graph(ne[c], nc[c], K_intra, K_cross)
    return g

def vproto(vs, tid, c, seed=42):
    tr, _ = get_tv(vs, tid, c, seed)
    return F.normalize(torch.stack([lf(c)[v].mean(0) for v in tr]).mean(0), dim=-1)

def train_nscn(vs, tid, seen, graphs, seed_off=0, epochs=200, node_emb=None):
    ne = node_emb or SEM['node_embeddings']
    torch.manual_seed(1000+tid+seed_off)
    nscn = gp.NSCN(384, 256, 512, 4)
    opt = torch.optim.Adam(nscn.parameters(), lr=5e-4, weight_decay=1e-5)
    protos = {c: vproto(vs, tid, c) for c in seen}
    for ep in range(epochs):
        sh = seen[:]; random.Random(42+ep+tid*100+seed_off).shuffle(sh); nscn.train()
        for c in sh:
            opt.zero_grad()
            comp = nscn(ne[c], graphs[c]).mean(0)
            loss = 1 - (F.normalize(comp, dim=-1)*protos[c]).sum()
            loss.backward(); opt.step()
    nscn.eval()
    with torch.no_grad():
        nodes = {c: nscn(ne[c], graphs[c]) for c in CLASSES}
    comp = {c: nodes[c].mean(0) for c in CLASSES}
    return nscn, nodes, comp

def unseen_hybrid(comp, unseen, protos, alpha=0.5):
    ce = dict(comp)
    for u in unseen:
        ce[u] = F.normalize(alpha*F.normalize(comp[u], dim=-1) + (1-alpha)*protos[u], dim=-1)
    return ce

def train_dcfa(vs, tid, seen, unseen, nodes, comp, protos_txt, seed_off=0,
               kd=0.0, allc=False, alpha=0.5, epochs=80, verbose=False):
    allcls = seen + unseen
    ce_comp = unseen_hybrid(comp, unseen, protos_txt, alpha)
    tr_s, val_s, vprot = [], [], {}
    for c in seen:
        tr, va = get_tv(vs, tid, c)
        tr_s += [(c, v) for v in tr]; val_s += [(c, v) for v in va]
        vprot[c] = F.normalize(torch.stack([lf(c)[v].mean(0) for v in tr]).mean(0), dim=-1)
    torch.manual_seed(2000+tid+seed_off)
    model = gp.Phase4Model(512, 512, 256, 8)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=1e-6)
    cel = nn.CrossEntropyLoss(label_smoothing=0.1)
    train_cls = allcls if (allc or kd > 0) else seen
    T = torch.stack([protos_txt[c] for c in train_cls])
    best, pat, best_state = -1, 0, None
    for ep in range(epochs):
        model.train(); idx = list(range(len(tr_s))); random.Random(42+ep+tid*1000+seed_off).shuffle(idx)
        for bi in range(0, len(idx), 8):
            b = [tr_s[j] for j in idx[bi:bi+8]]
            X = torch.stack([lf(c)[v] for c, v in b])
            y = torch.tensor([train_cls.index(c) for c, v in b])
            lg = torch.stack([model.score_class(X, nodes[c], ce_comp[c])[1] for c in train_cls], 1)
            if allc or kd == 0:
                lg_ce = lg if allc else lg[:, :len(seen)]
                loss = cel(lg_ce, y)
            else:
                loss = cel(lg[:, :len(seen)], y)
            if kd > 0:
                with torch.no_grad():
                    pc = F.softmax(100*F.normalize(X.mean(1), dim=-1) @ T.T, 1)
                loss = loss + kd*F.kl_div(F.log_softmax(lg, 1), pc, reduction='batchmean')
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        # original auxiliary losses (seen only)
        ss = gp.sem_sep_loss(comp, CLASSES)
        al = pl = torch.tensor(0.0)
        for c in seen:
            pv = vprot[c].view(1, 1, -1); _, s1 = model.score_class(pv, nodes[c], ce_comp[c]); al = al + (1-s1.mean())
            for nc in seen:
                if nc != c:
                    _, s2 = model.score_class(pv, nodes[nc], ce_comp[nc]); pl = pl + torch.clamp(s2.mean()-s1.mean()+0.3, min=0)
        n = len(seen); aux = 0.3*ss + 0.3*al/n + 0.1*pl/(n*max(1, n-1))
        opt.zero_grad(); aux.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        model.eval()
        with torch.no_grad():
            X = torch.stack([lf(c)[v] for c, v in val_s]); y = torch.tensor([seen.index(c) for c, v in val_s])
            lg = torch.stack([model.score_class(X, nodes[c], ce_comp[c])[1] for c in seen], 1)
            va = (lg.argmax(1) == y).float().mean().item()
        if va > best:
            best, pat = va, 0; best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            pat += 1
            if pat >= 15: break
    model.load_state_dict(best_state); model.eval()
    return model, ce_comp

def dcfa_logits(model, X, allcls, nodes, ce_comp):
    with torch.no_grad():
        return torch.stack([model.score_class(X, nodes[c], ce_comp[c])[1] for c in allcls], 1)

def clip_logits(X, allcls, protos):
    return 100*F.normalize(X.mean(1), dim=-1) @ torch.stack([protos[c] for c in allcls]).T
