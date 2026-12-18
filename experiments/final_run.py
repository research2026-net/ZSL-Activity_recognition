"""FINAL revision run (round 2). Same 15 splits x (4 one-unseen + 6 two-unseen) folds and
same seeds as stats_run.py, but saves the raw score matrices of every model so that every
number in the revised manuscript is computed post hoc from one artefact (final_logits/).

Strictly inductive: no unseen-class video is used for training, model selection or any
hyper-parameter. Unseen classes are represented only by their text (class name /
descriptions / expert phrases), as is standard in zero-shot learning.

Saved per fold (final_logits/s{split}_f{fold}.pt):
  labels, videos, seen, unseen
  clip_desc     CLIP, 4 descriptive prompts per class (pipeline CLIP_DESCRIPTIONS) [N, C]
  clip_name     CLIP, class name only (= 'Direct CLIP' of sota_comparison.py)    [N, C]
  clip_generic  CLIP, 4 generic templates (= 'CLIP Ensemble' of sota_comparison) [N, C]
  clip_expert   CLIP text encoder on the 24 expert phrases, averaged            [N, C]
  clip_descexp  mean of the desc and expert class prototypes                    [N, C]
  dcfa_graph    NSCN-DCFA (full graph) compatibility logits                     [N, C]
  dcfa_noedge   NSCN-DCFA with self-loops only                                  [N, C]
  linprobe      logistic regression on pooled CLIP features (seen classes)      [N, S]
  eszsl/sae/ale baselines of sota_comparison.py (generic-template semantics)    [N, C]
"""
import argparse
_ap = argparse.ArgumentParser(description='Repeated-split run; saves the score matrices of every model.')
_ap.add_argument('--out', default='final_logits', help='output folder (existing files are skipped)')
_ap.add_argument('--splits', type=int, default=15, help='number of repeated splits (paper: 15)')
_ap.add_argument('--folds', type=int, nargs='*', default=None,
                 help='optional subset of fold ids (0-3: one unseen class, 10-15: two unseen classes)')
ARGS = _ap.parse_args()          # parsed before harness is imported (harness resets sys.argv)
import sys, os, json, time, itertools, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
import clip as oc
from harness import *
from trainer import *
import harness, gc

N_SPLITS = ARGS.splits
OD = ARGS.out; os.makedirs(OD, exist_ok=True)

# ---------------- text prototypes (CLIP), computed once ----------------
protos_desc, phr = clip_text()
m = harness._CLIP['model']
def enc(txts):
    with torch.no_grad():
        return F.normalize(m.encode_text(oc.tokenize(txts, truncate=True)).float(), dim=-1)
TEMPL = ["a video of a person {}", "a person performing {}", "a wheelchair user doing {}", "{} activity with hands"]
P = {'clip_desc': protos_desc,
     'clip_name': {c: enc([c.replace('_', ' ')])[0] for c in CLASSES},
     'clip_generic': {c: F.normalize(enc([t.format(c.replace('_', ' ')) for t in TEMPL]).mean(0), dim=-1) for c in CLASSES},
     'clip_expert': {c: F.normalize(phr[c].mean(0), dim=-1) for c in CLASSES}}
P['clip_descexp'] = {c: F.normalize(P['clip_desc'][c] + P['clip_expert'][c], dim=-1) for c in CLASSES}
torch.save(P, os.path.join(OD, 'text_prototypes.pt'))
harness._CLIP.pop('model', None); del m; gc.collect()
A = P['clip_generic']   # semantics used by ESZSL/SAE/ALE in sota_comparison.py

def eszsl(Xtr, ytr, seen, allc, lam=1.0, gam_e=1.0):
    As = torch.stack([A[c] for c in seen]); Asamp = As[ytr]
    W = torch.linalg.solve(Xtr.T @ Xtr + lam*torch.eye(512), Xtr.T @ Asamp @ torch.linalg.inv(As.T @ As + gam_e*torch.eye(512)))
    return lambda X: X @ W @ torch.stack([A[c] for c in allc]).T

def sae(Xtr, ytr, seen, allc, lam=5e-3):
    As = torch.stack([A[c] for c in seen])
    W = torch.linalg.solve(Xtr.T @ Xtr + lam*torch.eye(512), Xtr.T @ As[ytr])
    Aall = F.normalize(torch.stack([A[c] for c in allc]), dim=-1)
    return lambda X: F.normalize(X @ W, dim=-1) @ Aall.T

def ale(Xtr, ytr, seen, allc, seed, n_epochs=400, lr=5e-4, margin=1.0):
    torch.manual_seed(seed)
    As = torch.stack([A[c] for c in seen])
    W = nn.Linear(512, 512, bias=False); nn.init.xavier_uniform_(W.weight)
    opt = torch.optim.Adam(W.parameters(), lr=lr, weight_decay=1e-5)
    best, wait, bw = 1e9, 0, None
    for ep in range(n_epochs):
        sc = W(Xtr) @ As.T; cor = sc.gather(1, ytr.view(-1, 1))
        loss = F.relu(margin - cor + sc).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if loss.item() < best - 1e-5: best, wait, bw = loss.item(), 0, {k: v.clone() for k, v in W.state_dict().items()}
        else:
            wait += 1
            if wait >= 30: break
    W.load_state_dict(bw); W.eval()
    Aall = torch.stack([A[c] for c in allc])
    return lambda X: W(X).detach() @ Aall.T

G = {'graph': graphs_for(), 'noedge': graphs_for(no_edges=True)}
t0 = time.time()
for si in range(N_SPLITS):
    ss = None if si == 0 else 2000+si
    vs = video_split(ss)
    folds = [(t['trial_id'], t['seen'], t['unseen']) for t in SPLITS['trials']]
    for k, un in enumerate(itertools.combinations(CLASSES, 2)):
        folds.append((10+k, [c for c in CLASSES if c not in un], list(un)))
    for tid, seen, unseen in folds:
        if ARGS.folds is not None and tid not in ARGS.folds: continue
        fn = os.path.join(OD, f's{si}_f{tid}.pt')
        if os.path.exists(fn): continue
        allc = seen+unseen
        test = [(c, v) for c in allc for v in vs[c]['test']]
        lbl = torch.tensor([allc.index(c) for c, v in test]); X = torch.stack([lf(c)[v] for c, v in test])
        Xp = F.normalize(X.mean(1), dim=-1)
        rec = {'labels': lbl, 'videos': [f'{c}/{v}' for c, v in test], 'seen': seen, 'unseen': unseen}
        for name, pr in P.items():
            rec[name] = 100*Xp @ torch.stack([pr[c] for c in allc]).T
        for gname, g in G.items():
            _, nodes, comp = train_nscn(vs, tid, seen, g, seed_off=si*7)
            mdl, cc = train_dcfa(vs, tid, seen, unseen, nodes, comp, protos_desc, seed_off=si*7)
            rec[f'dcfa_{gname}'] = dcfa_logits(mdl, X, allc, nodes, cc)
        # linear probe (identical to stats_run.py: train part of seen trainval)
        trX, trY = [], []
        for c in seen:
            t, _ = get_tv(vs, tid, c); trX += [pooled(c, v) for v in t]; trY += [seen.index(c)]*len(t)
        lp = torch.tensor(LogisticRegression(max_iter=2000, C=10).fit(torch.stack(trX).numpy(), trY).decision_function(Xp.numpy())).float()
        if lp.dim() == 1: lp = torch.stack([-lp, lp], 1)
        rec['linprobe'] = lp
        # ESZSL / SAE / ALE exactly as sota_comparison.py (weights on full seen trainval)
        Xtr = torch.stack([pooled(c, v) for c in seen for v in vs[c]['trainval']])
        ytr = torch.tensor([seen.index(c) for c in seen for v in vs[c]['trainval']])
        rec['eszsl'] = eszsl(Xtr, ytr, seen, allc)(Xp)
        rec['sae'] = sae(Xtr, ytr, seen, allc)(Xp)
        rec['ale'] = ale(Xtr, ytr, seen, allc, seed=3000+tid+si*7)(Xp)
        torch.save(rec, fn)
    print(f'split {si} done {time.time()-t0:.0f}s', flush=True)
print('ALL DONE')
