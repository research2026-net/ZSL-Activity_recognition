#!/usr/bin/env python3
"""
SOTA ZSL Baseline Comparison — Wheelchair Activity Dataset
==========================================================
Evaluates 5 standard GZSL baselines on the same 4-class wheelchair dataset
using the identical LOCO protocol as the main pipeline, then compares against
our NSCN+DCFA model (results.json).

Usage:  python sota_comparison.py

Outputs (saved to same folder as this script):
  gzsl_sota_comparison.png  — bar chart of mean HM + per-trial heat map
  gzsl_sota_results.json    — numerical results for all models
"""

import os, json, random, math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import clip as openai_clip
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent.resolve()
OUT_ROOT   = SCRIPT_DIR / 'gzsl_outputs'

CLASSES  = ['drinking', 'eating', 'stress_ball_activity', 'writing_reading']
SEED     = 42
VAL_FRAC = 0.15
DEVICE   = 'cuda' if torch.cuda.is_available() else 'cpu'

# Gamma calibration grid (same bounds as main pipeline)
GAMMA_MAX  = 5.0
GAMMA_STEP = 0.05

print(f"\n{'='*60}")
print(f"  GZSL SOTA Comparison | device={DEVICE}")
print(f"{'='*60}\n")


# ── Data loading helpers ──────────────────────────────────────────────────────

def load_features():
    """Load mean-pooled CLIP frame features per video.
    Returns {cls: {stem: Tensor[512]}}
    Raw files store {stem: Tensor[32, 512]} → we mean-pool to [512].
    """
    rf = OUT_ROOT / 'phase2' / 'raw_features'
    feats = {}
    for cls in CLASSES:
        raw = torch.load(rf / f'{cls}.pt', map_location='cpu')
        feats[cls] = {stem: t.mean(0) for stem, t in raw.items()}
    return feats


def load_splits():
    """Returns (video_split, trials) from phase0/splits.json."""
    splits = json.loads((OUT_ROOT / 'phase0' / 'splits.json').read_text())
    return splits['video_split'], splits['trials']


def split_trainval(vid_list, val_frac, seed, tid, cls):
    """Replicate pipeline's deterministic trainval→train/val split."""
    vids = vid_list[:]
    rng  = random.Random(f"{seed}_trainval_{tid}_{cls}")
    rng.shuffle(vids)
    nv = max(1, round(len(vids) * val_frac))
    return vids[nv:], vids[:nv]   # (train, val)


# ── CLIP text embeddings ──────────────────────────────────────────────────────

PROMPT_TEMPLATES = [
    "a video of a person {}",
    "a person performing {}",
    "a wheelchair user doing {}",
    "{} activity with hands",
]

def get_clip_text_embeddings(clip_model):
    """Returns {cls: Tensor[512]} prompt-ensembled, L2-normalised."""
    embeds = {}
    with torch.no_grad():
        for cls in CLASSES:
            name  = cls.replace('_', ' ')
            texts = [t.format(name) for t in PROMPT_TEMPLATES]
            toks  = openai_clip.tokenize(texts).to(DEVICE)
            e     = F.normalize(clip_model.encode_text(toks).float(), dim=-1)
            embeds[cls] = F.normalize(e.mean(0), dim=-1)
    return embeds


# ── Score / calibration / eval helpers ───────────────────────────────────────

def gzsl_eval(scores, labels, seen_classes, unseen_class, all_classes, gamma=0.0):
    """
    scores : Tensor [N, C]
    labels : Tensor [N]  (indices into all_classes)
    Returns S, U, HM after applying seen-class penalty gamma.
    """
    sc = scores.clone()
    for i, c in enumerate(all_classes):
        if c in seen_classes:
            sc[:, i] -= gamma

    preds = sc.argmax(1)
    seen_mask   = torch.tensor([all_classes[l] in seen_classes for l in labels.tolist()])
    unseen_mask = torch.tensor([all_classes[l] == unseen_class for l in labels.tolist()])

    S  = (preds[seen_mask]   == labels[seen_mask]).float().mean().item()   if seen_mask.sum()   > 0 else 0.0
    U  = (preds[unseen_mask] == labels[unseen_mask]).float().mean().item() if unseen_mask.sum() > 0 else 0.0
    HM = 2 * S * U / (S + U) if (S + U) > 0 else 0.0
    return S, U, HM


def calibrate_gamma(scores_cal, labels_cal, seen_classes, unseen_class, all_classes):
    """Grid search over gamma on calibration split (seen-val + unseen-trainval)."""
    best_hm, best_g = -1.0, 0.0
    n_steps = int(GAMMA_MAX / GAMMA_STEP) + 1
    for gi in range(n_steps):
        g = gi * GAMMA_STEP
        _, _, hm = gzsl_eval(scores_cal, labels_cal, seen_classes, unseen_class, all_classes, gamma=g)
        if hm > best_hm:
            best_hm, best_g = hm, g
    return best_g


def build_matrix(feats, video_split, vids_per_class):
    """
    vids_per_class: {cls: [stem list]}
    Returns X [N, 512], y [N] (index into CLASSES), cls_order list
    """
    cls_order = [c for c in CLASSES if c in vids_per_class]
    xs, ys = [], []
    for ci, cls in enumerate(cls_order):
        for stem in vids_per_class[cls]:
            if stem in feats[cls]:
                xs.append(feats[cls][stem])
                ys.append(ci)
    if not xs:
        return torch.zeros(0, 512), torch.zeros(0, dtype=torch.long), cls_order
    return torch.stack(xs), torch.tensor(ys, dtype=torch.long), cls_order


def run_trial(model_fn, feats, video_split, trial):
    """
    Generic trial runner.  model_fn(X_train, y_train, seen_classes, text_embeds)
    must return a callable score_fn(X) → Tensor [N, n_all_classes].
    """
    tid    = trial['trial_id']
    seen   = trial['seen']
    unseen = trial['unseen'][0]
    all_cls = seen + [unseen]

    # ── Training data: seen trainval (full, for weight learning) ──
    seen_trainval = {c: video_split[c]['trainval'] for c in seen}
    X_tr, y_tr, _  = build_matrix(feats, video_split, seen_trainval)

    # ── Calibration split: seen-val + unseen-trainval ──
    seen_val_vids = {}
    for c in seen:
        _, val = split_trainval(video_split[c]['trainval'], VAL_FRAC, SEED, tid, c)
        seen_val_vids[c] = val
    un_train, _ = split_trainval(video_split[unseen]['trainval'], VAL_FRAC, SEED, tid, unseen)
    cal_vids = {**seen_val_vids, unseen: un_train}
    X_cal, y_cal, cal_order = build_matrix(feats, video_split, cal_vids)

    # ── Test split: seen-test + unseen-test ──
    test_vids = {c: video_split[c]['test'] for c in all_cls}
    X_test, y_test, test_order = build_matrix(feats, video_split, test_vids)

    # Re-index y_cal and y_test to all_cls ordering
    def reindex(y, src_order, tgt_order):
        tgt_map = {c: i for i, c in enumerate(tgt_order)}
        return torch.tensor([tgt_map[src_order[yi]] for yi in y.tolist()], dtype=torch.long)

    y_cal_r  = reindex(y_cal,  cal_order,  all_cls)
    y_test_r = reindex(y_test, test_order, all_cls)

    return X_tr, y_tr, seen, unseen, all_cls, X_cal, y_cal_r, X_test, y_test_r


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 1 — Direct CLIP (class-name cosine, single prompt, no training)
# ═══════════════════════════════════════════════════════════════════════════════
def run_direct_clip(feats, video_split, trials, clip_model):
    print("\n[1/5] Direct CLIP Zero-Shot (class name, single prompt)...")
    name_embeds = {}
    with torch.no_grad():
        for cls in CLASSES:
            name = cls.replace('_', ' ')
            tok  = openai_clip.tokenize([name]).to(DEVICE)
            e    = clip_model.encode_text(tok).float()
            name_embeds[cls] = F.normalize(e.squeeze(0), dim=-1).cpu()

    results = []
    for trial in trials:
        X_tr, y_tr, seen, unseen, all_cls, X_cal, y_cal, X_test, y_test = \
            run_trial(None, feats, video_split, trial)

        proto = torch.stack([name_embeds[c] for c in all_cls])   # [C, 512]
        X_cal_n  = F.normalize(X_cal,  dim=-1)
        X_test_n = F.normalize(X_test, dim=-1)

        sc_cal  = X_cal_n  @ proto.T
        sc_test = X_test_n @ proto.T

        gamma = calibrate_gamma(sc_cal, y_cal, seen, unseen, all_cls)
        S, U, HM = gzsl_eval(sc_test, y_test, seen, unseen, all_cls, gamma)
        print(f"  Trial {trial['trial_id']} unseen={unseen:22s} γ={gamma:.2f}  S={S:.4f}  U={U:.4f}  HM={HM:.4f}")
        results.append({'trial_id': trial['trial_id'], 'unseen': unseen,
                        'S': S, 'U': U, 'HM': HM, 'gamma': gamma})
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 2 — CLIP Prompt Ensemble (4 prompts averaged, no training)
# ═══════════════════════════════════════════════════════════════════════════════
def run_clip_ensemble(feats, video_split, trials, clip_model, text_embeds):
    print("\n[2/5] CLIP Prompt Ensemble (4 prompts, no training)...")
    results = []
    for trial in trials:
        X_tr, y_tr, seen, unseen, all_cls, X_cal, y_cal, X_test, y_test = \
            run_trial(None, feats, video_split, trial)

        proto = torch.stack([text_embeds[c] for c in all_cls])
        X_cal_n  = F.normalize(X_cal,  dim=-1)
        X_test_n = F.normalize(X_test, dim=-1)

        sc_cal  = X_cal_n  @ proto.T
        sc_test = X_test_n @ proto.T

        gamma = calibrate_gamma(sc_cal, y_cal, seen, unseen, all_cls)
        S, U, HM = gzsl_eval(sc_test, y_test, seen, unseen, all_cls, gamma)
        print(f"  Trial {trial['trial_id']} unseen={unseen:22s} γ={gamma:.2f}  S={S:.4f}  U={U:.4f}  HM={HM:.4f}")
        results.append({'trial_id': trial['trial_id'], 'unseen': unseen,
                        'S': S, 'U': U, 'HM': HM, 'gamma': gamma})
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 3 — ESZSL (Embarrassingly Simple ZSL, Romera-Paredes & Torr 2015)
# W* = (X'X + λI)^{-1} X'A (A'A + γ_e I)^{-1}
# score(x, a_c) = x W a_c
# ═══════════════════════════════════════════════════════════════════════════════
def run_eszsl(feats, video_split, trials, text_embeds, lam=1.0, gam_e=1.0):
    print(f"\n[3/5] ESZSL (λ={lam}, γ_e={gam_e})...")
    results = []
    for trial in trials:
        X_tr, y_tr, seen, unseen, all_cls, X_cal, y_cal, X_test, y_test = \
            run_trial(None, feats, video_split, trial)

        X_tr_n = F.normalize(X_tr, dim=-1)
        A_seen  = torch.stack([text_embeds[c] for c in seen])        # [S, 512]
        A_samp  = A_seen[y_tr]                                        # [N_tr, 512]

        # Closed-form: W = (X'X + λI)^{-1} X'A (A'A + γI)^{-1}
        XtX  = X_tr_n.T @ X_tr_n                                     # [512, 512]
        XtA  = X_tr_n.T @ A_samp                                      # [512, 512]
        AtA  = A_seen.T @ A_seen                                      # [512, 512]
        d    = XtX.shape[0]
        W    = torch.linalg.solve(
                   XtX + lam * torch.eye(d),
                   XtA @ torch.linalg.inv(AtA + gam_e * torch.eye(A_seen.shape[1]))
               )                                                       # [512, 512]

        A_all  = torch.stack([text_embeds[c] for c in all_cls])      # [C, 512]
        sc_cal  = F.normalize(X_cal,  dim=-1) @ W @ A_all.T
        sc_test = F.normalize(X_test, dim=-1) @ W @ A_all.T

        gamma = calibrate_gamma(sc_cal, y_cal, seen, unseen, all_cls)
        S, U, HM = gzsl_eval(sc_test, y_test, seen, unseen, all_cls, gamma)
        print(f"  Trial {trial['trial_id']} unseen={unseen:22s} γ={gamma:.2f}  S={S:.4f}  U={U:.4f}  HM={HM:.4f}")
        results.append({'trial_id': trial['trial_id'], 'unseen': unseen,
                        'S': S, 'U': U, 'HM': HM, 'gamma': gamma})
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 4 — SAE (Semantic AutoEncoder, Kodirov et al. 2017)
# min_W ||XW - A||² + λ||AW' - X||²   (W': pseudo-inverse direction)
# Simplified closed form: W = (X'X + λI)^{-1} X'A
# score(x, a_c) = cos(xW, a_c)
# ═══════════════════════════════════════════════════════════════════════════════
def run_sae(feats, video_split, trials, text_embeds, lam=5e-3):
    print(f"\n[4/5] SAE (λ={lam})...")
    results = []
    for trial in trials:
        X_tr, y_tr, seen, unseen, all_cls, X_cal, y_cal, X_test, y_test = \
            run_trial(None, feats, video_split, trial)

        X_tr_n = F.normalize(X_tr, dim=-1)
        A_seen  = torch.stack([text_embeds[c] for c in seen])
        A_samp  = A_seen[y_tr]

        # W: visual → semantic
        XtX = X_tr_n.T @ X_tr_n
        d   = XtX.shape[0]
        W   = torch.linalg.solve(XtX + lam * torch.eye(d), X_tr_n.T @ A_samp)

        A_all   = F.normalize(torch.stack([text_embeds[c] for c in all_cls]), dim=-1)
        proj_cal  = F.normalize(F.normalize(X_cal,  dim=-1) @ W, dim=-1)
        proj_test = F.normalize(F.normalize(X_test, dim=-1) @ W, dim=-1)

        sc_cal  = proj_cal  @ A_all.T
        sc_test = proj_test @ A_all.T

        gamma = calibrate_gamma(sc_cal, y_cal, seen, unseen, all_cls)
        S, U, HM = gzsl_eval(sc_test, y_test, seen, unseen, all_cls, gamma)
        print(f"  Trial {trial['trial_id']} unseen={unseen:22s} γ={gamma:.2f}  S={S:.4f}  U={U:.4f}  HM={HM:.4f}")
        results.append({'trial_id': trial['trial_id'], 'unseen': unseen,
                        'S': S, 'U': U, 'HM': HM, 'gamma': gamma})
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 5 — ALE (Attribute Label Embedding, Akata et al. 2016)
# Learn W: score(x, a) = W(x) · a   with max-margin ranking loss
# ═══════════════════════════════════════════════════════════════════════════════
def run_ale(feats, video_split, trials, text_embeds,
            n_epochs=400, lr=5e-4, margin=1.0):
    print(f"\n[5/5] ALE (epochs={n_epochs}, lr={lr}, margin={margin})...")
    results = []
    for trial in trials:
        X_tr, y_tr, seen, unseen, all_cls, X_cal, y_cal, X_test, y_test = \
            run_trial(None, feats, video_split, trial)

        X_tr_n = F.normalize(X_tr, dim=-1)
        A_seen  = torch.stack([text_embeds[c] for c in seen])   # [S, 512]

        # Linear projection head
        W = nn.Linear(512, 512, bias=False)
        nn.init.xavier_uniform_(W.weight)
        opt = optim.Adam(W.parameters(), lr=lr, weight_decay=1e-5)

        best_loss, patience, wait = 1e9, 30, 0
        best_W = None

        for ep in range(n_epochs):
            W.train()
            proj   = W(X_tr_n)                     # [N, 512]
            scores = proj @ A_seen.T               # [N, S]
            # Structured hinge: max(0, margin - correct + wrong)
            correct = scores.gather(1, y_tr.view(-1, 1))   # [N, 1]
            loss    = F.relu(margin - correct + scores).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if loss.item() < best_loss - 1e-5:
                best_loss = loss.item()
                best_W    = {k: v.clone() for k, v in W.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

        if best_W is not None:
            W.load_state_dict(best_W)

        A_all = torch.stack([text_embeds[c] for c in all_cls])

        W.eval()
        with torch.no_grad():
            sc_cal  = W(F.normalize(X_cal,  dim=-1)) @ A_all.T
            sc_test = W(F.normalize(X_test, dim=-1)) @ A_all.T

        gamma = calibrate_gamma(sc_cal, y_cal, seen, unseen, all_cls)
        S, U, HM = gzsl_eval(sc_test, y_test, seen, unseen, all_cls, gamma)
        print(f"  Trial {trial['trial_id']} unseen={unseen:22s} γ={gamma:.2f}  S={S:.4f}  U={U:.4f}  HM={HM:.4f}")
        results.append({'trial_id': trial['trial_id'], 'unseen': unseen,
                        'S': S, 'U': U, 'HM': HM, 'gamma': gamma})
    return results


# ── Mean helper ───────────────────────────────────────────────────────────────

def mean_results(results):
    S  = sum(r['S']  for r in results) / len(results)
    U  = sum(r['U']  for r in results) / len(results)
    HM = sum(r['HM'] for r in results) / len(results)
    return {'S': round(S, 4), 'U': round(U, 4), 'HM': round(HM, 4)}


# ── Plotting ──────────────────────────────────────────────────────────────────

def make_comparison_plot(all_model_results, save_path):
    model_names = list(all_model_results.keys())
    means       = [all_model_results[m]['mean'] for m in model_names]
    hm_vals     = [m['HM'] * 100 for m in means]
    s_vals      = [m['S']  * 100 for m in means]
    u_vals      = [m['U']  * 100 for m in means]

    n = len(model_names)
    x = np.arange(n)
    w = 0.25

    # ── colour scheme ──
    OUR_IDX  = model_names.index('Ours (NSCN+DCFA)')
    base_col = '#4C72B0'
    our_col  = '#C44E52'

    bar_col_hm = [our_col if i == OUR_IDX else base_col for i in range(n)]
    bar_col_s  = [our_col if i == OUR_IDX else '#55A868' for i in range(n)]
    bar_col_u  = [our_col if i == OUR_IDX else '#DD8452' for i in range(n)]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor('#F8F9FA')
    for ax in axes:
        ax.set_facecolor('#F8F9FA')

    # ── LEFT: grouped bar chart (HM / S / U) ──
    ax1 = axes[0]
    bars_hm = ax1.bar(x - w, hm_vals, w, label='HM', color=bar_col_hm, edgecolor='white', linewidth=0.8)
    bars_s  = ax1.bar(x,     s_vals,  w, label='S (seen)',   color=bar_col_s,  edgecolor='white', linewidth=0.8, alpha=0.85)
    bars_u  = ax1.bar(x + w, u_vals,  w, label='U (unseen)', color=bar_col_u,  edgecolor='white', linewidth=0.8, alpha=0.85)

    # Value labels on HM bars only
    for bar, val in zip(bars_hm, hm_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.7,
                 f'{val:.1f}%', ha='center', va='bottom', fontsize=8.5,
                 fontweight='bold' if hm_vals.index(val) == OUR_IDX else 'normal')

    ax1.set_xticks(x)
    short_names = [m.replace(' (NSCN+DCFA)', '\n(Ours)') for m in model_names]
    ax1.set_xticklabels(short_names, fontsize=9)
    ax1.set_ylabel('Accuracy (%)', fontsize=11)
    ax1.set_title('GZSL Performance: SOTA Baselines vs. Our Method\n(4-class Wheelchair Dataset, LOCO Protocol)',
                  fontsize=11, fontweight='bold', pad=12)
    ax1.set_ylim(0, 110)
    ax1.yaxis.grid(True, linestyle='--', alpha=0.5)
    ax1.set_axisbelow(True)
    ax1.spines[['top', 'right']].set_visible(False)
    ax1.legend(fontsize=9, loc='upper left')

    # Highlight our bar
    for bar in bars_hm:
        if bars_hm.index(bar) == OUR_IDX:
            bar.set_edgecolor('#8B0000')
            bar.set_linewidth(2)

    # ── RIGHT: per-trial HM heat map ──
    ax2 = axes[1]
    trial_labels = [f"T{r['trial_id']}\n(unseen={r['unseen'][:7]})"
                    for r in list(all_model_results.values())[0]['per_trial']]

    hm_matrix = np.zeros((n, 4))
    for mi, name in enumerate(model_names):
        for ti, r in enumerate(all_model_results[name]['per_trial']):
            hm_matrix[mi, ti] = r['HM'] * 100

    im = ax2.imshow(hm_matrix, aspect='auto', cmap='RdYlGn', vmin=40, vmax=100)
    ax2.set_xticks(range(4))
    ax2.set_xticklabels(trial_labels, fontsize=8.5)
    ax2.set_yticks(range(n))
    ax2.set_yticklabels(short_names, fontsize=9)
    ax2.set_title('Per-Trial HM (%) by Model', fontsize=11, fontweight='bold', pad=12)

    for i in range(n):
        for j in range(4):
            val = hm_matrix[i, j]
            ax2.text(j, i, f'{val:.1f}', ha='center', va='center',
                     fontsize=9, fontweight='bold' if i == OUR_IDX else 'normal',
                     color='white' if val < 55 or val > 88 else 'black')

    # Bold border around our row
    rect = plt.Rectangle((-0.5, OUR_IDX - 0.5), 4, 1,
                          linewidth=2.5, edgecolor='#C44E52', facecolor='none')
    ax2.add_patch(rect)

    plt.colorbar(im, ax=ax2, label='HM (%)', fraction=0.04, pad=0.04)

    plt.tight_layout(pad=2.5)
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    print(f"\n  Saved: {save_path}")
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading visual features from phase2/raw_features/...")
    feats = load_features()
    for cls in CLASSES:
        print(f"  {cls}: {len(feats[cls])} videos")

    print("\nLoading splits from phase0/splits.json...")
    video_split, trials = load_splits()

    print("\nLoading CLIP ViT-B/32 and computing text embeddings...")
    clip_model, _ = openai_clip.load("ViT-B/32", device=DEVICE)
    clip_model.eval()
    text_embeds = get_clip_text_embeddings(clip_model)

    # ── Run baselines ──
    res_direct   = run_direct_clip(feats,   video_split, trials, clip_model)
    res_ensemble = run_clip_ensemble(feats, video_split, trials, clip_model, text_embeds)
    res_eszsl    = run_eszsl(feats,         video_split, trials, text_embeds)
    res_sae      = run_sae(feats,           video_split, trials, text_embeds)
    res_ale      = run_ale(feats,           video_split, trials, text_embeds)

    # ── Load our model's results ──
    our_results_path = OUT_ROOT / 'phase5' / 'results.json'
    if our_results_path.exists():
        our_json = json.loads(our_results_path.read_text())
        our_per_trial = []
        for r in our_json['per_trial']:
            our_per_trial.append({
                'trial_id': r['trial_id'],
                'unseen':   r['unseen'],
                'S':        r['S'],
                'U':        r['U'],
                'HM':       r['HM'],
            })
        our_mean = our_json['mean']
    else:
        print("\n  WARNING: phase5/results.json not found — skipping our model.")
        our_per_trial = []
        our_mean = {'S': 0, 'U': 0, 'HM': 0}

    # ── Assemble results ──
    all_model_results = {
        'Direct CLIP':        {'per_trial': res_direct,   'mean': mean_results(res_direct)},
        'CLIP Ensemble':      {'per_trial': res_ensemble, 'mean': mean_results(res_ensemble)},
        'ESZSL':              {'per_trial': res_eszsl,    'mean': mean_results(res_eszsl)},
        'SAE':                {'per_trial': res_sae,      'mean': mean_results(res_sae)},
        'ALE':                {'per_trial': res_ale,      'mean': mean_results(res_ale)},
        'Ours (NSCN+DCFA)':  {'per_trial': our_per_trial, 'mean': our_mean},
    }

    # ── Print summary table ──
    print(f"\n{'='*72}")
    print(f"  {'Model':<22}  {'Mean S':>7}  {'Mean U':>7}  {'Mean HM':>8}")
    print(f"  {'-'*22}  {'-'*7}  {'-'*7}  {'-'*8}")
    for name, data in all_model_results.items():
        m = data['mean']
        marker = ' ◄' if 'Ours' in name else ''
        print(f"  {name:<22}  {m['S']*100:>6.2f}%  {m['U']*100:>6.2f}%  {m['HM']*100:>7.2f}%{marker}")
    print(f"{'='*72}\n")

    # ── Save JSON ──
    json_path = SCRIPT_DIR / 'gzsl_sota_results.json'
    with open(json_path, 'w') as f:
        json.dump(all_model_results, f, indent=2)
    print(f"  Results saved: {json_path}")

    # ── Save plot ──
    plot_path = SCRIPT_DIR / 'gzsl_sota_comparison.png'
    make_comparison_plot(all_model_results, plot_path)

    print("\nDone.")


if __name__ == '__main__':
    main()
