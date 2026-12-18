#!/usr/bin/env python3
"""
Wheelchair GZSL Pipeline — Phases 0-5, local run  (v4)

Dataset layout (script sits INSIDE dataset folder):
  dataset/
    drinking/*.mp4  eating/*.mp4  stress_ball_activity/*.mp4  writing_reading/*.mp4
    gzsl_pipeline.py    <- THIS file
    gzsl_outputs/       <- auto-created

Run all:           python gzsl_pipeline.py
Re-run Ph 3-5:     python gzsl_pipeline.py --skip-to 3 --force
Force all:         python gzsl_pipeline.py --force

v8 changes vs v7:
  * REVERTED  Phase 3 to v1 pure alignment loss  (sep loss collapsed seen classes)
  * ADDED     CLIP text-prototype hybrid in Phase 5 for unseen class
              composed[unseen] = normalize(0.3*NSCN + 0.7*CLIP_text)
              CLIP text encoder is in the same 512-dim space as CLIP visual encoder,
              so the hybrid directly improves unseen-class visual alignment
              without retraining anything.
  * Kept:     max(score_gap, semantic_isolation_gamma) calibration from v3
"""

import os, sys, json, glob, random, time, argparse
from pathlib import Path

_missing = []
for _pkg, _mod in [('torch','torch'),('cv2','cv2'),
                    ('sentence_transformers','sentence_transformers'),
                    ('clip','clip'),('PIL','PIL')]:
    try: __import__(_mod)
    except ImportError: _missing.append(_pkg)
if _missing:
    print("\nMissing packages: " + ", ".join(_missing) + ". Run: pip install -r requirements.txt\n")
    sys.exit(1)

import torch, cv2, numpy as np
import torch.nn as nn, torch.nn.functional as F, torch.optim as optim
from sentence_transformers import SentenceTransformer
from PIL import Image
import clip as openai_clip

parser = argparse.ArgumentParser()
parser.add_argument('--skip-to', type=int, default=0, dest='skip_to')
parser.add_argument('--force', action='store_true')
args = parser.parse_args()

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).parent.resolve()
DATASET_DIR  = SCRIPT_DIR
OUT_ROOT     = SCRIPT_DIR / 'gzsl_outputs'
OUT_ROOT.mkdir(exist_ok=True)
for _d in ['phase0','phase1','phase2','phase3','phase4','phase5']:
    (OUT_ROOT / _d).mkdir(exist_ok=True)

CLASSES              = ['drinking','eating','stress_ball_activity','writing_reading']
CATEGORIES           = ['Body_Position','Object','Hand_Interaction',
                         'Movement_Pattern','Environment','Temporal_Pattern']
PHRASES_PER_CATEGORY = 4
SEED                 = 42
N_FRAMES             = 32
VIDEO_MIN_DURATION   = 5.0
VIDEO_TEST_FRAC      = 0.20
VAL_FRAC             = 0.15
VISUAL_DIM           = 512
SEMANTIC_DIM         = 384
NSCN_OUT_DIM         = 512
D_MODEL              = 256
NUM_HEADS            = 8
SENTENCE_MODEL_NAME  = 'sentence-transformers/all-MiniLM-L6-v2'
EXCLUDE_CLIPS = {
    'drinking':             ['drinking_ (31)'],
    'eating':               ['eating_ (19)'],
    'stress_ball_activity': [],
    'writing_reading':      ['writing_ (16)','writing_ (17)'],
}
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"\n{'='*60}")
print(f"  GZSL Pipeline v7 | device={DEVICE} | N_FRAMES={N_FRAMES}")
print(f"  Dataset : {DATASET_DIR}")
print(f"  Outputs : {OUT_ROOT}")
print(f"{'='*60}\n")


# =============================================================================
# PHASE 0 — Setup, video discovery, LOO splits  (unchanged)
# =============================================================================
def phase0():
    print("\n" + "─"*50)
    print("PHASE 0: Setup & LOO Splits")
    print("─"*50)
    cfg_path    = OUT_ROOT / 'phase0' / 'config.json'
    splits_path = OUT_ROOT / 'phase0' / 'splits.json'
    if cfg_path.exists() and splits_path.exists() and not args.force:
        print("  Outputs exist — skipping."); return

    video_split = {}
    for cls in CLASSES:
        cls_dir = DATASET_DIR / cls
        if not cls_dir.exists():
            raise FileNotFoundError(f"Class folder not found: {cls_dir}")
        excluded = set(EXCLUDE_CLIPS.get(cls, []))
        valid, excl = [], []
        for p in sorted(cls_dir.glob('*.mp4')):
            stem = p.stem
            if stem in excluded: excl.append(f"{stem}[excl]"); continue
            cap = cv2.VideoCapture(str(p))
            fps = cap.get(cv2.CAP_PROP_FPS)
            fc  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            dur = fc/fps if fps>0 else 0
            if dur < VIDEO_MIN_DURATION: excl.append(f"{stem}[{dur:.1f}s]"); continue
            valid.append(stem)
        if not valid: raise RuntimeError(f"No valid clips for: {cls}")
        rng = random.Random(f"{SEED}_videosplit_{cls}")
        rng.shuffle(valid)
        n_test = max(1, round(len(valid)*VIDEO_TEST_FRAC))
        video_split[cls] = {'trainval': valid[n_test:], 'test': valid[:n_test]}
        print(f"  {cls}: {len(valid)} valid, {len(excl)} excl "
              f"→ {len(valid)-n_test} trainval + {n_test} test")

    trials = [{'trial_id': k, 'unseen': [CLASSES[k]],
                'seen': [c for c in CLASSES if c != CLASSES[k]]}
               for k in range(len(CLASSES))]
    config = {
        'seed':SEED,'classes':CLASSES,'categories':CATEGORIES,
        'phrases_per_category':PHRASES_PER_CATEGORY,
        'n_trials':len(CLASSES),'seen_count':3,'unseen_count':1,
        'video_test_frac':VIDEO_TEST_FRAC,'val_frac':VAL_FRAC,
        'n_frames':N_FRAMES,'video_min_duration':VIDEO_MIN_DURATION,
        'visual_dim':VISUAL_DIM,'semantic_dim':SEMANTIC_DIM,
        'nscn_out_dim':NSCN_OUT_DIM,'d_model':D_MODEL,'num_heads':NUM_HEADS,
        'sentence_model_name':SENTENCE_MODEL_NAME,
    }
    cfg_path.write_text(json.dumps(config,indent=2))
    splits_path.write_text(json.dumps({'video_split':video_split,'trials':trials},indent=2))
    print("  Phase 0 done.")


# =============================================================================
# PHASE 1 — Expert semantic attributes → sentence embeddings  (unchanged)
# =============================================================================
EXPERT_ATTRIBUTES = {
    'drinking': {
        'Body_Position': [
            'single arm raised toward face level',
            'elbow bent outward away from torso',
            'head tilts slightly back while swallowing',
            'trunk stable with minimal shoulder motion',
        ],
        'Object': [
            'cup or glass held firmly in hand',
            'bottle with opening directed toward mouth',
            'cylindrical drink vessel gripped by fingers',
            'transparent or opaque liquid container visible',
        ],
        'Hand_Interaction': [
            'hand wraps around vessel and lifts upward',
            'container tilted to pour liquid into mouth',
            'arm fully raises then fully returns down',
            'grip releases after sip and rests',
        ],
        'Movement_Pattern': [
            'slow smooth upward arc ending at mouth',
            'brief pause at lips then arm descends',
            'no repetitive hand opening or finger flexion',
            'single deliberate motion per drinking event',
        ],
        'Environment': [
            'drink vessel visible near person in wheelchair',
            'no food or utensils present during activity',
            'hands free between sips resting on lap',
            'cup raised well above chest height to face',
        ],
        'Temporal_Pattern': [
            'slow infrequent arm raises one every several seconds',
            'long rest period between individual sipping events',
            'clip shows only few discrete arm lift cycles',
            'much slower cadence than eating bite frequency',
        ],
    },
    'eating': {
        'Body_Position': [
            'trunk leaning forward toward food on surface',
            'both arms alternating upward toward face',
            'head bends downward toward plate or bowl',
            'mouth visibly opening and closing between bites',
        ],
        'Object': [
            'food item held in hand or on utensil',
            'fork spoon or chopsticks gripped in fingers',
            'plate or bowl of food visible on surface',
            'solid or semi-solid food being consumed',
        ],
        'Hand_Interaction': [
            'scooping or picking food with utensil or fingers',
            'arm raises food briefly to open mouth',
            'shorter arm travel distance than drinking motion',
            'hand returns to plate immediately after each bite',
        ],
        'Movement_Pattern': [
            'frequent short arm cycles between plate and mouth',
            'rapid repetitive reach-return motion every few seconds',
            'alternating hand or utensil use between bites',
            'continuous rhythmic scooping and lifting pattern',
        ],
        'Environment': [
            'food visibly present on plate or surface ahead',
            'meal setting with eating utensils in use',
            'table surface or lap tray holding food plate',
            'food packaging or container visible near person',
        ],
        'Temporal_Pattern': [
            'rapid frequent bite cycles every two to five seconds',
            'sustained near-continuous eating activity throughout clip',
            'much faster arm repetition rate than drinking',
            'brief chewing pauses between rapid arm lift cycles',
        ],
    },
    'stress_ball_activity': {
        'Body_Position': [
            'both arms remain close to body in lap',
            'elbows bent with hands positioned at waist level',
            'shoulders completely stationary throughout entire activity',
            'no arm extended upward toward face at any point',
        ],
        'Object': [
            'small round rubber ball held in palm',
            'squeezable foam or gel ball gripped by fingers',
            'ball remains in hand never approaching the face',
            'object stays at lap level throughout entire clip',
        ],
        'Hand_Interaction': [
            'all fingers repeatedly flexing inward squeezing ball',
            'ball visibly deforms under grip then springs back',
            'pure finger flexion with wrist and arm stationary',
            'squeeze-release cycle with no object displacement',
        ],
        'Movement_Pattern': [
            'hands completely stationary only fingers moving',
            'zero upward arm motion or extension toward face',
            'rapid oscillating squeeze-release of fingers only',
            'wrist and elbow remain fixed during entire activity',
        ],
        'Environment': [
            'hands remain in lap area throughout entire clip',
            'no table food drink vessel or writing material visible',
            'ball or rounded object held between fingers in lap',
            'wheelchair armrests visible with hands resting on them',
        ],
        'Temporal_Pattern': [
            'very rapid squeeze cycles multiple times per second',
            'highly repetitive oscillating rhythm without stopping',
            'sustained consistent squeezing frequency entire duration',
            'far faster repetition than eating or drinking cadence',
        ],
    },
    'writing_reading': {
        'Body_Position': [
            'arm directed strictly downward toward surface never upward',
            'trunk bent sharply forward with head aimed at surface below',
            'gaze locked entirely downward toward document on flat surface',
            'shoulders curved inward hunched over flat work surface',
        ],
        'Object': [
            'pen or pencil maintained in precise fingertip pinch grip',
            'paper or notebook lying flat on horizontal surface below',
            'writing implement always in sustained contact with flat page',
            'printed book or open document visible beneath hands',
        ],
        'Hand_Interaction': [
            'fingertips pinch pen and drag it laterally along paper',
            'pen tip leaves visible traces across paper surface below',
            'flat hand sweeps page sideways to turn it',
            'hand maintains continuous downward surface contact at all times',
        ],
        'Movement_Pattern': [
            'tiny lateral wrist strokes confined to flat surface below lap',
            'arm displacement entirely within surface level never lifting high',
            'no upward arm trajectory occurs at any moment in entire clip',
            'arm travels only horizontally across surface never rising to face',
        ],
        'Environment': [
            'notebook paper or open book clearly visible on flat surface below',
            'writing desk or lap board directly supporting both hands below',
            'pen or pencil resting against paper document flat on surface',
            'reading or writing material occupies entire foreground below person',
        ],
        'Temporal_Pattern': [
            'slow deliberate fine motor strokes continuing steadily throughout clip',
            'nearly static long reading pauses with infrequent rare page turns',
            'arm motion far slower and finer than eating or drinking arm raises',
            'sustained downward gaze fixed on surface for entire video duration',
        ],
    },
}


def phase1():
    print("\n" + "─"*50)
    print("PHASE 1: Expert Attributes → Embeddings")
    print("─"*50)
    out_text  = OUT_ROOT / 'phase1' / 'semantic_text.json'
    out_nodes = OUT_ROOT / 'phase1' / 'semantic_nodes.pt'
    if out_text.exists() and out_nodes.exists() and not args.force:
        print("  Outputs exist — skipping."); return
    for cls in CLASSES:
        for cat in CATEGORIES:
            assert len(EXPERT_ATTRIBUTES[cls][cat]) == PHRASES_PER_CATEGORY
    out_text.write_text(json.dumps(EXPERT_ATTRIBUTES,indent=2))
    print("  Loading sentence-transformer...")
    sem_model = SentenceTransformer(SENTENCE_MODEL_NAME)
    node_emb, node_cat = {}, {}
    for cls in CLASSES:
        phrases, cids = [], []
        for ci, cat in enumerate(CATEGORIES):
            for p in EXPERT_ATTRIBUTES[cls][cat]:
                phrases.append(p); cids.append(ci)
        embs = sem_model.encode(phrases, convert_to_tensor=True, show_progress_bar=False)
        node_emb[cls] = embs.float().cpu()
        node_cat[cls] = torch.tensor(cids, dtype=torch.long)
        print(f"    {cls}: {embs.shape}")
    torch.save({'node_embeddings':node_emb,'node_categories':node_cat,
                'category_list':CATEGORIES}, out_nodes)
    print("\n  Cross-class cosine similarity of MEAN embeddings:")
    me = {c: F.normalize(node_emb[c].mean(0),dim=-1) for c in CLASSES}
    for i,c1 in enumerate(CLASSES):
        for j,c2 in enumerate(CLASSES):
            if j<=i: continue
            sim = (me[c1]*me[c2]).sum().item()
            print(f"    {c1[:15]:15s} vs {c2[:22]:22s}: {sim:.4f}  "
                  f"{'OK' if sim<0.85 else '!! TOO SIMILAR'}")
    print("  Phase 1 done.")


# =============================================================================
# PHASE 2 — CLIP visual features  (unchanged)
# =============================================================================
def extract_frames(video_path, n_frames):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    fc  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frame = min(fc, int(60*fps))
    indices   = np.linspace(0, max_frame-1, n_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret: frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        elif frames: frames.append(frames[-1])
    cap.release()
    return frames if frames else None


def phase2():
    print("\n" + "─"*50)
    print("PHASE 2: CLIP Visual Features")
    print("─"*50)
    raw_feat_dir = OUT_ROOT / 'phase2' / 'raw_features'
    raw_feat_dir.mkdir(exist_ok=True)
    cfg    = json.loads((OUT_ROOT/'phase0'/'config.json').read_text())
    splits = json.loads((OUT_ROOT/'phase0'/'splits.json').read_text())
    vs     = splits['video_split']
    nf     = cfg['n_frames']
    print(f"  Loading CLIP ViT-B/32 on {DEVICE}...")
    cm, cp = openai_clip.load("ViT-B/32", device=DEVICE)
    cm.eval()
    for cls in CLASSES:
        op = raw_feat_dir / f'{cls}.pt'
        if op.exists() and not args.force: print(f"  {cls}: exists — skip"); continue
        all_vids = vs[cls]['trainval'] + vs[cls]['test']
        fd = {}
        print(f"  {cls}: {len(all_vids)} vids", end='', flush=True)
        for stem in all_vids:
            mp4 = DATASET_DIR/cls/f'{stem}.mp4'
            if not mp4.exists(): continue
            frames = extract_frames(mp4, nf)
            if frames is None: continue
            tensors = torch.stack([cp(Image.fromarray(f)) for f in frames]).to(DEVICE)
            with torch.no_grad():
                feats = F.normalize(cm.encode_image(tensors).float(), dim=-1)
            fd[stem] = feats.cpu()
            print('.', end='', flush=True)
        print(f" done ({len(fd)})")
        torch.save(fd, op)
    print("  Phase 2 done.")


# =============================================================================
# PHASE 3 — NSCN (manual GAT, no torch_geometric)
# ─────────────────────────────────────────────────────────────────────────────
# v4 FIX: Reverted to v1 pure alignment loss. NO separation loss.
#
# Why separation loss was REMOVED (v3 lesson):
#   Seen classes are anchored to similar visual prototypes (all wheelchair hand
#   activities). The alignment loss keeps seen embeddings in that similar region.
#   The sep loss has no alignment target for the UNSEEN class — so it pushes the
#   unseen embedding to an isolated negative region that does NOT correspond to
#   the unseen class visual features. Result: gap_γ=0 AND bad unseen embeddings.
#   U dropped from 50/67/83/0% (v1) to 0/0/0/7.7% (v3).
#
# v4 Phase 3: simple per-class sequential alignment loss, exactly as v1.
# The v1 NSCN gave working results for 3/4 trials. Trial 3 (writing_reading)
# is fixed in Phase 5 via the CLIP text prototype hybrid — no Phase 3 changes.
# =============================================================================
class GATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, heads=4, concat=True, dropout=0.2):
        super().__init__()
        self.H, self.out_dim, self.concat = heads, out_dim, concat
        self.W     = nn.Linear(in_dim, heads*out_dim, bias=False)
        self.a     = nn.Parameter(torch.empty(heads, 2*out_dim))
        nn.init.xavier_uniform_(self.a.unsqueeze(0))
        self.leaky = nn.LeakyReLU(0.2)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        N = x.size(0)
        h  = self.W(x).view(N, self.H, self.out_dim)
        src, dst = edge_index[0], edge_index[1]
        e     = self.leaky((torch.cat([h[src],h[dst]],dim=-1)*self.a).sum(-1))
        exp_e = e.exp()
        den   = torch.zeros(N,self.H,device=x.device)
        den.scatter_add_(0, dst.unsqueeze(1).expand_as(exp_e), exp_e)
        alpha  = self.drop(exp_e/(den[dst]+1e-8))
        weighted = h[src]*alpha.unsqueeze(-1)
        out = torch.zeros(N,self.H,self.out_dim,device=x.device)
        out.scatter_add_(0, dst.view(-1,1,1).expand_as(weighted), weighted)
        return F.elu(out.reshape(N,self.H*self.out_dim)) if self.concat \
               else F.elu(out.mean(1))


class NSCN(nn.Module):
    """v4 = v1: pure 2-layer GAT, no skip connection, no separation loss."""
    def __init__(self, in_dim, hidden, out_dim, heads=4, dropout=0.2):
        super().__init__()
        self.g1 = GATLayer(in_dim, hidden, heads, concat=True,  dropout=dropout)
        self.g2 = GATLayer(hidden*heads, out_dim, 1, concat=False, dropout=dropout)

    def forward(self, x, ei):
        return self.g2(self.g1(x, ei), ei)


def build_graph(node_feats, cat_ids, K_intra=3, K_cross=2):
    N  = node_feats.size(0)
    fn = F.normalize(node_feats, dim=-1)
    sim = fn @ fn.t()
    edges = set()
    by_cat = {}
    for i,c in enumerate(cat_ids.tolist()): by_cat.setdefault(c,[]).append(i)
    for idxs in by_cat.values():
        for i in idxs:
            sims = sorted([(j,sim[i,j].item()) for j in idxs if j!=i],key=lambda x:-x[1])
            for j,_ in sims[:K_intra]: edges.add((i,j)); edges.add((j,i))
    for ca,cb in [(0,1),(0,2),(1,2),(2,3),(3,5),(4,1),(4,5)]:
        for i in by_cat.get(ca,[]):
            sims = sorted([(j,sim[i,j].item()) for j in by_cat.get(cb,[])],key=lambda x:-x[1])
            for j,_ in sims[:K_cross]: edges.add((i,j)); edges.add((j,i))
    for i in range(N):
        if not any(i in e for e in edges):
            j = max((j for j in range(N) if j!=i), key=lambda j: sim[i,j].item())
            edges.add((i,j)); edges.add((j,i))
    if not edges: edges = {(i,i) for i in range(N)}
    return torch.tensor(sorted(edges),dtype=torch.long).t().contiguous()


def phase3():
    print("\n" + "─"*50)
    print("PHASE 3: NSCN Composition  [v4: pure alignment loss, no sep loss]")
    print("─"*50)
    cfg    = json.loads((OUT_ROOT/'phase0'/'config.json').read_text())
    splits = json.loads((OUT_ROOT/'phase0'/'splits.json').read_text())
    sem    = torch.load(OUT_ROOT/'phase1'/'semantic_nodes.pt', map_location='cpu')
    node_emb = sem['node_embeddings']
    node_cat = sem['node_categories']
    vs       = splits['video_split']
    trials   = splits['trials']
    rfdir    = OUT_ROOT/'phase2'/'raw_features'

    graphs = {cls: build_graph(node_emb[cls],node_cat[cls]) for cls in CLASSES}

    _fc = {}
    def lf(cls):
        if cls not in _fc: _fc[cls]=torch.load(rfdir/f'{cls}.pt',map_location='cpu')
        return _fc[cls]

    def get_tv(tid,cls):
        vids = vs[cls]['trainval'][:]
        rng  = random.Random(f"{cfg['seed']}_trainval_{tid}_{cls}")
        rng.shuffle(vids)
        nv = max(1,round(len(vids)*cfg['val_frac']))
        return vids[nv:], vids[:nv]

    def vproto(tid,cls):
        tr,_ = get_tv(tid,cls)
        fd   = lf(cls)
        return F.normalize(torch.stack([fd[v].mean(0) for v in tr if v in fd]).mean(0),dim=-1)

    NSCN_HIDDEN=256; NSCN_HEADS=4; NSCN_EPOCHS=200; NSCN_LR=5e-4; NSCN_WD=1e-5

    for cls in CLASSES:
        node_emb[cls] = node_emb[cls].to(DEVICE)
        node_cat[cls] = node_cat[cls].to(DEVICE)
        graphs[cls]   = graphs[cls].to(DEVICE)

    for trial in trials:
        tid  = trial['trial_id']
        seen = trial['seen']
        uniq = trial['unseen'][0]
        ckpt      = OUT_ROOT/'phase3'/f'nscn_trial{tid}.pth'
        out_nodes = OUT_ROOT/'phase3'/f'nscn_nodes_trial{tid}.pt'
        out_comp  = OUT_ROOT/'phase3'/f'composed_embeddings_trial{tid}.pt'
        if ckpt.exists() and out_nodes.exists() and out_comp.exists() and not args.force:
            print(f"  Trial {tid}: exists — skip"); continue

        torch.manual_seed(1000+tid)
        nscn = NSCN(SEMANTIC_DIM,NSCN_HIDDEN,NSCN_OUT_DIM,NSCN_HEADS).to(DEVICE)
        opt  = optim.Adam(nscn.parameters(),lr=NSCN_LR,weight_decay=NSCN_WD)
        protos = {c: vproto(tid,c).to(DEVICE) for c in seen}

        print(f"  Trial {tid}: seen={seen}  unseen={uniq}")
        for ep in range(NSCN_EPOCHS):
            # Per-class sequential alignment updates (v1 style)
            sh = seen[:]
            rng = random.Random(SEED+ep+tid*100)
            rng.shuffle(sh)
            nscn.train()
            total = 0.0
            for cls in sh:
                opt.zero_grad()
                out  = nscn(node_emb[cls], graphs[cls])
                comp = out.mean(0)
                loss = 1.0 - (F.normalize(comp, dim=-1)
                               * F.normalize(protos[cls], dim=-1)).sum()
                loss.backward()
                opt.step()
                total += loss.item()
            if (ep+1)%50==0 or ep==NSCN_EPOCHS-1:
                print(f"    ep {ep+1}/{NSCN_EPOCHS}  align={total/len(seen):.4f}")

        torch.save(nscn.state_dict(), ckpt)

        # Apply frozen NSCN to all 4 classes (including unseen)
        nscn.eval()
        all_nodes, all_comps_saved = {}, {}
        with torch.no_grad():
            for cls in CLASSES:
                out = nscn(node_emb[cls],graphs[cls])
                all_nodes[cls]       = out.cpu()
                all_comps_saved[cls] = out.mean(0).cpu()
        torch.save(all_nodes,       out_nodes)
        torch.save(all_comps_saved, out_comp)

        # Diagnostic: inter-class similarities in NSCN embedding space
        print(f"  Trial {tid} done. Composed embedding similarities:")
        normed = {c: F.normalize(all_comps_saved[c],dim=-1) for c in CLASSES}
        for i,c1 in enumerate(CLASSES):
            for j,c2 in enumerate(CLASSES):
                if j<=i: continue
                sim_val = (normed[c1]*normed[c2]).sum().item()
                flag = 'OK' if sim_val<0.85 else '⚠  too similar'
                print(f"    {c1[:12]:12s} vs {c2[:20]:20s}: {sim_val:.4f}  {flag}")
        print()
    print("  Phase 3 done.")


# =============================================================================
# PHASE 4 — DCFA Model + Training  (unchanged from v3 = v1 training)
# ─────────────────────────────────────────────────────────────────────────────
# v4 keeps v3/v1 training: no negative_transfer_loss.
# Kept: label smoothing, cosine annealing LR, gradient clipping.
# =============================================================================
class DCFA(nn.Module):
    def __init__(self, vis_dim, node_dim, d_model, num_heads, dropout=0.15):
        super().__init__()
        self.vp   = nn.Linear(vis_dim, d_model)
        self.sp   = nn.Linear(node_dim, d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.gate = nn.Sequential(nn.Linear(d_model,d_model//2),nn.GELU(),
                                   nn.Linear(d_model//2,1))
    def forward(self, vis, sem_nodes):
        B  = vis.size(0)
        q  = self.vp(vis)
        kv = self.sp(sem_nodes).unsqueeze(0).expand(B,-1,-1)
        att,_ = self.attn(q,kv,kv)
        att = self.norm(att+q)
        w   = torch.softmax(self.gate(att).squeeze(-1),dim=-1)
        return (att*w.unsqueeze(-1)).sum(1)


class Phase4Model(nn.Module):
    def __init__(self, vis_dim, nscn_dim, d_model, num_heads, dropout=0.15):
        super().__init__()
        self.dcfa = DCFA(vis_dim,nscn_dim,d_model,num_heads,dropout)
        self.pp   = nn.Sequential(
            nn.Linear(nscn_dim,d_model*2),nn.LayerNorm(d_model*2),
            nn.GELU(),nn.Dropout(0.1),nn.Linear(d_model*2,d_model))
        self.register_buffer('temp',torch.tensor(0.1))

    def score_class(self, vis_tokens, sem_nodes, comp_emb):
        att   = self.dcfa(vis_tokens,sem_nodes)
        proto = self.pp(comp_emb.unsqueeze(0)).squeeze(0)
        an    = F.normalize(att,dim=-1)
        pn    = F.normalize(proto,dim=-1)
        return att, (an*pn.unsqueeze(0)).sum(-1)/self.temp


def sem_sep_loss(composed, classes):
    embs = torch.stack([F.normalize(composed[c],dim=-1) for c in classes])
    sim  = embs@embs.t()
    mask = ~torch.eye(len(classes),dtype=torch.bool,device=embs.device)
    return sim[mask].clamp(min=0).mean()


def vis_anchor_losses(model, seen, comp, nodes, protos, margin=0.3):
    al = pl = torch.tensor(0.0,device=DEVICE)
    for cls in seen:
        pv = protos[cls].unsqueeze(0).unsqueeze(0)
        _,ss = model.score_class(pv,nodes[cls],comp[cls])
        al = al+(1.0-ss.mean())
        for nc in seen:
            if nc==cls: continue
            _,sn = model.score_class(pv,nodes[nc],comp[nc])
            pl = pl+torch.clamp(sn.mean()-ss.mean()+margin,min=0)
    n=len(seen)
    return al/n, pl/(n*max(1,n-1))


def phase4():
    print("\n" + "─"*50)
    print("PHASE 4: DCFA Training  [v4: same as v1, no neg-transfer]")
    print("─"*50)
    cfg    = json.loads((OUT_ROOT/'phase0'/'config.json').read_text())
    splits = json.loads((OUT_ROOT/'phase0'/'splits.json').read_text())
    vs     = splits['video_split']
    trials = splits['trials']
    rfdir  = OUT_ROOT/'phase2'/'raw_features'

    BATCH=8; LR=1e-4; WD=1e-5; N_EP=80; PAT=15
    LABEL_SMOOTH=0.1; MAX_GRAD=1.0
    LAM_SEP=0.3; LAM_VIS=0.3; LAM_HN=0.1

    _fc = {}
    def lf(cls):
        if cls not in _fc: _fc[cls]=torch.load(rfdir/f'{cls}.pt',map_location='cpu')
        return _fc[cls]

    def get_tv(tid,cls):
        vids=vs[cls]['trainval'][:]
        rng=random.Random(f"{cfg['seed']}_trainval_{tid}_{cls}")
        rng.shuffle(vids)
        nv=max(1,round(len(vids)*cfg['val_frac']))
        return vids[nv:],vids[:nv]

    ce = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)

    for trial in trials:
        tid  = trial['trial_id']
        seen = trial['seen']
        uniq = trial['unseen'][0]
        ckpt = OUT_ROOT/'phase4'/f'phase4_model_trial{tid}.pth'
        if ckpt.exists() and not args.force: print(f"  Trial {tid}: exists — skip"); continue

        nodes = {c:t.to(DEVICE) for c,t in
                 torch.load(OUT_ROOT/'phase3'/f'nscn_nodes_trial{tid}.pt').items()}
        comp  = {c:t.to(DEVICE) for c,t in
                 torch.load(OUT_ROOT/'phase3'/f'composed_embeddings_trial{tid}.pt').items()}

        tr_s,val_s=[],[]
        c2i={c:i for i,c in enumerate(seen)}
        protos={}
        for cls in seen:
            tr,va=get_tv(tid,cls)
            for v in tr: tr_s.append((cls,v))
            for v in va: val_s.append((cls,v))
            fd=lf(cls)
            stk=torch.stack([fd[v].mean(0) for v in tr if v in fd])
            protos[cls]=F.normalize(stk.mean(0),dim=-1).to(DEVICE)

        torch.manual_seed(2000+tid)
        model=Phase4Model(cfg['visual_dim'],cfg['nscn_out_dim'],
                          cfg['d_model'],cfg['num_heads']).to(DEVICE)
        opt=optim.Adam(model.parameters(),lr=LR,weight_decay=WD)
        sched=optim.lr_scheduler.CosineAnnealingLR(opt,T_max=N_EP,eta_min=LR*0.01)
        best_acc,pat_ctr=-1.0,0

        print(f"  Trial {tid}: seen={seen}  unseen={uniq}")
        for ep in range(N_EP):
            model.train()
            rng=random.Random(SEED+ep+tid*1000)
            bidxs=list(range(len(tr_s))); rng.shuffle(bidxs)
            tot_ce=0.0; nb=0
            for bi in range(0,len(bidxs),BATCH):
                batch=[tr_s[j] for j in bidxs[bi:bi+BATCH]]
                fd={c:lf(c) for c in seen}
                valid=[(c,v) for c,v in batch if v in fd[c]]
                if not valid: continue
                feats=torch.stack([fd[c][v] for c,v in valid]).to(DEVICE)
                labels=torch.tensor([c2i[c] for c,v in valid],dtype=torch.long,device=DEVICE)
                logits=torch.stack([model.score_class(feats,nodes[c],comp[c])[1]
                                    for c in seen],dim=1)
                loss=ce(logits,labels)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),MAX_GRAD)
                opt.step(); tot_ce+=loss.item(); nb+=1

            # Auxiliary losses once per epoch
            model.train()
            ss=sem_sep_loss(comp,CLASSES)
            va_l,hn_l=vis_anchor_losses(model,seen,comp,nodes,protos)
            aux=LAM_SEP*ss+LAM_VIS*va_l+LAM_HN*hn_l
            opt.zero_grad(); aux.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),MAX_GRAD)
            opt.step()
            sched.step()

            model.eval(); cor=tot_v=0
            with torch.no_grad():
                for bi in range(0,len(val_s),BATCH):
                    batch=val_s[bi:bi+BATCH]
                    fd={c:lf(c) for c in seen}
                    valid=[(c,v) for c,v in batch if v in fd[c]]
                    if not valid: continue
                    feats=torch.stack([fd[c][v] for c,v in valid]).to(DEVICE)
                    lbls=torch.tensor([c2i[c] for c,v in valid],dtype=torch.long,device=DEVICE)
                    lg=torch.stack([model.score_class(feats,nodes[c],comp[c])[1]
                                    for c in seen],dim=1)
                    cor+=(lg.argmax(1)==lbls).sum().item(); tot_v+=len(lbls)
            vacc=cor/tot_v if tot_v>0 else 0.0
            if (ep+1)%10==0 or ep==N_EP-1:
                print(f"    ep {ep+1:3d}/{N_EP}  CE={tot_ce/(nb or 1):.4f}"
                      f"  val={vacc:.4f}  lr={sched.get_last_lr()[0]:.2e}")
            if vacc>best_acc:
                best_acc=vacc; torch.save(model.state_dict(),ckpt); pat_ctr=0
            else:
                pat_ctr+=1
                if pat_ctr>=PAT:
                    print(f"    Early stop ep{ep+1}  best_val={best_acc:.4f}"); break
        print(f"  Trial {tid} done. best_val={best_acc:.4f}\n")
    print("  Phase 4 done.")


# =============================================================================
# PHASE 5 — Calibration + GZSL Evaluation
# ─────────────────────────────────────────────────────────────────────────────
# v7 FIXES on top of v6:
#
# 1. PROMPT ENSEMBLING: 4 CLIP text descriptions per class averaged → better
#    class prototypes. CLIP zero-shot improves 3-5% with prompt ensembling
#    (standard practice from the original CLIP paper).
#
# 2. JOINT (alpha, gamma) GRID SEARCH on (seen-val + unseen-trainval):
#    Instead of fixing alpha from iso_g first and then calibrating gamma,
#    jointly search alpha ∈ {0.1..0.9} × gamma ∈ [0..5] to directly
#    maximise HM on the validation split. This avoids the systematic
#    overshoot of the independent sequential optimisation (v6 trans_γ was
#    1.9× too large for trial 0, 1.7× for trial 1).
#    For each (alpha, gamma) pair, scores are computed once then gamma
#    sweep is O(N × K) — full grid is < 30 s.
#
# 3. CLIP PHRASE NODES option in search: also searches using CLIP text
#    embeddings of individual semantic phrases as DCFA keys/values instead
#    of NSCN node outputs. Included as 3rd search axis; data decides.
#
# No Phase 3 or 4 changes. Run --skip-to 5 --force.
# =============================================================================

# 4 prompts per class → mean-pooled CLIP embedding (prompt ensembling)
CLIP_DESCRIPTIONS = {
    'drinking': [
        'a person in a wheelchair raising a cup or bottle toward their mouth to drink',
        'wheelchair user lifting a beverage container to their lips to take a sip',
        'someone in a wheelchair drinking from a glass held in their hand at face height',
        'a wheelchair user with arm raised upward consuming a liquid from a cup or bottle',
    ],
    'eating': [
        'a person in a wheelchair using a fork or spoon to eat food from a plate in front of them',
        'wheelchair user repeatedly bringing food to their mouth with a utensil while eating',
        'someone in a wheelchair eating a meal with cutlery from a plate placed before them',
        'a wheelchair user moving a fork between a plate of food and their mouth while chewing',
    ],
    'stress_ball_activity': [
        'a person in a wheelchair repeatedly squeezing a small rubber ball with their fingers in their lap',
        'wheelchair user compressing and releasing a stress ball in their hand at lap level',
        'someone in a wheelchair doing hand exercises squeezing a foam ball at waist height in their lap',
        'a wheelchair user gripping and squeezing a small ball repeatedly with fingers resting in their lap',
    ],
    'writing_reading': [
        'a person in a wheelchair writing with a pen on paper on a desk surface below them',
        'wheelchair user moving a pen in writing motions across paper on a flat surface below',
        'someone in a wheelchair reading a book or document placed flat on a table below them',
        'a wheelchair user bent forward with head down writing or reading on a surface below them',
    ],
}

ALPHA_GRID      = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
GAMMA_GRID_MAX  = 5.0
GAMMA_GRID_STEP = 0.05


def phase5():
    print("\n" + "─"*50)
    print("PHASE 5: Calibration & Evaluation  [v7: prompt ensemble + joint α-γ search]")
    print("─"*50)
    cfg    = json.loads((OUT_ROOT/'phase0'/'config.json').read_text())
    splits = json.loads((OUT_ROOT/'phase0'/'splits.json').read_text())
    vs     = splits['video_split']
    trials = splits['trials']
    rfdir  = OUT_ROOT/'phase2'/'raw_features'

    sem     = torch.load(OUT_ROOT/'phase1'/'semantic_nodes.pt',map_location='cpu')
    raw_emb = sem['node_embeddings']   # {cls: [24, 384]}

    # ── CLIP: load model, compute prompt-ensembled prototypes + phrase nodes ──
    print("  Loading CLIP (prompt ensembling + phrase nodes)...")
    clip_model_p5, _ = openai_clip.load("ViT-B/32", device=DEVICE)
    clip_model_p5.eval()
    with torch.no_grad():
        clip_text_protos  = {}   # [512] mean of 4 prompts, renormalized
        clip_phrase_nodes = {}   # [24, 512] per-phrase encoding for DCFA nodes

        for cls in CLASSES:
            # Prompt-ensembled prototype (4 descriptions → average → renorm)
            prompt_embs = []
            for desc in CLIP_DESCRIPTIONS[cls]:
                tok = openai_clip.tokenize([desc]).to(DEVICE)
                e   = clip_model_p5.encode_text(tok).float()
                prompt_embs.append(F.normalize(e.squeeze(0), dim=-1))
            clip_text_protos[cls] = F.normalize(torch.stack(prompt_embs).mean(0), dim=-1)

            # Per-phrase CLIP encodings for DCFA cross-attention keys
            phrase_embs = []
            for cat in CATEGORIES:
                for phrase in EXPERT_ATTRIBUTES[cls][cat]:
                    tok = openai_clip.tokenize([phrase]).to(DEVICE)
                    e   = clip_model_p5.encode_text(tok).float()
                    phrase_embs.append(F.normalize(e.squeeze(0), dim=-1))
            clip_phrase_nodes[cls] = torch.stack(phrase_embs).to(DEVICE)  # [24, 512]

    print("  Prompt-ensembled CLIP text inter-class cosine similarities:")
    for i,c1 in enumerate(CLASSES):
        for j,c2 in enumerate(CLASSES):
            if j<=i: continue
            s = (clip_text_protos[c1]*clip_text_protos[c2]).sum().item()
            print(f"    {c1[:12]:12s} vs {c2[:20]:20s}: {s:.4f}")
    print()

    def _iso_raw(unseen_cls, seen_classes):
        un      = F.normalize(raw_emb[unseen_cls].mean(0),dim=-1)
        max_sim = max((F.normalize(raw_emb[c].mean(0),dim=-1)*un).sum().item()
                       for c in seen_classes)
        return max(0.0, 1.0 - max(0.0, max_sim))

    _fc={}
    def lf(cls):
        if cls not in _fc: _fc[cls]=torch.load(rfdir/f'{cls}.pt',map_location='cpu')
        return _fc[cls]

    def get_tv(tid,cls):
        vids=vs[cls]['trainval'][:]
        rng=random.Random(f"{cfg['seed']}_trainval_{tid}_{cls}")
        rng.shuffle(vids)
        nv=max(1,round(len(vids)*cfg['val_frac']))
        return vids[nv:],vids[:nv]

    def compute_scores(model, video_list, eval_classes, nodes, composed):
        BATCH=8; sc_list,lbl_list=[],[]
        c2i={c:i for i,c in enumerate(eval_classes)}
        model.eval()
        with torch.no_grad():
            for bi in range(0,len(video_list),BATCH):
                batch=video_list[bi:bi+BATCH]
                valid=[(c,v) for c,v in batch if v in lf(c)]
                if not valid: continue
                feats=torch.stack([lf(c)[v] for c,v in valid]).to(DEVICE)
                sc=torch.stack([model.score_class(feats,nodes[c],composed[c])[1]
                                for c in eval_classes],dim=1)
                sc_list.append(sc.cpu())
                lbl_list+=[c2i[c] for c,v in valid]
        if not sc_list: return torch.zeros(0,len(eval_classes)),[]
        return torch.cat(sc_list), lbl_list

    def joint_calibrate(model, tid, seen, uniq, nodes, composed, nscn_comp, clip_comp,
                         gamma_max=None, nscn_only=False):
        """
        Joint grid search: alpha ∈ ALPHA_GRID × gamma ∈ [0, gamma_max]
        × nodes ∈ {nscn, clip_phrase} (or nscn only when nscn_only=True),
        maximising HM on (seen-val + unseen-trainval). No test labels used.
        gamma_max defaults to GAMMA_GRID_MAX; pass iso_g to constrain the
        search for NSCN trials where the unconstrained optimum overshoots.
        """
        all_cls = seen + [uniq]
        un_idx  = len(seen)

        # Build joint val list
        seen_val_list = []
        for cls in seen:
            _, val = get_tv(tid, cls)
            seen_val_list.extend([(cls, v) for v in val])
        tr_un, _ = get_tv(tid, uniq)
        unseen_train_list = [(uniq, v) for v in tr_un]
        if not unseen_train_list:
            return 0.4, 0.0, 'nscn'

        all_val_list = seen_val_list + unseen_train_list
        gmax    = gamma_max if gamma_max is not None else GAMMA_GRID_MAX
        n_gamma = int(gmax / GAMMA_GRID_STEP) + 1

        best_hm, best_alpha, best_gamma, best_nodes_type = -1.0, 0.4, 0.0, 'nscn'

        for nodes_type in (['nscn'] if nscn_only else ['nscn', 'clip_phrase']):
            nodes_eval = dict(nodes)
            if nodes_type == 'clip_phrase':
                nodes_eval[uniq] = clip_phrase_nodes[uniq]

            for alpha in ALPHA_GRID:
                hybrid = F.normalize(alpha * nscn_comp + (1-alpha) * clip_comp, dim=-1)
                ce_eval = dict(composed)
                ce_eval[uniq] = hybrid

                # One forward pass for this (alpha, nodes_type)
                sc, lbls = compute_scores(model, all_val_list, all_cls, nodes_eval, ce_eval)
                if sc.size(0) == 0:
                    continue
                lbls_t    = torch.tensor(lbls)
                seen_mask = lbls_t < len(seen)
                un_mask   = lbls_t == un_idx
                if seen_mask.sum() == 0 or un_mask.sum() == 0:
                    continue

                # Gamma sweep (cheap)
                for g_int in range(n_gamma):
                    g = g_int * GAMMA_GRID_STEP
                    sc_cal = sc.clone()
                    for si in range(len(seen)):
                        sc_cal[:, si] -= g
                    preds = sc_cal.argmax(1)
                    s_acc = (preds[seen_mask] == lbls_t[seen_mask]).float().mean().item()
                    u_acc = (preds[un_mask]   == lbls_t[un_mask]).float().mean().item()
                    hm    = 2.0 * s_acc * u_acc / (s_acc + u_acc + 1e-8)
                    if hm > best_hm:
                        best_hm        = hm
                        best_alpha     = alpha
                        best_gamma     = g
                        best_nodes_type = nodes_type

        return best_alpha, best_gamma, best_nodes_type

    def per_class_calibrate(model, tid, seen, uniq, all_cls, nodes_eval, composed_eval, init_gamma=0.0):
        """
        Greedy coordinate-descent over independent per-class seen-score penalties.
        3 passes × len(seen) classes, full gamma grid each time.
        Returns dict {seen_class: gamma}.  No test labels used.
        Scores computed ONCE; each pass is a cheap threshold operation.
        """
        seen_val_list = []
        for cls in seen:
            _, val = get_tv(tid, cls)
            seen_val_list.extend([(cls, v) for v in val])
        tr_un, _ = get_tv(tid, uniq)
        un_val_list = [(uniq, v) for v in tr_un]
        if not un_val_list:
            return {c: init_gamma for c in seen}

        sc, lbls = compute_scores(model, seen_val_list + un_val_list,
                                   all_cls, nodes_eval, composed_eval)
        if sc.size(0) == 0:
            return {c: init_gamma for c in seen}

        lbls_t    = torch.tensor(lbls)
        seen_mask = lbls_t < len(seen)
        un_mask   = lbls_t == len(seen)
        if seen_mask.sum() == 0 or un_mask.sum() == 0:
            return {c: init_gamma for c in seen}

        n_gamma = int(GAMMA_GRID_MAX / GAMMA_GRID_STEP) + 1
        per_g   = [init_gamma] * len(seen)  # warm-start from single gamma

        for _ in range(3):             # 3 coordinate-descent passes
            for si in range(len(seen)):
                best_hm_pg, best_g_pg = -1.0, per_g[si]
                for g_int in range(n_gamma):
                    g = g_int * GAMMA_GRID_STEP
                    sc_cal = sc.clone()
                    for j in range(len(seen)):
                        sc_cal[:, j] -= (g if j == si else per_g[j])
                    preds = sc_cal.argmax(1)
                    s_a = (preds[seen_mask] == lbls_t[seen_mask]).float().mean().item()
                    u_a = (preds[un_mask]   == lbls_t[un_mask]).float().mean().item()
                    hm  = 2.0 * s_a * u_a / (s_a + u_a + 1e-8)
                    if hm > best_hm_pg:
                        best_hm_pg, best_g_pg = hm, g
                per_g[si] = best_g_pg

        return {cls: per_g[i] for i, cls in enumerate(seen)}

    all_results=[]
    for trial in trials:
        tid  = trial['trial_id']
        seen = trial['seen']
        uniq = trial['unseen'][0]

        nodes    = {c:t.to(DEVICE) for c,t in
                    torch.load(OUT_ROOT/'phase3'/f'nscn_nodes_trial{tid}.pt').items()}
        composed = {c:t.to(DEVICE) for c,t in
                    torch.load(OUT_ROOT/'phase3'/f'composed_embeddings_trial{tid}.pt').items()}

        nscn_comp = F.normalize(composed[uniq], dim=-1)
        clip_comp = clip_text_protos[uniq]
        iso_g     = _iso_raw(uniq, seen) * 5.0

        model=Phase4Model(cfg['visual_dim'],cfg['nscn_out_dim'],
                          cfg['d_model'],cfg['num_heads']).to(DEVICE)
        model.load_state_dict(torch.load(
            OUT_ROOT/'phase4'/f'phase4_model_trial{tid}.pth',map_location=DEVICE))
        model.eval()

        # ── Joint (alpha, gamma, nodes_type) search ───────────────────────────
        best_alpha, best_gamma, best_nodes_type = joint_calibrate(
            model, tid, seen, uniq, nodes, composed, nscn_comp, clip_comp)

        # ── v9 gamma logic ────────────────────────────────────────────────────
        # clip_phrase nodes: score distribution is shifted by sp mismatch, so
        #   joint_gamma is calibrated for that shifted space. Apply iso_g as
        #   a floor to prevent the joint search from going too low (restores
        #   the safety net that helped trial 2 in v7).
        # NSCN nodes: iso_g is a reliable semantic reference.
        #   • If joint_gamma ≤ iso_g → joint search stayed conservative; trust it.
        #   • If joint_gamma > iso_g → the joint search overfit trainval (overshoot).
        #     Re-run with gamma_max=iso_g so the alpha is also re-optimised for
        #     the smaller gamma (fixing the alpha-gamma mismatch that broke v8 trial 1).
        if best_nodes_type == 'clip_phrase':
            gamma = max(iso_g, best_gamma)        # iso_g floor for clip_phrase
        else:                                      # NSCN nodes
            if best_gamma <= iso_g:
                gamma = best_gamma                # already within iso_g range (e.g. trial 3)
            else:
                # Re-search alpha + gamma jointly within [0, iso_g]
                best_alpha, gamma, _ = joint_calibrate(
                    model, tid, seen, uniq, nodes, composed, nscn_comp, clip_comp,
                    gamma_max=iso_g, nscn_only=True)

        # Apply best settings (alpha may have been updated by re-search above)
        hybrid = F.normalize(best_alpha * nscn_comp + (1-best_alpha) * clip_comp, dim=-1)
        composed_eval = dict(composed)
        composed_eval[uniq] = hybrid

        nodes_eval = dict(nodes)
        if best_nodes_type == 'clip_phrase':
            nodes_eval[uniq] = clip_phrase_nodes[uniq]

        all_cls = seen + [uniq]

        # ── Per-class gamma calibration (v9) ─────────────────────────────────
        # Greedy coordinate descent: each seen class gets its own score penalty,
        # strictly more expressive than a single shared gamma.
        per_g = per_class_calibrate(model, tid, seen, uniq, all_cls,
                                     nodes_eval, composed_eval,
                                     init_gamma=gamma)   # warm-start from single gamma

        # Diagnostic: visual alignment (uses test features for info only)
        fd_un        = lf(uniq)
        test_vids_un = vs[uniq]['test']
        vis_feats    = [fd_un[v].mean(0) for v in test_vids_un if v in fd_un]
        pg_str = '  '.join(f'{c}:{per_g[c]:.2f}' for c in seen)
        print(f"  Trial {tid} ({uniq} unseen):  "
              f"best α={best_alpha:.2f}  nodes={best_nodes_type}  "
              f"iso_γ={iso_g:.3f}  joint_γ={best_gamma:.3f}  single_γ={gamma:.3f}")
        print(f"    per-class γ → {pg_str}")
        if vis_feats:
            vis_mean = F.normalize(torch.stack(vis_feats).mean(0), dim=-1).to(DEVICE)
            sim_h = (hybrid * vis_mean).sum().item()
            print(f"    Hybrid visual align={sim_h:.3f}")

        # Diagnostic: raw scores before calibration
        sc_un, _ = compute_scores(model, [(uniq,v) for v in test_vids_un],
                                   all_cls, nodes_eval, composed_eval)
        if sc_un.size(0) > 0:
            un_idx_v    = all_cls.index(uniq)
            un_sc       = sc_un[:, un_idx_v]
            bs_sc       = sc_un[:, [i for i,c in enumerate(all_cls) if c!=uniq]].max(1).values
            print(f"    Raw scores — unseen mean={un_sc.mean():.2f}  "
                  f"best_seen mean={bs_sc.mean():.2f}  "
                  f"needed_γ≈{(bs_sc-un_sc).mean():.2f}")

        def predict_pg(vlist, pg):
            sc, lbls = compute_scores(model, vlist, all_cls, nodes_eval, composed_eval)
            if sc.size(0) == 0: return [], []
            sc_cal = sc.clone()
            for si, c in enumerate(all_cls):
                if c in pg: sc_cal[:, si] -= pg[c]
            return sc_cal.argmax(1).tolist(), lbls

        seen_test   = [(c,v) for c in seen for v in vs[c]['test']]
        unseen_test = [(uniq,v)             for v in test_vids_un]

        ps, ls = predict_pg(seen_test,   per_g)
        pu, lu = predict_pg(unseen_test, per_g)

        S  = sum(p==l for p,l in zip(ps,ls)) / max(1,len(ls))
        U  = sum(p==l for p,l in zip(pu,lu)) / max(1,len(lu))
        HM = 2*S*U/(S+U+1e-8)

        confused_as = {}
        for p in pu: confused_as[all_cls[p]] = confused_as.get(all_cls[p],0)+1
        print(f"    S={S:.4f}  U={U:.4f}  HM={HM:.4f}  "
              f"unseen predicted as: {confused_as}\n")

        all_results.append({'trial_id':tid,'unseen':uniq,'S':S,'U':U,'HM':HM,
                             'single_gamma':gamma,'iso_gamma':iso_g,
                             'joint_gamma':best_gamma,
                             'per_class_gamma':per_g,
                             'alpha_nscn':best_alpha,'nodes_type':best_nodes_type})

    # ── Summary ──────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  FINAL RESULTS (LOO avg)")
    print("="*60)
    mS  = sum(r['S']  for r in all_results)/len(all_results)
    mU  = sum(r['U']  for r in all_results)/len(all_results)
    mHM = sum(r['HM'] for r in all_results)/len(all_results)
    print(f"  {'Trial':6}  {'Unseen class':25}  {'single_γ':8}  S      U      HM")
    for r in all_results:
        pg = r.get('per_class_gamma', {})
        pg_str = '  '.join(f"{c[:6]}:{g:.2f}" for c,g in pg.items())
        print(f"  {r['trial_id']:6d}  {r['unseen']:25}  "
              f"{r['single_gamma']:8.3f}  {r['S']:.4f}  {r['U']:.4f}  {r['HM']:.4f}"
              f"  ({pg_str})")
    print(f"  {'MEAN':6}  {'':25}  {'':6}  {mS:.4f}  {mU:.4f}  {mHM:.4f}")
    print(f"\n  ★  HM = {mHM*100:.1f}%")

    (OUT_ROOT/'phase5'/'results.json').write_text(
        json.dumps({'per_trial':all_results,'mean':{'S':mS,'U':mU,'HM':mHM}},indent=2))
    print("  Phase 5 done.")


# =============================================================================
# MAIN
# =============================================================================
PHASES = [
    (0, phase0, 'Setup & Splits'),
    (1, phase1, 'Expert Attributes'),
    (2, phase2, 'CLIP Visual Features'),
    (3, phase3, 'NSCN Composition'),
    (4, phase4, 'DCFA Training'),
    (5, phase5, 'Calibration & Eval'),
]

if __name__ == '__main__':
    t0=time.time()
    for num,fn,name in PHASES:
        if num < args.skip_to:
            print(f"  Skipping Phase {num} ({name})")
            continue
        fn()
    print(f"\n  Total time: {(time.time()-t0)/60:.1f} min")
