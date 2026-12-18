"""Shared harness for NSCN-DCFA round-2 revision experiments.
Imports the authoritative gzsl_pipeline.py (classes, attributes, prompts) and the
saved phase0-2 outputs. Never writes into the dataset folder.
"""
import sys, json, random, importlib.util
from pathlib import Path
import torch, torch.nn.functional as F

DATASET = Path(__file__).resolve().parent.parent / 'pipeline'   # gzsl_pipeline.py and gzsl_outputs/
DEV = 'cpu'

def load_gp():
    sys.argv = ['x']
    spec = importlib.util.spec_from_file_location('gp', DATASET / 'gzsl_pipeline.py')
    gp = importlib.util.module_from_spec(spec)
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(gp)
    return gp

gp = load_gp()
OUT = gp.OUT_ROOT
CFG = json.loads((OUT/'phase0'/'config.json').read_text())
SPLITS = json.loads((OUT/'phase0'/'splits.json').read_text())
SEM = torch.load(OUT/'phase1'/'semantic_nodes.pt', map_location='cpu')
CLASSES = gp.CLASSES
_FC = {}
def lf(c):
    if c not in _FC:
        _FC[c] = torch.load(OUT/'phase2'/'raw_features'/f'{c}.pt', map_location='cpu')
    return _FC[c]

def video_split(split_seed=None):
    """split_seed=None -> the paper's original split. Otherwise a new stratified
    80/20 split of the same valid clips (for repeated-split statistics)."""
    vs = SPLITS['video_split']
    if split_seed is None: return vs
    out = {}
    for c in CLASSES:
        allv = sorted(vs[c]['trainval'] + vs[c]['test'])
        rng = random.Random(f"{split_seed}_videosplit_{c}"); rng.shuffle(allv)
        nt = max(1, round(len(allv)*CFG['video_test_frac']))
        out[c] = {'trainval': allv[nt:], 'test': allv[:nt]}
    return out

def get_tv(vs, tid, c, seed=42):
    vids = vs[c]['trainval'][:]
    rng = random.Random(f"{seed}_trainval_{tid}_{c}"); rng.shuffle(vids)
    nv = max(1, round(len(vids)*CFG['val_frac']))
    return vids[nv:], vids[:nv]

# ---------------- CLIP text side ----------------
_CLIP = {}
def clip_text(descs=None, attrs=None):
    """Returns (prompt-ensembled class prototypes [512], per-phrase CLIP nodes [24,512])."""
    import clip as oc
    key = 'default' if descs is None and attrs is None else id(descs) + id(attrs)
    if key in _CLIP: return _CLIP[key]
    descs = descs or gp.CLIP_DESCRIPTIONS; attrs = attrs or gp.EXPERT_ATTRIBUTES
    if 'model' not in _CLIP:
        # clip.load() fails on torch 2.12 when given a file handle; load the
        # (sha256-verified) official archive by path and rebuild the fp32 model.
        from clip.model import build_model
        jm = torch.jit.load(str(Path.home()/'.cache'/'clip'/'ViT-B-32.pt'), map_location='cpu')
        m = build_model(jm.state_dict()).float().eval(); _CLIP['model'] = m
    m = _CLIP['model']
    def enc(txts):
        with torch.no_grad():
            return F.normalize(m.encode_text(oc.tokenize(txts, truncate=True)).float(), dim=-1)
    protos = {c: F.normalize(enc(descs[c]).mean(0), dim=-1) for c in CLASSES}
    phr = {c: enc([p for cat in gp.CATEGORIES for p in attrs[c][cat]]) for c in CLASSES}
    _CLIP[key] = (protos, phr)
    return protos, phr

def pooled(c, v):
    return F.normalize(lf(c)[v].mean(0), dim=-1)

def hm(s, u): return 2*s*u/(s+u+1e-12)

def acc_from_scores(sc, lbl, seen_idx, unseen_idx, bias=None):
    """sc [N,K] scores, lbl [N]. bias: tensor [K] subtracted. returns S,U,HM
    (per-class-mean accuracy within seen and within unseen, standard GZSL)."""
    if bias is not None: sc = sc - bias
    pred = sc.argmax(1)
    def mca(idx):
        accs = [(pred[lbl == k] == k).float().mean().item() for k in idx if (lbl == k).any()]
        return sum(accs)/len(accs) if accs else 0.0
    S, U = mca(seen_idx), mca(unseen_idx)
    return S, U, hm(S, U)

def acc_pooled(sc, lbl, seen_idx, unseen_idx, bias=None):
    """Sample-pooled accuracy within seen / unseen (what gzsl_pipeline.py reports)."""
    if bias is not None: sc = sc - bias
    pred = sc.argmax(1)
    sm = torch.isin(lbl, torch.tensor(seen_idx)); um = torch.isin(lbl, torch.tensor(unseen_idx))
    S = (pred[sm] == lbl[sm]).float().mean().item() if sm.any() else 0.0
    U = (pred[um] == lbl[um]).float().mean().item() if um.any() else 0.0
    return S, U, hm(S, U)
