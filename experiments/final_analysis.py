"""Compute every number used in the revised manuscript from final_logits/.
Writes final_numbers.json and prints a readable report.

Statistics (per number of unseen classes):
  * mean +- SD of S, U, HM over all (split x fold) runs
  * 95% CI of the mean HM: cluster bootstrap over the 15 splits (10,000 resamples)
  * paired difference vs a reference method: split-level means, cluster bootstrap CI,
    Wilcoxon signed-rank test on the 15 split-level differences, and the
    Nadeau-Bengio corrected resampled t-test (accounts for overlapping training sets)
  * Holm correction over the family of gated variants compared to the reference
"""
import argparse
_ap = argparse.ArgumentParser(description='Compute every reported number from saved score matrices.')
_ap.add_argument('--logits', default='final_logits', help='folder written by final_run.py')
_ap.add_argument('--out', default='final_numbers.json')
ARGS = _ap.parse_args()          # parsed before harness is imported (harness resets sys.argv)
import glob, os, json, math, numpy as np, torch, torch.nn.functional as F
from scipy.stats import wilcoxon, t as tdist
from sklearn.metrics import roc_auc_score

D = {}
for f in glob.glob(os.path.join(ARGS.logits, 's*_f*.pt')):
    s, fo = map(int, os.path.basename(f)[1:-3].split('_f')); D[(s, fo)] = torch.load(f)
SPL = sorted(set(k[0] for k in D))
NICE = {'drinking': 'drinking', 'eating': 'eating', 'stress_ball_activity': 'stress-ball', 'writing_reading': 'writing/reading'}

def hm(s, u): return 0.0 if s + u == 0 else 2*s*u/(s+u)
def metrics(p, lbl, ns, per_class=False):
    sm = lbl < ns; um = ~sm
    if not per_class:
        S = (p[sm] == lbl[sm]).float().mean().item(); U = (p[um] == lbl[um]).float().mean().item()
    else:
        mca = lambda ks: float(np.mean([(p[lbl == k] == k).float().mean().item() for k in ks]))
        S = mca(range(ns)); U = mca(range(ns, int(lbl.max())+1))
    return S, U, hm(S, U)
def gate(zs, expert_seen, ns):
    is_u = zs.argmax(1) >= ns
    return torch.where(is_u, ns + zs[:, ns:].argmax(1), expert_seen.argmax(1))

METHODS = {
    'Direct CLIP (class name)':  lambda d, ns: d['clip_name'].argmax(1),
    'CLIP Ensemble (generic)':   lambda d, ns: d['clip_generic'].argmax(1),
    'CLIP-Desc':                 lambda d, ns: d['clip_desc'].argmax(1),
    'CLIP expert phrases':       lambda d, ns: d['clip_expert'].argmax(1),
    'CLIP desc+phrases':         lambda d, ns: d['clip_descexp'].argmax(1),
    'ESZSL':                     lambda d, ns: d['eszsl'].argmax(1),
    'SAE':                       lambda d, ns: d['sae'].argmax(1),
    'ALE':                       lambda d, ns: d['ale'].argmax(1),
    'NSCN-DCFA (ungated)':       lambda d, ns: d['dcfa_graph'].argmax(1),
    'NSCN-DCFA no-edge (ungated)': lambda d, ns: d['dcfa_noedge'].argmax(1),
}
EXPERTS = {'NSCN-DCFA': 'dcfa_graph', 'NSCN-DCFA no-edge': 'dcfa_noedge', 'Linear probe': 'linprobe',
           'ESZSL': 'eszsl', 'SAE': 'sae', 'ALE': 'ale'}
for e, k in EXPERTS.items():
    METHODS[f'Gated {e}'] = (lambda k: lambda d, ns: gate(d['clip_desc'], d[k][:, :ns], ns))(k)
for gname, gk in (('class name', 'clip_name'), ('generic', 'clip_generic')):
    for e, k in (('NSCN-DCFA', 'dcfa_graph'), ('Linear probe', 'linprobe')):
        METHODS[f'Gated {e} [{gname} gate]'] = (lambda gk, k: lambda d, ns: gate(d[gk], d[k][:, :ns], ns))(gk, k)

def runs(nu): return sorted(k for k in D if len(D[k]['unseen']) == nu)

# strictly inductive seen/unseen offset chosen by treating each seen class as pseudo-unseen (gate.py)
from harness import video_split as _vsplit
from gate import pseudo_unseen_gamma
_TP = torch.load(os.path.join(ARGS.logits, 'text_prototypes.pt'))['clip_desc']
GAM = {}
for k in D:
    vs_ = _vsplit(None if k[0] == 0 else 2000 + k[0])
    GAM[k] = pseudo_unseen_gamma(vs_, k[1], D[k]['seen'], _TP)
def gate_off(d, expert_seen, ns, g):
    z = d['clip_desc'].clone(); z[:, ns:] += g
    return gate(z, expert_seen, ns)

RES = {}   # RES[pc][nu][method] = list of (split, fold, S, U, HM)
for pc in (False, True):
    RES[pc] = {}
    for nu in (1, 2):
        RES[pc][nu] = {m: [] for m in METHODS}
        for k in runs(nu):
            d = D[k]; ns = len(d['seen'])
            for m, fn in METHODS.items():
                RES[pc][nu][m].append((k[0], k[1]) + metrics(fn(d, ns), d['labels'], ns, pc))
            for m, key in (('CLIP-Desc + pseudo-unseen offset', None), ('Gated NSCN-DCFA + pseudo-unseen offset', 'dcfa_graph')):
                ex = d['clip_desc'][:, :ns] if key is None else d[key][:, :ns]
                RES[pc][nu].setdefault(m, []).append((k[0], k[1]) + metrics(gate_off(d, ex, ns, GAM[k]), d['labels'], ns, pc))

rng = np.random.default_rng(12345); NB = 10000
BIDX = rng.integers(0, len(SPL), (NB, len(SPL)))
def split_means(rows, j=4):
    return np.array([np.mean([r[j] for r in rows if r[0] == s]) for s in SPL])
def nb_ttest(d, ratio):
    """Nadeau & Bengio (2003) corrected resampled t-test on J paired differences."""
    J = len(d); m = d.mean(); v = d.var(ddof=1)
    if v == 0: return 1.0
    tt = m / math.sqrt((1/J + ratio) * v); return float(2*tdist.sf(abs(tt), J-1))
def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, j in enumerate(o):
        run = max(run, (len(ps)-i)*ps[j]); adj[j] = min(1.0, run)
    return adj

d0 = D[runs(1)[0]]; n_test = len(d0['labels'])
from harness import video_split, CLASSES   # only for the train/test ratio
vs0 = video_split(None); n_tv = sum(len(vs0[c]['trainval']) for c in CLASSES)
RATIO = n_test / n_tv

def summarise(pc, nu, ref):
    R = RES[pc][nu]; out = {}
    rs = split_means(R[ref])
    for m, rows in R.items():
        h = np.array([r[4] for r in rows]); sm = split_means(rows)
        e = {'S': float(np.mean([r[2] for r in rows])), 'U': float(np.mean([r[3] for r in rows])),
             'HM': float(h.mean()), 'HM_sd': float(h.std(ddof=1)),
             'HM_ci': [float(np.percentile(sm[BIDX].mean(1), q)) for q in (2.5, 97.5)], 'n_runs': len(rows)}
        if m != ref:
            dd = sm - rs; hb = np.array([r[4] for r in R[ref]])
            e['dHM'] = float(dd.mean()); e['dHM_ci'] = [float(np.percentile(dd[BIDX].mean(1), q)) for q in (2.5, 97.5)]
            e['wtl'] = [int((h > hb + 1e-9).sum()), int((abs(h - hb) <= 1e-9).sum()), int((h < hb - 1e-9).sum())]
            try: e['p_wilcoxon_split'] = float(wilcoxon(sm, rs).pvalue)
            except ValueError: e['p_wilcoxon_split'] = 1.0
            e['p_nb'] = nb_ttest(dd, RATIO)
        out[m] = e
    fam = [m for m in out if m.startswith('Gated ') and '[' not in m]
    for key in ('p_wilcoxon_split', 'p_nb'):
        adj = holm(np.array([out[m][key] for m in fam]))
        for m, a in zip(fam, adj): out[m][key+'_holm'] = float(a)
    return out

N = {'gamma_pseudo': [float(np.mean(list(GAM.values()))), float(np.std(list(GAM.values()), ddof=1)), float(min(GAM.values())), float(max(GAM.values()))], 'n_splits': len(SPL), 'n_test_per_split': n_test, 'n_trainval': n_tv, 'nb_ratio': RATIO}
for pc in (False, True):
    tag = 'perclass' if pc else 'pooled'
    for nu in (1, 2):
        for ref in ('CLIP-Desc', 'Direct CLIP (class name)'):
            N[f'{tag}_{nu}u_vs_{ref}'] = summarise(pc, nu, ref)

# per held-out class / pair (pooled metric)
N['per_heldout'] = {}
for nu in (1, 2):
    for m in ('CLIP-Desc', 'Direct CLIP (class name)', 'Gated NSCN-DCFA', 'Gated Linear probe', 'NSCN-DCFA (ungated)'):
        for k_ in sorted(set(r[1] for r in RES[False][nu][m])):
            rows = [r for r in RES[False][nu][m] if r[1] == k_]
            un = D[(0, k_)]['unseen']; key = ' + '.join(NICE[u] for u in un)
            N['per_heldout'].setdefault(key, {})[m] = {'HM': float(np.mean([r[4] for r in rows])), 'HM_sd': float(np.std([r[4] for r in rows], ddof=1)),
                                                       'S': float(np.mean([r[2] for r in rows])), 'U': float(np.mean([r[3] for r in rows])),
                                                       'hm_by_split': [r[4] for r in sorted(rows)]}
# reference split (split 0) per fold
N['reference_split'] = {}
for nu in (1, 2):
    for m in METHODS:
        for r in RES[False][nu][m]:
            if r[0] == 0:
                un = D[(0, r[1])]['unseen']
                N['reference_split'].setdefault(' + '.join(NICE[u] for u in un), {})[m] = dict(zip(('S', 'U', 'HM'), r[2:]))

# unseen detection AUROC and seen-only (closed-set) accuracy, one-unseen folds
det = {k: [] for k in ('CLIP-Desc p(unseen)', 'NSCN-DCFA p(unseen)', 'NSCN-DCFA max seen prob', 'Linear probe max prob', 'Direct CLIP p(unseen)')}
seen_acc = {k: [] for k in ('CLIP-Desc', 'Direct CLIP (class name)', 'NSCN-DCFA', 'NSCN-DCFA no-edge', 'Linear probe', 'ESZSL', 'SAE', 'ALE')}
route = {'seen_to_unseen': [], 'unseen_to_seen': []}
for k in runs(1):
    d = D[k]; ns = len(d['seen']); lbl = d['labels']; y = (lbl >= ns).numpy().astype(int)
    pz = F.softmax(d['clip_desc'], 1)[:, ns:].sum(1); det['CLIP-Desc p(unseen)'].append(roc_auc_score(y, pz.numpy()))
    det['Direct CLIP p(unseen)'].append(roc_auc_score(y, F.softmax(d['clip_name'], 1)[:, ns:].sum(1).numpy()))
    pdc = F.softmax(d['dcfa_graph'], 1); det['NSCN-DCFA p(unseen)'].append(roc_auc_score(y, pdc[:, ns:].sum(1).numpy()))
    det['NSCN-DCFA max seen prob'].append(roc_auc_score(y, -F.softmax(d['dcfa_graph'][:, :ns], 1).max(1).values.numpy()))
    det['Linear probe max prob'].append(roc_auc_score(y, -F.softmax(d['linprobe'], 1).max(1).values.numpy()))
    sm = lbl < ns
    for name, key in (('CLIP-Desc', 'clip_desc'), ('Direct CLIP (class name)', 'clip_name'), ('NSCN-DCFA', 'dcfa_graph'), ('NSCN-DCFA no-edge', 'dcfa_noedge'),
                      ('Linear probe', 'linprobe'), ('ESZSL', 'eszsl'), ('SAE', 'sae'), ('ALE', 'ale')):
        seen_acc[name].append((d[key][sm][:, :ns].argmax(1) == lbl[sm]).float().mean().item())
    isu = d['clip_desc'].argmax(1) >= ns
    route['seen_to_unseen'].append(isu[sm].float().mean().item()); route['unseen_to_seen'].append((~isu[~sm]).float().mean().item())
N['auroc_1u'] = {k: [float(np.mean(v)), float(np.std(v, ddof=1))] for k, v in det.items()}
N['seen_closed_acc_1u'] = {k: [float(np.mean(v)), float(np.std(v, ddof=1))] for k, v in seen_acc.items()}
N['routing_1u'] = {k: [float(np.mean(v)), float(np.std(v, ddof=1))] for k, v in route.items()}
json.dump(N, open(ARGS.out, 'w'), indent=1)

# ---------------- report ----------------
print(f"splits={len(SPL)}  test videos/split={n_test}  trainval={n_tv}  NB ratio={RATIO:.3f}  runs: 1u={len(runs(1))} 2u={len(runs(2))}")
for tag in ('pooled', 'perclass'):
    for nu in (1, 2):
        T = N[f'{tag}_{nu}u_vs_CLIP-Desc']
        print(f"\n=== {tag} metric | {nu} unseen | reference = CLIP-Desc ===")
        for m, e in T.items():
            line = f"{m:42s} S={e['S']*100:5.1f} U={e['U']*100:5.1f} HM={e['HM']*100:5.1f}±{e['HM_sd']*100:4.1f} [{e['HM_ci'][0]*100:.1f},{e['HM_ci'][1]*100:.1f}]"
            if 'dHM' in e:
                line += f" d={e['dHM']*100:+.1f} [{e['dHM_ci'][0]*100:+.1f},{e['dHM_ci'][1]*100:+.1f}] wtl={e['wtl']} pW={e['p_wilcoxon_split']:.2g} pNB={e['p_nb']:.2g}"
                if 'p_nb_holm' in e: line += f" (Holm W={e['p_wilcoxon_split_holm']:.2g} NB={e['p_nb_holm']:.2g})"
            print(line)
for nu in (1, 2):
    T = N[f'pooled_{nu}u_vs_Direct CLIP (class name)']
    print(f"\n--- pooled {nu}u vs Direct CLIP (class name): " + ", ".join(f"{m}: d={T[m]['dHM']*100:+.1f} [{T[m]['dHM_ci'][0]*100:+.1f},{T[m]['dHM_ci'][1]*100:+.1f}] pNB={T[m]['p_nb']:.2g}" for m in ('CLIP-Desc', 'Gated NSCN-DCFA', 'Gated Linear probe')))
print('\nper held-out:'); [print(f"  {k:32s} " + "  ".join(f"{m}={v['HM']*100:.1f}" for m, v in vv.items())) for k, vv in N['per_heldout'].items()]
print('\nreference split:'); [print(f"  {k:32s} " + "  ".join(f"{m}={v['HM']*100:.1f}" for m, v in vv.items() if m in ('Direct CLIP (class name)', 'CLIP-Desc', 'Gated NSCN-DCFA', 'Gated Linear probe', 'NSCN-DCFA (ungated)'))) for k, vv in N['reference_split'].items()]
print('\nAUROC 1u:', {k: f"{v[0]:.3f}±{v[1]:.3f}" for k, v in N['auroc_1u'].items()})
print('seen closed-set acc 1u:', {k: f"{v[0]*100:.1f}±{v[1]*100:.1f}" for k, v in N['seen_closed_acc_1u'].items()})
print('routing 1u:', {k: f"{v[0]*100:.1f}±{v[1]*100:.1f}" for k, v in N['routing_1u'].items()})
