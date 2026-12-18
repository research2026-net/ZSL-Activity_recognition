"""Figure 6 (revised): NSCN embedding space for the four LOCO trials of the reference split.
Uses the saved phase-3 NSCN outputs of the original pipeline (composed_embeddings_trial{t}.pt).
Circle = NSCN-composed semantic embedding; square = visual prototype (mean CLIP feature of the
class's training videos). For the held-out class the visual prototype is computed from its
trainval videos for visualisation only. One PCA basis shared by all panels."""
import sys; OUTF = sys.argv[1]
import numpy as np, torch, torch.nn.functional as F
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from harness import *
from trainer import vproto

NAME = {'drinking': 'drinking', 'eating': 'eating', 'stress_ball_activity': 'stress-ball', 'writing_reading': 'writing/reading'}
vs = video_split(None)
pts = {}
for t in SPLITS['trials']:
    tid, un = t['trial_id'], t['unseen'][0]
    comp = torch.load(OUT/'phase3'/f'composed_embeddings_trial{tid}.pt', map_location='cpu')
    for c in CLASSES:
        s = F.normalize(comp[c].float(), dim=-1)
        if c == un:
            v = F.normalize(torch.stack([lf(c)[x].mean(0) for x in vs[c]['trainval']]).mean(0), dim=-1)
        else:
            v = vproto(vs, tid, c)
        pts[(tid, c)] = (s.numpy(), v.numpy(), c == un)
M = np.stack([p for v in pts.values() for p in v[:2]]); mu = M.mean(0)
U_, S_, Vt = np.linalg.svd(M - mu, full_matrices=False); B = Vt[:2].T
proj = lambda x: (x - mu) @ B
LBL = {(0,'writing_reading'):(-0.34,-0.025),(0,'stress_ball_activity'):(0.08,0.112),(0,'drinking'):(0.10,-0.075),(0,'eating'):(0.06,-0.228),
       (1,'writing_reading'):(-0.35,-0.012),(1,'stress_ball_activity'):(0.03,0.118),(1,'drinking'):(0.215,0.02),(1,'eating'):(-0.09,-0.075),
       (2,'writing_reading'):(-0.35,-0.022),(2,'eating'):(0.05,-0.228),(2,'drinking'):(0.205,0.112),(2,'stress_ball_activity'):(-0.13,0.035),
       (3,'eating'):(0.063,-0.218),(3,'stress_ball_activity'):(0.02,0.115),(3,'drinking'):(0.205,0.025),(3,'writing_reading'):(-0.16,-0.005)}
SEEN, UNS, INK, INK2 = '#257de0', '#f47230', '#191919', '#666666'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
fig, axes = plt.subplots(2, 2, figsize=(9.0, 8.2))
allxy = np.stack([proj(p) for v in pts.values() for p in v[:2]])
lo, hi = allxy.min(0), allxy.max(0); pad = 0.18*(hi-lo)
for ax, t, tag in zip(axes.flat, SPLITS['trials'], 'abcd'):
    tid, un = t['trial_id'], t['unseen'][0]
    anchors = []
    for c in CLASSES:
        s, v, isu = pts[(tid, c)]; ps, pv = proj(s), proj(v); col = UNS if isu else SEEN
        ax.annotate('', xy=pv, xytext=ps, arrowprops=dict(arrowstyle='-', color=col, lw=1.4, ls='--' if isu else '-'))
        ax.scatter(*ps, s=90, marker='o', facecolor=col, edgecolor='white', linewidth=1.5, zorder=3)
        ax.scatter(*pv, s=80, marker='s', facecolor='white', edgecolor=col, linewidth=2, zorder=3)
        anchors.append((c, (ps+pv)/2 if isu else pv, isu))
    # hand-placed label positions (data coords), chosen so no label covers a mark or another label
    for c, a, isu in anchors:
        pos = LBL[(tid, c)]
        ax.annotate(NAME[c] + (' (unseen)' if isu else ''), xy=a, xytext=pos, fontsize=9.5,
                    color=INK, fontweight='bold' if isu else 'normal', ha='center', va='center',
                    arrowprops=dict(arrowstyle='-', color='#9c9c9c', lw=0.7, shrinkA=3, shrinkB=5))
    ax.set_xlim(lo[0]-pad[0], hi[0]+pad[0]); ax.set_ylim(lo[1]-pad[1], hi[1]+pad[1])
    ax.set_title(f'({tag}) Trial T{tid}: unseen = {NAME[un]}', fontsize=10.5, color=INK, loc='left')
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'): ax.spines[sp].set_color('#9c9c9c')
    ax.tick_params(colors=INK2, labelsize=8.5); ax.grid(color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
    ax.set_xlabel('PC 1', color=INK2, fontsize=9); ax.set_ylabel('PC 2', color=INK2, fontsize=9)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker='o', ls='', mfc='#666666', mec='white', ms=9, label='NSCN semantic embedding'),
     Line2D([], [], marker='s', ls='', mfc='white', mec='#666666', mew=2, ms=8, label='visual prototype'),
     Line2D([], [], color=SEEN, lw=2, label='seen class (trained)'),
     Line2D([], [], color=UNS, lw=2, ls='--', label='held-out class (not trained)')]
fig.legend(handles=h, loc='lower center', ncol=4, frameon=False, fontsize=9.5)
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(OUTF, dpi=220)
print('saved', OUTF)
