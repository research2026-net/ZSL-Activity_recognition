"""Figures 5, 7, 8 of the revised manuscript, drawn from final_numbers.json only."""
import sys, json, numpy as np
OD = sys.argv[1]
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5})
N = json.load(open('final_numbers.json'))
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
C_GATE, C_DESC, C_ORIG, C_NAME = '#257de0', '#f47230', '#00b894', '#9c9c9c'
def style(ax):
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'): ax.spines[s].set_color('#9c9c9c')
    ax.tick_params(colors=INK2); ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)

# ---------- Figure 5: paired HM difference per run, by held-out class(es) ----------
PH = N['per_heldout']
one = [k for k in PH if '+' not in k]; two = [k for k in PH if '+' in k]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={'width_ratios': [4, 6]})
rng = np.random.default_rng(0)
for ax, keys, ttl in ((axes[0], one, '(a) one unseen class'), (axes[1], two, '(b) two unseen classes')):
    for i, k in enumerate(keys):
        d = 100*(np.array(PH[k]['Gated NSCN-DCFA']['hm_by_split']) - np.array(PH[k]['CLIP-Desc']['hm_by_split']))
        x = i + rng.uniform(-0.18, 0.18, len(d))
        ax.scatter(x, d, s=22, color=C_GATE, alpha=0.75, edgecolor='white', linewidth=0.6, zorder=3)
        ax.plot([i-0.3, i+0.3], [d.mean()]*2, color=INK, lw=2, zorder=4)
        ax.text(i, ax.get_ylim()[1] if False else 0, '', fontsize=1)
    ax.axhline(0, color=INK2, lw=1, ls='--', zorder=2)
    SH = {'drinking': 'drink', 'eating': 'eat', 'stress-ball': 'ball', 'writing/reading': 'write/read'}
    ax.set_xticks(range(len(keys))); ax.set_xticklabels([k if '+' not in k else '\n+ '.join(SH[p] for p in k.split(' + ')) for k in keys], fontsize=8.5, color=INK)
    ax.set_title(ttl, loc='left', fontsize=10.5, color=INK); style(ax)
axes[0].set_ylabel('HM difference, gated − CLIP-Desc (points)', color=INK2)
lo = min(a.get_ylim()[0] for a in axes); hi = max(a.get_ylim()[1] for a in axes)
for a in axes: a.set_ylim(lo, hi)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker='o', ls='', color=C_GATE, label='one split (15 per group)'),
                    Line2D([], [], color=INK, lw=2, label='mean over splits')], loc='lower center', ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f'{OD}/fig5_paired_diff.png', dpi=220); plt.close(fig)

# ---------- Figure 7: forest plot of HM difference vs CLIP-Desc ----------
ROWS = [('Gated NSCN-DCFA (proposed)', 'Gated NSCN-DCFA'), ('Gated NSCN-DCFA, no graph edges', 'Gated NSCN-DCFA no-edge'),
        ('Gated linear probe', 'Gated Linear probe'), ('Gated ALE', 'Gated ALE'), ('Gated SAE', 'Gated SAE'), ('Gated ESZSL', 'Gated ESZSL'),
        ('Direct CLIP (class name)', 'Direct CLIP (class name)'), ('CLIP with descriptions + expert phrases', 'CLIP desc+phrases')]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
for ax, nu in zip(axes, (1, 2)):
    T = N[f'pooled_{nu}u_vs_CLIP-Desc']
    LAB = []
    for j, (lab, key) in enumerate(ROWS):
        e = T[key]; y = len(ROWS)-1-j; m = 100*e['dHM']; lo_, hi_ = 100*e['dHM_ci'][0], 100*e['dHM_ci'][1]
        col = C_GATE if key.startswith('Gated') else C_NAME
        ax.plot([lo_, hi_], [y, y], color=col, lw=2, solid_capstyle='round')
        ax.scatter([m], [y], s=46 if 'proposed' in lab else 34, color=col, edgecolor='white', linewidth=1.2, zorder=3)
        LAB.append((y, f'{m:+.1f} [{lo_:+.1f}, {hi_:+.1f}]'.replace('-', '\u2212')))
    ax.axvline(0, color=INK2, lw=1, ls='--')
    ax.set_title(f'({"ab"[nu-1]}) {"one unseen class" if nu == 1 else "two unseen classes"}', loc='left', fontsize=10.5, color=INK)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color('#9c9c9c'); ax.tick_params(colors=INK2, left=False); ax.grid(axis='x', color=GRID, lw=0.6)
    x0, x1 = ax.get_xlim(); ax.set_xlim(x0, x1 + 0.55*(x1-x0))
    for y, t in LAB: ax.text(x1 + 0.04*(x1-x0), y, t, va='center', fontsize=8, color=INK)
axes[0].set_yticks(range(len(ROWS))); axes[0].set_yticklabels([r[0] for r in ROWS][::-1], color=INK)
fig.supxlabel('HM difference vs CLIP-Desc in points (mean and 95% cluster-bootstrap CI)', color=INK2, fontsize=9.5)
fig.tight_layout(); fig.savefig(f'{OD}/fig7_forest.png', dpi=220); plt.close(fig)

# ---------- Figure 8: two unseen classes on the reference split ----------
ORIG = {'drinking + eating': 19.4, 'drinking + stress-ball': 52.2, 'drinking + writing/reading': 35.6,
        'eating + stress-ball': 58.7, 'eating + writing/reading': 43.7, 'stress-ball + writing/reading': 32.4}
RS = N['reference_split']
fig, ax = plt.subplots(figsize=(10, 3.6))
xs = np.arange(len(two)); w = 0.26
series = [('NSCN-DCFA, transductively calibrated', [ORIG[k] for k in two], C_ORIG),
          ('CLIP-Desc (training-free)', [100*RS[k]['CLIP-Desc']['HM'] for k in two], C_DESC),
          ('Gated NSCN-DCFA (proposed)', [100*RS[k]['Gated NSCN-DCFA']['HM'] for k in two], C_GATE)]
for j, (lab, vals, col) in enumerate(series):
    b = ax.bar(xs + (j-1)*w, vals, w-0.03, color=col, label=lab, zorder=3)
    for xi, v in zip(xs + (j-1)*w, vals): ax.text(xi, v + 1.2, f'{v:.1f}', ha='center', fontsize=7.5, color=INK, zorder=5, bbox=dict(facecolor='white', edgecolor='none', pad=0.6))
for j, (lab, vals, col) in enumerate(series):
    ax.axhline(np.mean(vals), color=col, lw=1, ls='--', zorder=2)
ax.set_xticks(xs); ax.set_xticklabels([k.replace(' + ', '\n+ ') for k in two], fontsize=8.5, color=INK)
ax.set_ylabel('HM (%)', color=INK2); ax.set_ylim(0, 108); style(ax)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
fig.tight_layout(); fig.savefig(f'{OD}/fig8_two_unseen.png', dpi=220); plt.close(fig)
print('figs ok')
