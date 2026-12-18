"""Revised Figure 2 (pipeline) and Figure 3 (architecture) with the expert-gated decision."""
import sys; OD = sys.argv[1]
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans'})
INK, INK2 = '#191919', '#555555'
VIS, SEM, ZS, DEC = '#257de0', '#6a4ce2', '#f47230', '#444444'
TINT = {VIS: '#e9f2fc', SEM: '#efebfc', ZS: '#fef0e8', DEC: '#f0f0f0'}

def box(ax, x, y, w, h, title, sub=None, col=DEC, fs=10, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.004,rounding_size=0.012',
                 fc=TINT[col], ec=col, lw=1.6, zorder=2))
    if sub:
        ax.text(x+w/2, y+h*0.64, title, ha='center', va='center', fontsize=fs, color=INK, fontweight='bold' if bold else 'normal', zorder=3)
        ax.text(x+w/2, y+h*0.30, sub, ha='center', va='center', fontsize=fs-1.5, color=INK2, zorder=3, linespacing=1.25)
    else:
        ax.text(x+w/2, y+h/2, title, ha='center', va='center', fontsize=fs, color=INK, fontweight='bold' if bold else 'normal', zorder=3, linespacing=1.25)

def arrow(ax, p, q, col='#333333', cs='arc3', lw=1.4, label=None, lpos=0.5, loff=(0, 0)):
    ax.annotate('', xy=q, xytext=p, arrowprops=dict(arrowstyle='-|>', color=col, lw=lw, mutation_scale=12,
                connectionstyle=cs, shrinkA=0, shrinkB=0), zorder=1)
    if label:
        ax.text(p[0]+(q[0]-p[0])*lpos+loff[0], p[1]+(q[1]-p[1])*lpos+loff[1], label, fontsize=8, color=INK2, ha='center', va='center',
                bbox=dict(fc='white', ec='none', pad=0.6), zorder=4)

# ---------------- Figure 2: pipeline ----------------
def elbow(ax, pts, col='#333333', lw=1.4):
    xs_, ys_ = zip(*pts[:-1]); ax.plot(list(xs_)+[pts[-2][0]], list(ys_)+[pts[-2][1]], color=col, lw=lw, zorder=1, solid_capstyle='butt')
    arrow(ax, pts[-2], pts[-1], col=col, lw=lw)
fig = plt.figure(figsize=(10, 3.4)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
box(ax, 0.01, 0.35, 0.15, 0.30, 'Stage 1', 'video → 32 frames\n→ frozen CLIP\nViT-B/32 features', VIS)
box(ax, 0.22, 0.60, 0.235, 0.32, 'Stage 2a: seen expert', 'expert phrase graph\n→ NSCN (GAT) → DCFA\ntrained on seen classes', SEM)
box(ax, 0.22, 0.08, 0.235, 0.32, 'Stage 2b: zero-shot expert', 'class descriptions →\nfrozen CLIP text encoder\nno training', ZS)
box(ax, 0.50, 0.60, 0.15, 0.32, 'Seen scores', 'seen classes\n$Y_s$ only', SEM)
box(ax, 0.50, 0.08, 0.15, 0.32, 'Zero-shot scores', 'all classes\n$Y_s \\cup Y_u$', ZS)
box(ax, 0.775, 0.33, 0.115, 0.34, 'Stage 3:\nexpert gate', None, DEC)
box(ax, 0.915, 0.37, 0.075, 0.26, 'GZSL\nlabel', None, DEC)
elbow(ax, [(0.16, 0.56), (0.19, 0.56), (0.19, 0.76), (0.22, 0.76)])
elbow(ax, [(0.16, 0.44), (0.19, 0.44), (0.19, 0.24), (0.22, 0.24)])
arrow(ax, (0.455, 0.76), (0.50, 0.76)); arrow(ax, (0.455, 0.24), (0.50, 0.24))
elbow(ax, [(0.65, 0.76), (0.735, 0.76), (0.735, 0.58), (0.775, 0.58)])
elbow(ax, [(0.65, 0.24), (0.735, 0.24), (0.735, 0.42), (0.775, 0.42)])
arrow(ax, (0.89, 0.50), (0.915, 0.50))
ax.text(0.738, 0.87, 'used if top zero-shot\nclass is seen', fontsize=8, color=INK2, ha='center', va='center')
ax.text(0.738, 0.13, 'top zero-shot class\nif it is unseen', fontsize=8, color=INK2, ha='center', va='center')
fig.savefig(f'{OD}/fig2_pipeline.png', dpi=220); plt.close(fig)

# ---------------- Figure 3: architecture ----------------
fig = plt.figure(figsize=(9, 8.6)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
W, H = 0.27, 0.085; xs, xv, xz = 0.03, 0.365, 0.70
rows = [0.88, 0.76, 0.64, 0.52]
col_titles = [(xs, 'Semantic stream (seen expert)', SEM), (xv, 'Visual stream', VIS), (xz, 'Zero-shot stream (training-free)', ZS)]
for x, t, c in col_titles: ax.text(x+W/2, 0.985, t, ha='center', va='center', fontsize=10, color=c, fontweight='bold')
S = [('Expert attribute phrases', '6 categories × 4 phrases = 24 per class'), ('MiniLM-L6-v2 encoder', '384-d embedding per phrase'),
     ('NSCN: graph attention', '2 layers, 4 heads → 512-d nodes'), ('Composed prototype $\\mathbf{p}_c$', 'mean of node embeddings')]
V = [('Input video', 'wheelchair-user activity clip'), ('Uniform sampling', '32 RGB frames'),
     ('Frozen CLIP ViT-B/32', 'image encoder'), ('Frame tokens $\\mathbf{F}$ / video $\\mathbf{v}$', '32 × 512; temporal average')]
Z = [('Class descriptions', '4 short sentences per class'), ('Frozen CLIP text encoder', 'ViT-B/32 text tower'),
     ('Prompt ensemble', 'mean of the 4 sentence embeddings'), ('Text prototypes $\\mathbf{t}_c$', 'for every class, seen and unseen')]
for col, x, items in ((SEM, xs, S), (VIS, xv, V), (ZS, xz, Z)):
    for i, (t, s) in enumerate(items):
        box(ax, x, rows[i], W, H, t, s, col, fs=9.5)
        if i: arrow(ax, (x+W/2, rows[i-1]), (x+W/2, rows[i]+H))
# DCFA and CLIP scoring
box(ax, 0.03, 0.355, 0.47, 0.10, 'DCFA cross-attention', 'queries: frame tokens  ·  keys/values: semantic nodes\nscore $s_E(\\mathbf{v}, c)=\\tau\\,\\cos(\\cdot)$ for $c \\in Y_s$ (trained on seen classes only)', SEM, fs=9.5)
box(ax, 0.55, 0.355, 0.42, 0.10, 'CLIP zero-shot scoring', '$s_Z(\\mathbf{v}, c) = 100\\,\\cos(\\mathbf{v}, \\mathbf{t}_c)$\nfor every $c \\in Y_s \\cup Y_u$ (no training)', ZS, fs=9.5)
arrow(ax, (xs+W/2, rows[3]), (xs+W/2, 0.455))
arrow(ax, (xv+0.07, rows[3]), (0.40, 0.455), label='$\\mathbf{F}$', lpos=0.45, loff=(-0.015, 0))
arrow(ax, (xv+W-0.07, rows[3]), (0.60, 0.455), label='$\\mathbf{v}$', lpos=0.45, loff=(0.015, 0))
arrow(ax, (xz+W/2, rows[3]), (xz+W/2, 0.455))
# gate
gx, gy, gw, gh = 0.17, 0.13, 0.66, 0.15
box(ax, gx, gy, gw, gh, 'Expert gate (no hyper-parameters, no unseen data)',
    '$\\hat{c}_Z = \\arg\\max_{c \\in Y_s \\cup Y_u} s_Z(\\mathbf{v}, c)$\n'
    'if $\\hat{c}_Z \\in Y_u$: predict $\\hat{c}_Z$          otherwise: predict $\\arg\\max_{c \\in Y_s} s_E(\\mathbf{v}, c)$', DEC, fs=10)
arrow(ax, (0.265, 0.355), (0.30, gy+gh), label='seen scores', lpos=0.5, loff=(-0.06, 0))
arrow(ax, (0.76, 0.355), (0.70, gy+gh), label='zero-shot scores', lpos=0.5, loff=(0.075, 0))
box(ax, 0.33, 0.015, 0.34, 0.07, 'GZSL prediction over $Y = Y_s \\cup Y_u$', None, DEC, fs=10)
arrow(ax, (0.5, gy), (0.5, 0.085))
fig.savefig(f'{OD}/fig3_architecture.png', dpi=220); plt.close(fig)
print('ok')
