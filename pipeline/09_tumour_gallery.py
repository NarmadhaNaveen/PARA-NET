import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Patch
EDGE = [pe.Stroke(linewidth=4, foreground='black'), pe.Normal()]
def outline(ax, lb):
    lb = np.asarray(lb)
    if (lb >= 1).any(): ax.contour((lb >= 1).astype(float), [.5], colors=['#FFE600'], linewidths=2.2).set(path_effects=EDGE)
    if (lb == 2).any(): ax.contour((lb == 2).astype(float), [.5], colors=['#FF1744'], linewidths=2.8).set(path_effects=EDGE)

pos_all = meta[meta.positive]
fig, axes = plt.subplots(len(BINS), 5, figsize=(17, 3.5 * len(BINS)))
for i, bn in enumerate(BINS):
    g = pos_all[pos_all.bin == bn]; ex = g.sample(min(5, len(g)), random_state=C.seed) if len(g) else g
    for j in range(5):
        ax = axes[i, j]; ax.axis('off')
        if j < len(ex):
            r = ex.iloc[j]; img, lab = load_npz(r); z = tumor_slice(lab); bx = zoom_box(lab[z])
            overlay(ax, img[z], None, title=f'{r.dataset} · ΔHU {r.dHU:+.0f} · {r.tumor_ml:.1f} mL', box=bx, raw=True, vmin=-40, vmax=200)
            outline(ax, lab[z][bx])
    axes[i, 0].text(-0.06, .5, bn.upper(), transform=axes[i, 0].transAxes, rotation=90, va='center', ha='right',
                    color=BIN_COL[bn], fontsize=13, fontweight='bold')
fig.legend(handles=[Patch(ec='#FFE600', fc='none', lw=2.5, label='pancreas (GT)'), Patch(ec='#FF1744', fc='none', lw=2.5, label='tumour (GT)')],
           loc='upper right', fontsize=10)
fig.suptitle('Tumor gallery across the attenuation spectrum', fontsize=16, fontweight='bold')
fig.tight_layout(rect=(0, 0, 1, .97))
fig.savefig(FIG / '08_gallery.png', dpi=300, bbox_inches='tight')
display(fig); plt.close(fig)