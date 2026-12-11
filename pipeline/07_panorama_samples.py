import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Patch
EDGE = [pe.Stroke(linewidth=4, foreground='black'), pe.Normal()]
def outline(ax, lb):
    lb = np.asarray(lb)
    if (lb >= 1).any(): ax.contour((lb >= 1).astype(float), [.5], colors=['#FFE600'], linewidths=2.2).set(path_effects=EDGE)
    if (lb == 2).any(): ax.contour((lb == 2).astype(float), [.5], colors=['#FF1744'], linewidths=2.8).set(path_effects=EDGE)

pano_raw = pd.read_csv(META / 'panorama_cases.csv', dtype={'case_id': str, 'patient_id': str})
pos_c = pano_raw[pano_raw.tumor_vox >= 10].sort_values('tumor_ml'); neg_c = pano_raw[pano_raw.tumor_vox == 0]; n_neg = min(2, len(neg_c))
ex = pd.concat([pos_c.iloc[np.unique(np.linspace(0, len(pos_c) - 1, min(4, len(pos_c))).round().astype(int))],
                neg_c.sample(n_neg, random_state=C.seed)])
fig, axes = plt.subplots(2, len(ex), figsize=(3.3 * len(ex), 7.2), squeeze=False)
for j, (_, r) in enumerate(ex.iterrows()):
    img, lab = load_npz(r); z = tumor_slice(lab); bx = zoom_box(lab[z])
    t = f'{r.case_id}\nPDAC · {r.tumor_ml:.1f} mL · ΔHU {r.dHU:+.0f}' if r.tumor_vox >= 10 else f'{r.case_id}\nno PDAC'
    overlay(axes[0, j], img[z], None, title=t, raw=True, vmin=-40, vmax=200); outline(axes[0, j], lab[z])
    overlay(axes[1, j], img[z], None, title=f'zoom · slice {z}', box=bx, raw=True, vmin=-40, vmax=200); outline(axes[1, j], lab[z][bx])
fig.legend(handles=[Patch(ec='#FFE600', fc='none', lw=2.5, label='pancreas (GT)'), Patch(ec='#FF1744', fc='none', lw=2.5, label='tumour (GT)')],
           loc='upper right', fontsize=10)
fig.suptitle(f'PANORAMA · sample cases ({len(ex) - n_neg} PDAC across the tumour-volume range · {n_neg} without PDAC)', fontsize=14, fontweight='bold')
fig.savefig(FIG / '03b_panorama_samples.png', dpi=300, bbox_inches='tight')
display(fig); plt.close(fig)