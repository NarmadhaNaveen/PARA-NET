# ═════════════ RESTYLE 25_qualitative (edits the saved PNG) · contrast, bold outlines, no title, no gap ═════════════
import numpy as np, matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.colors import rgb_to_hsv
from scipy import ndimage as ndi
from PIL import Image as PILImage
from pathlib import Path
from IPython.display import Image, display

WIN01 = (0.30, 0.90)   # = HU -40..200 inside the -160..240 window; narrower (e.g. 0.35, 0.85) → more contrast
THICK = 1              # extra outline thickness in pixels (1 or 2)
DST = Path(OUT) / 'figures_notitle'; DST.mkdir(parents=True, exist_ok=True)

src = sorted([p for p in Path(OUT).rglob('25_qualitative*.png') if 'figures_notitle' not in p.parts],
             key=lambda p: p.stat().st_mtime)[-1]
print('source:', src)
img = np.asarray(PILImage.open(src).convert('RGB'), np.float32) / 255
sat = img.max(2) - img.min(2)
nonwhite = img.min(2) < 0.92

# find the image panels (big non-white blocks)
lab, _ = ndi.label(ndi.binary_opening(nonwhite, np.ones((25, 25))))
boxes = [s for s in ndi.find_objects(lab)
         if s and s[0].stop - s[0].start > 80 and s[1].stop - s[1].start > 80]

VIVID = {'panc': (1.00, 0.90, 0.00), 'tumor': (0.00, 0.90, 0.46),
         'base': (1.00, 0.09, 0.27), 'prop': (0.00, 0.90, 1.00)}
HUES = {'panc': 0.12, 'tumor': 0.36, 'base': 0.00, 'prop': 0.53}
keys = list(HUES)

out = img.copy()
for ys, xs in boxes:
    P, S = img[ys, xs], sat[ys, xs]
    if (S > 0.25).mean() > 0.30:                       # texture stream (colour map) → unchanged
        continue
    g = np.clip((P.mean(2) - WIN01[0]) / (WIN01[1] - WIN01[0]), 0, 1)
    Q = np.repeat(g[..., None], 3, 2)                  # higher-contrast CT
    line = S > 0.15                                    # coloured contour pixels
    if line.any():
        h = rgb_to_hsv(np.clip(P, 0, 1))[..., 0]
        cls = np.stack([np.minimum(abs(h - HUES[k]), 1 - abs(h - HUES[k])) for k in keys], -1).argmin(-1)
        thick = ndi.binary_dilation(line, iterations=THICK)
        _, (iy, ix) = ndi.distance_transform_edt(~line, return_indices=True)
        cls = cls[iy, ix]
        Q[ndi.binary_dilation(thick) & ~thick] = 0     # black edge
        for i, k in enumerate(keys):
            Q[thick & (cls == i)] = VIVID[k]           # bold vivid outline
    out[ys, xs] = Q

# crop: drop suptitle + empty gap (keep first-row panel titles) and white margins
rows = nonwhite.any(1)
y = min(s[0].start for s in boxes) - 1
while y > 0 and not rows[y]: y -= 1
while y > 0 and rows[y]: y -= 1
y0 = max(y - 4, 0)
cols = np.where(nonwhite[y0:].any(0))[0]
crop = out[y0:, max(cols[0] - 4, 0): cols[-1] + 5]

# new legend in a thin band on top
h, w, _ = crop.shape; leg = 40
fig = plt.figure(figsize=(w / 72, (h + leg) / 72), dpi=72)
ax = fig.add_axes([0, 0, 1, h / (h + leg)]); ax.imshow(crop, interpolation='none'); ax.axis('off')
st = [pe.Stroke(linewidth=5.5, foreground='black'), pe.Normal()]
hd = [Line2D([], [], color=VIVID['panc'], lw=3, path_effects=st, label='pancreas (GT)'),
      Line2D([], [], color=VIVID['tumor'], lw=3, path_effects=st, label='tumor (GT)'),
      Line2D([], [], color=VIVID['base'], lw=3, ls='--', path_effects=st, label='baseline'),
      Line2D([], [], color=VIVID['prop'], lw=3, ls='--', path_effects=st, label='proposed')]
fig.legend(handles=hd, loc='center', bbox_to_anchor=(0.5, 1 - leg / 2 / (h + leg)),
           ncol=4, frameon=False, fontsize=15, handlelength=3)
fig.savefig(DST / '25_qualitative.png', dpi=216)
fig.savefig(DST / '25_qualitative.pdf', dpi=216)
plt.close(fig)
display(Image(filename=str(DST / '25_qualitative.png'), width=1100))