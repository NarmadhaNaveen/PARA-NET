import plotly.express as px
from matplotlib.patches import Patch
VIS_WIN = (-40, 200)
CONT.update(panc='#FFE600', tumor='#FF1744', prop='#00E5FF', base='#FF9100')
def _line(ax, m, c, lw, ls='-'):
    m = np.asarray(m).astype(float)
    ax.contour(m, [.5], colors=['black'], linewidths=lw + 2, linestyles=ls)
    ax.contour(m, [.5], colors=[c], linewidths=lw, linestyles=ls)
def overlay(ax, img2d, lab2d=None, pred2d=None, title='', box=None, raw=False, cmap='gray', vmin=None, vmax=None, pred_color=None):
    im = np.asarray(img2d, np.float32)
    if not raw: vmin, vmax = VIS_WIN
    if box is not None:
        im = im[box]
        lab2d = None if lab2d is None else np.asarray(lab2d)[box]
        pred2d = None if pred2d is None else np.asarray(pred2d)[box]
    ax.imshow(im, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='lanczos')
    if lab2d is not None:
        lab2d = np.asarray(lab2d)
        if (lab2d >= 1).any(): _line(ax, lab2d >= 1, CONT['panc'], 2.0)
        if (lab2d == 2).any(): _line(ax, lab2d == 2, CONT['tumor'], 2.6)
    if pred2d is not None and np.asarray(pred2d).any():
        _line(ax, np.asarray(pred2d) > 0, pred_color or CONT['prop'], 2.6, '--')
    ax.set_title(title, fontsize=9.5); ax.axis('off')
CONTOUR_LEGEND = [Patch(ec=CONT['panc'], fc='none', lw=2.5, label='pancreas (GT)'), Patch(ec=CONT['tumor'], fc='none', lw=2.5, label='tumour (GT)'),
                  Patch(ec=CONT['base'], fc='none', lw=2.5, ls='--', label='baseline'), Patch(ec=CONT['prop'], fc='none', lw=2.5, ls='--', label='proposed')]