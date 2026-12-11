# ═════════════ FIGURE OUTPUT · EVERY FIGURE SAVED TO ONE SEPARATE FOLDER ═════════════
import re, matplotlib.pyplot as plt
ALLFIG = OUT / 'all_figures'
ALLFIG.mkdir(parents=True, exist_ok=True)
_FIGN = {'i': len(list(ALLFIG.glob('*.png')))}
def _fig_name(fig, name=None):
    if not name:
        t = fig._suptitle.get_text() if getattr(fig, '_suptitle', None) else next((a.get_title(loc='left') or a.get_title() for a in fig.axes if (a.get_title(loc='left') or a.get_title())), '')
        name = re.sub(r'[^A-Za-z0-9]+', '_', t).strip('_')[:60] or 'figure'
    _FIGN['i'] += 1
    return f"{_FIGN['i']:03d}_{name}"
def _save_all(fig, name=None):
    if getattr(fig, '_saved_all', False) or not fig.axes: return
    n = _fig_name(fig, name)
    for ext in ('png', 'pdf'): fig.savefig(ALLFIG / f'{n}.{ext}', dpi=300, bbox_inches='tight')
    fig._saved_all = True
_plt_show = getattr(plt, '_orig_show', plt.show); plt._orig_show = _plt_show
def _show(*a, **k):
    for i in plt.get_fignums(): _save_all(plt.figure(i))
    return _plt_show(*a, **k)
plt.show = _show
def fsave(fig, name):
    for ext in ('png', 'pdf'): fig.savefig(FIG / f'{name}.{ext}', dpi=300, bbox_inches='tight')
    _save_all(fig, name); _plt_show(); plt.close(fig)
try:
    import plotly.graph_objects as go
    _go_show = getattr(go.Figure, '_orig_show', go.Figure.show); go.Figure._orig_show = _go_show
    def _go_save(self, *a, **k):
        t = (self.layout.title.text or 'plotly') if self.layout.title else 'plotly'
        _FIGN['i'] += 1; self.write_html(str(ALLFIG / f"{_FIGN['i']:03d}_{re.sub(r'[^A-Za-z0-9]+', '_', t).strip('_')[:60]}.html"))
        return _go_show(self, *a, **k)
    go.Figure.show = _go_save
except ImportError:
    pass
print('all figures will be saved to:', ALLFIG)

import shutil
for p in sorted(FIG.glob('*')):
    if p.suffix in ('.png', '.pdf'): shutil.copy2(p, ALLFIG / p.name)
print(len(list(ALLFIG.glob('*.png'))), 'figures in', ALLFIG)