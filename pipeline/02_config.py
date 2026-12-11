# ═════════════ STAGE 0 · CONFIG · PATHS · STATE · STYLE ═════════════
import os, re, json, math, time, random, shutil, gc, warnings, zipfile, tarfile, pickle
from pathlib import Path
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import seaborn as sns
import plotly.express as px, plotly.graph_objects as go, plotly.io as pio
from plotly.subplots import make_subplots
from tqdm.auto import tqdm
from scipy import ndimage as ndi
from sklearn.metrics import roc_auc_score, roc_curve
from IPython.display import display, clear_output
warnings.filterwarnings('ignore')


@dataclass
class CFG:
    project: str = 'HUDecoupled_PDAC'
    drive_root: str = os.environ.get('PARANET_DRIVE_ROOT', '/content/drive/MyDrive')
    local_root: str = os.environ.get('PARANET_LOCAL_ROOT', '/content/work')
    seed: int = 42
    keep_raw_on_drive: bool = False
    panorama_max_pos: int = 500
    panorama_max_neg: int = 300
    pano_pdac_label: int = 1
    pano_pancreas_labels: tuple = (4, 5)
    spacing: tuple = (1.5, 0.8, 0.8)
    roi_margin_mm: float = 20.0
    hu_clip: tuple = (-1024, 2000)
    hu_window: tuple = (-160, 240)
    decouple_sigma_mm: float = 3.0
    tex_scale: float = 25.0
    iso_T: float = 10.0
    lowc_T: float = 20.0
    split: tuple = (0.7, 0.1, 0.2)
    patch: tuple = (48, 96, 96)
    pre_patch: tuple = (32, 64, 64)
    ch: tuple = (24, 48, 96, 192, 320)
    ach: tuple = (8, 16, 32, 64, 96)
    strides: tuple = ((1, 2, 2), (2, 2, 2), (2, 2, 2), (2, 2, 2))
    emb_dim: int = 32
    bank_size: int = 300
    syn_radius_mm: tuple = (4.0, 15.0)
    curriculum_frac: float = 0.6
    synth_version: int = 2
    p_syn: float = 0.30
    p_reduce: float = 0.20
    p_pos: float = 0.67
    pre_epochs: int = 40
    pre_iters: int = 150
    pre_bs: int = 16
    pre_lr: float = 3e-4
    pre_tau: float = 0.2
    lam_adv_pre: float = 0.1
    epochs: int = 120
    iters: int = 250
    bs: int = 2
    lr: float = 2e-4
    lam_con: float = 0.1
    lam_adv: float = 0.05
    con_samples: int = 256
    con_tau: float = 0.1
    con_sigma_hu: float = 15.0
    val_every: int = 5
    val_cases: int = 40
    min_lesion_vox: int = 30
    workers: int = 2
    gate_min_gain_dice: float = 0.01
    gate_min_gain_lowc_sens: float = 0.03
    auto_ablations_if_gain: bool = True
    extra_seeds_if_gain: tuple = ()
    tta_pp: bool = True
    pp_dilate_vox: int = 3
    fast: bool = True


C = CFG()
for _k, _v in globals().get('C_OVERRIDES', {}).items(): setattr(C, _k, _v)   # values from configs/paranet.yaml (scripts/run_pipeline.py)
if C.fast: C.epochs, C.iters, C.pre_epochs, C.val_cases = 60, 200, 20, 30
TAG = 'fast' if C.fast else 'full'
DRIVE = Path(C.drive_root) / C.project
LOCAL = Path(C.local_root)
RAW, PROC_P, PROC_M = DRIVE / 'raw', DRIVE / 'proc' / 'panorama', DRIVE / 'proc' / 'msd'
META, CKPT, RES, FIG = DRIVE / 'meta', DRIVE / 'ckpt', DRIVE / 'results', DRIVE / 'figs'
RUN_CK, RUN_RES = (CKPT / TAG, RES / TAG) if C.fast else (CKPT, RES)
TAB = RUN_RES / 'tables'
CACHE, TMP = LOCAL / 'cache', LOCAL / 'tmp'
for p in [RAW, PROC_P, PROC_M, META, CKPT, RES, FIG, RUN_CK, RUN_RES, TAB, CACHE, TMP]:
    p.mkdir(parents=True, exist_ok=True)
(META / 'config.json').write_text(json.dumps(asdict(C), indent=2))
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
AMP = dict(device_type='cuda', dtype=torch.float16)

def show_table(df, title, digits=3, grad=None, cmap='Blues'):
    df = df.copy()
    fmt = {c: (f'{{:.{digits}f}}' if df[c].dtype.kind == 'f' else '{:,}') for c in df.select_dtypes('number').columns}
    def _build(with_grad):
        s = (df.style.set_caption(title).format(fmt, na_rep='—').hide(axis='index')
             .set_table_styles([{'selector': 'caption', 'props': 'caption-side: top; font-size: 15px; font-weight: 700; color: #1f2328; text-align: left; padding: 8px 0'},
                                {'selector': 'th', 'props': 'background-color: #f6f8fa; color: #1f2328; border-bottom: 2px solid #d0d7de; padding: 5px 12px'},
                                {'selector': 'td', 'props': 'padding: 4px 12px; border-bottom: 1px solid #eaeef2'}]))
        if with_grad and grad: s = s.background_gradient(cmap=cmap, subset=[c for c in grad if c in df.columns])
        s.to_html(); return s
    try: sty = _build(True)
    except Exception: sty = _build(False)
    display(sty)
    df.to_csv(TAB / (re.sub(r'[^a-z0-9]+', '_', title.lower()).strip('_')[:80] + '.csv'), index=False)

STATE = DRIVE / 'state.json'
def _st(): return json.loads(STATE.read_text()) if STATE.exists() else {}
def done(k): return bool(_st().get(k, False))
def mark(k, v=True):
    s = _st(); s[k] = v; STATE.write_text(json.dumps(s, indent=2))

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = True

PAL = dict(bg='#ffffff', panel='#f6f8fa', fg='#1f2328', grid='#d0d7de', prop='#0072B2', base='#D55E00',
           acc='#E69F00', ok='#009E73', pur='#7B61FF', muted='#57606a')
CONT = dict(panc='#ffd166', tumor='#3fb950', prop='#00d4ff', base='#ff6b6b')
BINS = ['strong hypo', 'moderate hypo', 'mild hypo', 'iso', 'hyper']
BIN_COL = dict(zip(BINS, ['#08519c', '#3182bd', '#9ecae1', '#e6550d', '#fd8d3c']))
RUN_COL = {'proposed': PAL['prop'], 'baseline': PAL['base'], 'nnunet': '#8B5A2B', 'swinunetr': '#6E7781',
           'abl_no_synth': '#E69F00', 'abl_no_con': '#009E73', 'abl_no_pre': '#7B61FF', 'abl_no_decouple': '#CC79A7',
           'abl_no_curriculum': '#B8860B', 'proposed_v2': '#00A6D6', 'proposed_dual': '#003F7F',
           'abl_dual_avg': '#56B4E9', 'abl_dual_nocontrast': '#999933'}
plt.rcParams.update({'figure.facecolor': PAL['bg'], 'axes.facecolor': PAL['bg'], 'axes.edgecolor': PAL['grid'],
                     'axes.labelcolor': PAL['fg'], 'text.color': PAL['fg'], 'xtick.color': PAL['muted'],
                     'ytick.color': PAL['muted'], 'grid.color': PAL['grid'], 'axes.grid': True, 'grid.alpha': 0.6,
                     'font.size': 11, 'axes.titleweight': 'bold', 'axes.titlesize': 13,
                     'legend.facecolor': PAL['panel'], 'legend.edgecolor': PAL['grid'],
                     'savefig.facecolor': PAL['bg']})
pio.templates.default = 'plotly_white'
PLY = dict(paper_bgcolor=PAL['bg'], plot_bgcolor=PAL['panel'], font=dict(color=PAL['fg'], family='Inter, Arial'))

def save(fig, name):
    if isinstance(fig, go.Figure):
        fig.update_layout(**PLY); fig.write_html(str(FIG / f'{name}.html')); fig.show()
    else:
        fig.savefig(FIG / f'{name}.png', dpi=160, bbox_inches='tight'); plt.show(); plt.close(fig)

def win(x, lo=None, hi=None):
    lo, hi = (lo, hi) if lo is not None else C.hu_window
    return np.clip((np.asarray(x, np.float32) - lo) / (hi - lo), 0, 1)

def hu_bin(d, T=None):
    T = C.iso_T if T is None else T
    if d is None or np.isnan(d): return 'none'
    if abs(d) <= T: return 'iso'
    if d > T: return 'hyper'
    if d < -40: return 'strong hypo'
    if d < -20: return 'moderate hypo'
    return 'mild hypo'

STAGES = [('msd_proc', 'MSD\n→ Drive'), ('panorama_labels', 'PANORAMA\nlabels'), ('panorama_proc', 'PANORAMA\n→ Drive'),
          ('split', 'Patient\nsplit'), ('bank', 'Tumor\nbank'), ('pretrain', 'Stage A\npretrain'),
          ('train_proposed', 'Stage B\nproposed'), ('train_baseline', 'Baseline'), ('gate_done', 'Gain\ngate'),
          ('ablations', 'Ablations'), ('eval', 'Test +\nexternal'), ('report', 'Report')]

def show_state():
    s = _st(); fig, ax = plt.subplots(figsize=(19, 2.1)); ax.axis('off')
    ax.set_xlim(0, len(STAGES)); ax.set_ylim(0, 1)
    for i, (k, lbl) in enumerate(STAGES):
        ok = bool(s.get(k))
        ax.add_patch(FancyBboxPatch((i + 0.07, 0.18), 0.86, 0.64, boxstyle='round,pad=0.02,rounding_size=0.1',
                                    fc=PAL['ok'] if ok else PAL['panel'], ec=PAL['ok'] if ok else PAL['grid'], lw=1.5))
        ax.text(i + 0.5, 0.5, lbl, ha='center', va='center', fontsize=9, fontweight='bold',
                color=PAL['bg'] if ok else PAL['muted'])
        if i < len(STAGES) - 1:
            ax.annotate('', xy=(i + 1.07, 0.5), xytext=(i + 0.93, 0.5), arrowprops=dict(arrowstyle='->', color=PAL['muted']))
    ax.set_title(f'Pipeline state  ·  {sum(bool(s.get(k)) for k, _ in STAGES)}/{len(STAGES)} stages persisted on Drive',
                 loc='left', color=PAL['fg'])
    plt.show(); plt.close(fig)

show_state()