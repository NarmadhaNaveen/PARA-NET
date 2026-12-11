# ═════════════ SETUP · CONFIGURATION · PATHS · STATE · HELPERS (run before Stage A) ═════════════
import contextlib, copy, inspect
from scipy.stats import permutation_test, spearmanr
from matplotlib.colors import TwoSlopeNorm, ListedColormap
from matplotlib.lines import Line2D
from IPython.display import Image as IPImage

CFG = dict(
    run_id='v4_signnet_20261027',                      # Drive folder of the trained checkpoints and the evaluation cache (kept, so nothing retrains)
    seeds=(1, 2, 3),                                   # U-Net baseline: three seeds
    extra_baselines=('attunet', 'segresnet', 'unetpp'),   # published architectures, trained exactly like the U-Net baseline
    extra_seeds=(1, 2, 3),                             # three seeds each
    full_epochs=120, full_iters=250,                   # training budget of every U-Net-family run
    anat_labels=dict(duct=5, cbd=6, vein=2, artery=3), # PANORAMA label legend (verified against DIAGNijmegen/panorama_labels)
    nnunet=True, nnunet_id=501, nnunet_epochs=100, nnunet_save_every=5,   # reference nnU-Net run (100 epochs): pancreas for the RA channel at inference
    nnunet_cmp_epochs=225,                             # nnU-Net v2 comparator, seeds 1–3: the same budget as PARA-Net (225 epochs from scratch)
    nnunet_da_procs=max(2, os.cpu_count() or 2),       # augmentation workers = CPU cores (more cores → faster nnU-Net epochs)
    nnunet_tta=False,                                  # main analysis: no mirroring TTA for any model (the upgrade analysis uses TTA for every model)
    confirm_seed=2026, confirm_manual_only=True, confirm_max_pos=None, confirm_max_neg=60, confirm_min_pos=60,   # 60 controls
    auto_roi=True, auto_roi_secondary=False, ts_fast=True, ts_min_vox=100,   # automatic ROI on the confirmation cohort
    auto_retry_crashed=True,                           # re-run automatic-ROI cases that crashed (memory) once, with the fixed pipeline
    auto_roi_fallback=True,                            # no pancreas from the fast model → full model (1.5 mm) → duodenum + portal/splenic vein; same for every model
    secondary_eval=True,                               # also evaluate the internal-test and MSD cohorts
    msd_drop_overlap=True,                             # drop MSD cases whose PANORAMA copy was used for training or checkpoint selection
    indep=True,                                        # independent cohort never used in development: CPTAC-PDA (PDAC) + CPTAC-CCRCC (controls), automatic ROI
    alpha=0.05, boots=5000, perms=50000,
    # ── PARA-Net: MedNeXt in the nnU-Net v2 pipeline + anatomy classes + parenchyma-relative attenuation channel ──
    anat_id=502,                                       # nnU-Net dataset with anatomy classes (same images, split and plans as 501)
    ra_id=503,                                         # Dataset 503 = Dataset 502 + the relative-attenuation (RA) input channel
    resenc_planner='nnUNetPlannerResEncM', resenc_plans='nnUNetResEncUNetMPlans',   # nnU-Net's residual-encoder M preset (Isensee et al., MICCAI 2024)
    mx_epochs=225,                                     # PARA-Net and its ablation: 225 epochs from scratch (1000 = nnU-Net default)
    mx_save_every=10,                                  # checkpoint every 10 epochs (a disconnect costs at most 10 epochs)
    mx_variant='B', mx_kernel=3,                       # MedNeXt-B, 3×3×3 kernels (Roy et al., MICCAI 2023; MONAI implementation)
    mx_lr=1e-3,                                        # MedNeXt authors' recipe: AdamW, lr 1e-3, poly decay (nnU-Net data pipeline and loss unchanged)
    mx_compile=True,                                   # torch.compile for MedNeXt; set False if compilation fails on your runtime
    mx_checkpoint='auto',                              # gradient checkpointing: same network and weights, less GPU memory, slower; 'auto' checkpoints
                                                       # only the fewest highest-resolution levels needed to fit this GPU; True (all) / False (none) to force
    ra_clip=5.0, ra_min_sd=10.0, ra_min_vox=200,       # RA = clip((HU − parenchyma median) / parenchyma SD, ±ra_clip); SD floor in HU; min reference voxels
    # ── seeds of the nnU-Net-type models (seeds 2–3 use an identical trainer with a fixed seed) ──
    nnu_seeds=(1, 2, 3),
    nnu_seed_models=('mxra', 'mxnext', 'nnunet'),
    # ── parallel training: None = this session trains every missing run; a tuple of run keys = only those (the rest are trained
    #    by another Colab session that shares this Drive). Keys: 'nnunet', 'mxra_s2', 'mxra_s3', 'mxnext_s2', 'mxnext_s3',
    #    'nnunet_s2', 'nnunet_s3'. Never give the same key to two sessions.
    train_only=None)
CFG.update(globals().get('CFG_OVERRIDES', {}))   # values from configs/paranet.yaml (scripts/run_pipeline.py)
EVAL_CODE = 'v4-eval-v1'       # cache key of the saved evaluations (changing it re-evaluates every model)
RA_CODE = 'ra-v1'              # bump if the relative-attenuation map is edited (forces a new Dataset 503 and new evaluations)
PROPOSED, PSHORT = 'mxra', 'PARA-Net'
ABLATION = 'mxnext'            # the matched ablation: identical to the proposed model without the RA channel

SEED_CK = CKPT / CFG['run_id']
RES_ROOT = RUN_RES / CFG['run_id']
OUT = RES_ROOT / 'final'                            # this notebook's protocol, tables, figures and report (earlier output folders are not touched)
FIG, TAB, EVC = OUT / 'figures', OUT / 'tables', RES_ROOT / 'eval'   # EVC = evaluation cache (reused: identical checkpoints and settings)
AUXP = DRIVE / 'proc' / 'panorama_anatomy'          # anatomy labels in the same ROI geometry as proc/panorama
PROC_C = DRIVE / 'proc' / 'panorama_confirm'        # reference-ROI confirmation cases
AUTO = DRIVE / 'proc' / 'auto_roi'                  # automatic-ROI cases, one folder per cohort
ANAT_CACHE = CACHE / 'anatomy'
NNU = DRIVE / 'nnunet'; NNU_RES = NNU / 'results'; NNU_PRE_TAR = NNU / 'preprocessed.tar'
NNU_RAW, NNU_PRE = LOCAL / 'nnunet_raw', LOCAL / 'nnunet_preprocessed'
NNU_NAME, NNU_TR = f"Dataset{CFG['nnunet_id']:03d}_PDACROI", 'nnUNetTrainerV4'
NNU_CMP_TR = NNU_TR if CFG['nnunet_cmp_epochs'] == CFG['nnunet_epochs'] else f"nnUNetTrainerV4_{CFG['nnunet_cmp_epochs']}ep"
ANAT_NAME, ANAT_PRE_TAR = f"Dataset{CFG['anat_id']:03d}_PDACANAT", NNU / 'preprocessed_502.tar'
RA_NAME, SCHED_TR, RESENC_PLANS = f"Dataset{CFG['ra_id']:03d}_PDACRA", 'nnUNetTrainerV6', CFG['resenc_plans']
RA_PRE_TAR = NNU / f'preprocessed_503_{RA_CODE}.tar'
MX_TR = 'nnUNetTrainerMedNeXt'
# Trainer class names (nnUNetTrainerV4, nnUNetTrainerV4_225ep, nnUNetTrainerV6, ...) are stored inside the saved checkpoints and name their
# result folders, so they are kept exactly as trained.
# nnU-Net-type models: key → dataset, trainer, plans, whether anatomy classes are merged back to background / pancreas / tumor,
# and whether the model takes the relative-attenuation channel (two-pass inference: nnU-Net 501 provides the parenchyma reference)
NNU_MODELS = {'nnunet': dict(id=CFG['nnunet_id'], name=NNU_NAME, tr=NNU_CMP_TR, merge=False),
              'nnref':  dict(id=CFG['nnunet_id'], name=NNU_NAME, tr=NNU_TR, merge=False),     # reference run: pancreas for the RA channel (not a comparator)
              'mxnext': dict(id=CFG['anat_id'], name=ANAT_NAME, tr=MX_TR, plans=RESENC_PLANS, merge=True),
              'mxra':   dict(id=CFG['ra_id'], name=RA_NAME, tr=MX_TR, plans=RESENC_PLANS, merge=True, ra=True)}
RA_REF = 'nnref'   # pass-1 pancreas for the RA channel at inference: one fixed model, so every PARA-Net seed sees the same input
# nnU-Net-type keys: 'mxra' = seed 1 (the original run), 'mxra_s2' / 'mxra_s3' = extra seeds (trainer subclass 'nnUNetTrainerMedNeXt_s2', own folder)
def is_nnu(key): return fam_of(key) in NNU_MODELS
def nnu_seed(key): return 1 if key in NNU_MODELS else int(key.rsplit('_s', 1)[1])
def nnu_tr(key): tr = NNU_MODELS[fam_of(key)]['tr']; return tr if nnu_seed(key) == 1 else f'{tr}_s{nnu_seed(key)}'
def nnu_plans(key): return NNU_MODELS[fam_of(key)].get('plans', 'nnUNetPlans')
def nnu_fold(key): m = NNU_MODELS[fam_of(key)]; return NNU_RES / m['name'] / f"{nnu_tr(key)}__{nnu_plans(key)}__3d_fullres" / 'fold_0'
def train_here(key): return CFG['train_only'] is None or key in CFG['train_only']
for p in (SEED_CK, RES_ROOT, OUT, FIG, TAB, EVC, AUXP, PROC_C, ANAT_CACHE, NNU_RES, NNU_RAW, NNU_PRE, DRIVE / 'totalseg_weights',
          *[AUTO / c for c in ('test', 'external', 'confirm', 'indep')]):
    p.mkdir(parents=True, exist_ok=True)
os.environ.update(nnUNet_raw=str(NNU_RAW), nnUNet_preprocessed=str(NNU_PRE), nnUNet_results=str(NNU_RES),
                  nnUNet_n_proc_DA=str(CFG['nnunet_da_procs']), TOTALSEG_HOME_DIR=str(DRIVE / 'totalseg_weights'))
VML = float(np.prod(C.spacing)) / 1000          # mL per resampled voxel

FAM = {'mxra':    dict(name='PARA-Net (proposed)', color='#C0392B'),
       'mxnext':  dict(name='MedNeXt + anatomy (ablation)', color='#E67E22'),
       'nnunet':  dict(name='nnU-Net v2', color='#8B5A2B'),
       'unet':    dict(name='U-Net', color='#7F8C8D'),
       'attunet':   dict(name='Attention U-Net', color='#CC79A7'),
       'segresnet': dict(name='SegResNet', color='#B8860B'),
       'unetpp':    dict(name='UNet++', color='#34495E')}
MX_TRAIN = ['mxra', 'mxnext']                        # training order: the proposed model first
FAMILIES = ['mxra', 'mxnext', 'nnunet', 'unet', *CFG['extra_baselines']]
COMPARATORS = [f for f in ('mxnext', 'nnunet', 'unet', 'attunet', 'segresnet', 'unetpp') if f in FAMILIES]
# Comparator groups: Holm correction is applied within each group.
ROLE = {'mxnext': 'component', 'nnunet': 'nnunet', 'unet': 'baseline', 'attunet': 'baseline', 'segresnet': 'baseline', 'unetpp': 'baseline'}
ROLE_LAB = {'component': 'matched ablation (no RA channel)', 'nnunet': 'nnU-Net', 'baseline': 'published architectures'}
CLAB = {'val': 'Development validation (PANORAMA)', 'test': 'Internal test (PANORAMA)',
        'external': 'External (MSD Task07, mixed pancreatic masses)', 'confirm': 'Confirmation (unused PANORAMA patients)',
        'indep': 'Independent (CPTAC-PDA PDAC + CPTAC-CCRCC controls)'}
SLAB = {'gt': 'reference ROI', 'auto': 'automatic ROI'}
def fname(f): return FAM[f]['name']
def fcol(f): return FAM[f]['color']
def fam_seeds(f):
    if f in NNU_MODELS: return tuple(CFG['nnu_seeds']) if f in CFG['nnu_seed_models'] else (1,)   # fold 0 = our split for every seed
    return CFG['extra_seeds'] if f in CFG['extra_baselines'] else CFG['seeds']
def model_keys(f):
    if f in NNU_MODELS: return [f if s == 1 else f'{f}_s{s}' for s in fam_seeds(f)]
    return [f'{f}_s{s}' for s in fam_seeds(f)]
def cohort_sources(c):
    if c == 'indep': return ['auto']                     # no pancreas labels: automatic ROI only (the label-free setting of the primary analysis)
    return ['auto', 'gt'] if CFG['auto_roi'] and (c == 'confirm' or CFG['auto_roi_secondary']) else ['gt']
def fam_of(key): return key if key in NNU_MODELS else key.rsplit('_s', 1)[0]
def is_prop(f): return f == PROPOSED

def ckpt_of(key):
    if is_nnu(key): return nnu_fold(key) / 'checkpoint_final.pth'
    fam, s = key.rsplit('_s', 1)
    if fam in CFG['extra_baselines']: return SEED_CK / key / 'best.pt'
    return {"unet": SEED_CK / f"baseline_s{s}"}[fam] / "best.pt"

STATE_FILE = RES_ROOT / 'state.json'
def stage_state(): return json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
def stage_done(k): return bool(stage_state().get(k))
def stage_mark(k, v=True):
    s = stage_state(); s[k] = v; v3_json(STATE_FILE, s)

STAGES = [('anat', 'Anatomy\nlabels'), ('train', 'U-Net-family\ntraining'), ('nnunet', 'nnU-Net\nv2'), ('anat_data', 'Anatomy-class\ndataset'),
          ('paranet', 'PARA-Net'), ('seeds', 'Extra\nseeds'), ('val', 'Development\nvalidation'), ('cohorts', 'Confirmation\n+ auto ROI'),
          ('indep', 'Independent\ncohort'), ('protocol', 'Analysis\nprotocol'), ('eval', 'Evaluation'), ('stats', 'Statistics'), ('figures', 'Figures'),
          ('report', 'Report'), ('upgrade', 'Upgrade\nanalysis')]
def show_stages(title='PARA-Net pipeline'):
    s, n = stage_state(), len(STAGES)
    fig, ax = plt.subplots(figsize=(2.0 * n, 2.0)); ax.axis('off'); ax.set_xlim(0, n); ax.set_ylim(0, 1)
    for i, (k, lbl) in enumerate(STAGES):
        ok = bool(s.get(k))
        ax.add_patch(FancyBboxPatch((i + .07, .18), .86, .64, boxstyle='round,pad=0.02,rounding_size=0.12',
                                    fc=PAL['ok'] if ok else PAL['panel'], ec=PAL['ok'] if ok else PAL['grid'], lw=1.6))
        ax.text(i + .5, .5, lbl, ha='center', va='center', fontsize=9.5, fontweight='bold', color='white' if ok else PAL['muted'])
        if i < n - 1: ax.annotate('', xy=(i + 1.07, .5), xytext=(i + .93, .5), arrowprops=dict(arrowstyle='->', color=PAL['muted']))
    ax.set_title(f'{title}  ·  {sum(bool(s.get(k)) for k, _ in STAGES)}/{n} stages saved on Drive  ·  rerun from the top to resume', loc='left')
    plt.show(); plt.close(fig)

plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'grid.alpha': .35, 'grid.linestyle': ':',
                     'axes.titlelocation': 'left', 'figure.dpi': 110, 'legend.frameon': False, 'font.family': 'DejaVu Sans',
                     'axes.titlesize': 12.5, 'axes.labelsize': 11, 'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5,
                     'axes.titlepad': 8, 'savefig.pad_inches': .15})
def fw(f): return 'bold' if is_prop(f) else 'normal'           # proposed model is always drawn bold, red and as a star
def fmark(f): return '*' if is_prop(f) else 'o'
def fsize(f, base=110): return base * 3 if is_prop(f) else base
def fsave(fig, name):
    for ext in ('png', 'pdf'): fig.savefig(FIG / f'{name}.{ext}', dpi=300, bbox_inches='tight')
    plt.show(); plt.close(fig)
def ftable(df, title, name, digits=4, grad=None, cmap='Blues'):
    df.to_csv(TAB / f'{name}.csv', index=False); show_table(df, title, digits=digits, grad=grad, cmap=cmap)
def fmt_p(p): return '—' if not np.isfinite(p) else ('<0.001' if p < .001 else f'{p:.3f}')
def ci(v, lo, hi, d=3): return '—' if not np.isfinite(v) else f'{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]'

def sh(cmd, env=None):
    # Streams a long-running command's output into the notebook; raises on failure.
    cmd = [str(c) for c in cmd]; print('$', ' '.join(cmd))
    env = {**os.environ, **(env or {}), 'PYTHONUNBUFFERED': '1'}   # child prints each line at once (nnU-Net epoch logs would otherwise arrive in late chunks)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    for line in p.stdout: print(line, end='')
    if p.wait(): raise RuntimeError(f'command failed ({p.returncode}): {cmd[0]}')

def write_nii(arr, path, label=False):
    im = sitk.GetImageFromArray(np.asarray(arr).astype(np.uint8 if label else np.int16))
    im.SetSpacing(tuple(float(v) for v in C.spacing[::-1])); sitk.WriteImage(im, str(path), True)

def write_nii_f(arr, path):
    im = sitk.GetImageFromArray(np.asarray(arr, np.float32))
    im.SetSpacing(tuple(float(v) for v in C.spacing[::-1])); sitk.WriteImage(im, str(path), True)

def ra_map(img, ref_mask):
    # Parenchyma-relative attenuation: each voxel's HU as a z-score against this patient's own pancreatic parenchyma
    # (median and robust SD inside the reference mask). Falls back to soft tissue in the ROI if the reference is too small.
    hu = np.asarray(img, np.float32)
    ref = np.asarray(ref_mask, bool) if ref_mask is not None else np.zeros(hu.shape, bool)
    used = 'parenchyma' if ref.sum() >= CFG['ra_min_vox'] else 'soft-tissue fallback'
    v = hu[ref] if used == 'parenchyma' else hu[(hu > -100) & (hu < 300)]
    if v.size < CFG['ra_min_vox']: v = hu.ravel()
    med = float(np.median(v)); q1, q3 = np.percentile(v, [25, 75]); sd = max(float(q3 - q1) / 1.349, CFG['ra_min_sd'])
    return np.clip((hu - med) / sd, -CFG['ra_clip'], CFG['ra_clip']).astype(np.float32), dict(ref_median_hu=med, ref_sd_hu=sd, ref=used)

_HASH = {}
def file_hash(key):
    if key not in _HASH: _HASH[key] = v3_hash(ckpt_of(key))
    return _HASH[key]

show_stages()