# ═════════════ STAGE D2 · PARA-Net (MedNeXt in nnU-Net v2 + anatomy classes + relative-attenuation channel) ═════════════
import nnunetv2
CFG.setdefault('mx_checkpoint', 'auto')                 # lets this cell run without re-running Stage 0
try:
    from monai.networks.nets.mednext import create_mednext            # MONAI ≥ 1.4
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'monai>=1.4'], check=True)
    raise SystemExit('MONAI was upgraded for MedNeXt: Runtime ▸ Restart session, then Run all.')
(Path(nnunetv2.__file__).parent / 'training' / 'nnUNetTrainer' / f'{SCHED_TR}.py').write_text(
    'from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer\n\n'
    f'class {SCHED_TR}(nnUNetTrainer):\n'
    '    # Schedule of the PARA-Net runs; only the schedule length and checkpoint frequency differ from the default trainer.\n'
    '    def initialize(self):\n'
    f"        self.num_epochs = {CFG['mx_epochs']}\n"
    f"        self.save_every = {CFG['mx_save_every']}\n"
    '        super().initialize()\n\n'
    '    # FAST: skip the built-in final validation; the notebook evaluates checkpoint_final.pth itself (same metrics for every model).\n'
    '    def perform_actual_validation(self, save_probabilities: bool = False):\n'
    "        self.print_to_log_file('final validation skipped: evaluated by the notebook')\n")

TRAINER_MX_SRC = r'''
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from monai.networks.nets.mednext import create_mednext
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.__SCHED_TR__ import __SCHED_TR__
from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler

MX_VARIANT, MX_KERNEL, MX_LR, MX_COMPILE, MX_CKPT = __MX_VARIANT__, __MX_KERNEL__, __MX_LR__, __MX_COMPILE__, __MX_CKPT__
N_DS = 5      # outputs at full resolution and 1/2 … 1/16 (MedNeXt downsamples 4 times by 2 in every axis)


def _up_dec(up, dec, x, skip):
    return dec(up(x) + skip)


class MedNeXtNN(nn.Module):
    # MONAI MedNeXt with nnU-Net's conventions:
    # · the deep-supervision heads always exist, so training and inference share one state_dict;
    # · while deep supervision is on, all outputs are returned (also in eval mode, as nnU-Net's validation step expects);
    # · inputs are padded to a multiple of 16 and each output is cropped to the size nnU-Net's targets have at that scale;
    # · optional gradient checkpointing on the ckpt highest-resolution levels (0 = off, N_DS = every level incl. the bottleneck):
    #   activations there are recomputed in the backward pass instead of stored (identical outputs and weights, less memory).
    def __init__(self, n_in, n_out, deep_supervision, ckpt=None):
        super().__init__()
        self.net = create_mednext(MX_VARIANT, spatial_dims=3, in_channels=n_in, out_channels=n_out, kernel_size=MX_KERNEL, deep_supervision=True)
        self.deep_supervision = deep_supervision
        c = MX_CKPT if ckpt is None else ckpt
        self.ckpt = N_DS if c is True else int(c)

    def forward(self, x):
        shape = x.shape[2:]
        pad = [(-s) % 16 for s in shape]
        if any(pad): x = F.pad(x, [p for q in reversed(pad) for p in (0, q)])
        lv = self.ckpt if torch.is_grad_enabled() else 0
        run = lambda f, level, *a: checkpoint(f, *a, use_reentrant=False) if level < lv else f(*a)     # level 0 = full resolution
        n = self.net; x = n.stem(x); skips = []
        for L, (enc, down) in enumerate(zip(n.enc_stages, n.down_blocks)):
            x = run(enc, L, x); skips.append(x); x = run(down, L, x)
        x = run(n.bottleneck, len(n.enc_stages), x); ds = []
        for i, (up, dec) in enumerate(zip(n.up_blocks, n.dec_stages)):
            if self.deep_supervision: ds.append(n.out_blocks[i](x))
            x = run(_up_dec, len(n.dec_stages) - 1 - i, up, dec, x, skips[-(i + 1)])
        outs = [n.out_0(x), *ds[::-1]] if self.deep_supervision else [n.out_0(x)]
        outs = [o[(slice(None), slice(None), *[slice(0, round(s * 0.5 ** k)) for s in shape])] for k, o in enumerate(outs)]
        return outs if self.deep_supervision else outs[0]


def _io(args, kwargs):
    # Both nnU-Net call conventions (training and inference) → (input channels, output channels, deep supervision).
    args = [a for a in args if not isinstance(a, nnUNetTrainer)]
    if (args and isinstance(args[0], str)) or 'architecture_class_name' in kwargs:
        p = dict(zip(['architecture_class_name', 'arch_init_kwargs', 'arch_init_kwargs_req_import', 'num_input_channels',
                      'num_output_channels', 'enable_deep_supervision'], args)); p.update(kwargs)
        n_out = p['num_output_channels']
    else:
        p = dict(zip(['plans_manager', 'dataset_json', 'configuration_manager', 'num_input_channels', 'enable_deep_supervision'], args)); p.update(kwargs)
        n_out = p['plans_manager'].get_label_manager(p['dataset_json']).num_segmentation_heads
    return p['num_input_channels'], n_out, p.get('enable_deep_supervision', True)


class nnUNetTrainerMedNeXt(__SCHED_TR__):
    # Same schedule, plans, data pipeline, Dice + CE loss and split as the ResEnc-M runs.
    # Differences: the network (MedNeXt) and the optimiser (AdamW, lr 1e-3, poly decay: the MedNeXt authors' recipe).
    def initialize(self):
        self.initial_lr = MX_LR
        super().initialize()

    @staticmethod
    def build_network_architecture(*args, **kwargs):
        return MedNeXtNN(*_io(args, kwargs))

    def _get_deep_supervision_scales(self):
        return [[0.5 ** k] * 3 for k in range(N_DS)] if self.enable_deep_supervision else None

    def set_deep_supervision_enabled(self, enabled: bool):
        mod = self.network.module if self.is_ddp else self.network
        getattr(mod, '_orig_mod', mod).deep_supervision = enabled

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.network.parameters(), self.initial_lr, weight_decay=self.weight_decay, eps=1e-4)
        return opt, PolyLRScheduler(opt, self.initial_lr, self.num_epochs)

    def _do_i_compile(self):
        # compile is skipped together with checkpointing (the combination is fragile across torch versions)
        return MX_COMPILE and not MX_CKPT and super()._do_i_compile()
'''
def write_mx_trainer(ckpt):
    # Writes the trainer file read by nnUNetv2_train; ckpt = number of checkpointed levels (True = all; same network and weights).
    (Path(nnunetv2.__file__).parent / 'training' / 'nnUNetTrainer' / f'{MX_TR}.py').write_text(
        TRAINER_MX_SRC.replace('__SCHED_TR__', SCHED_TR).replace('__MX_VARIANT__', repr(CFG['mx_variant'])).replace('__MX_KERNEL__', str(int(CFG['mx_kernel'])))
                      .replace('__MX_LR__', repr(float(CFG['mx_lr']))).replace('__MX_COMPILE__', repr(bool(CFG['mx_compile'])))
                      .replace('__MX_CKPT__', str(5 if ckpt is True else int(ckpt))))
    importlib.invalidate_caches()
    return importlib.reload(importlib.import_module(f'nnunetv2.training.nnUNetTrainer.{MX_TR}'))
MXT = write_mx_trainer(CFG['mx_checkpoint'] is True)
SPLIT = [dict(train=sorted(train_df.case_id.astype(str)), val=sorted(val_df.case_id.astype(str)))]

def ensure_preprocessed(dataset_id, pre_dir, plans_name, tar, export):
    # Preprocessed arrays for one plans file. The Drive archive is written only after a successful preprocess, so it marks completion:
    # archive present → reuse (extract if needed); otherwise export + nnUNetv2_preprocess, then archive.
    cfg = json.loads((pre_dir / f'{plans_name}.json').read_text())['configurations']['3d_fullres']
    data = pre_dir / cfg['data_identifier']
    if tar.exists():
        if not (data.exists() and any(data.iterdir())):
            with tarfile.open(tar) as tf: tf.extractall(NNU_PRE)
        return cfg
    export()
    sh(['nnUNetv2_preprocess', '-d', dataset_id, '-plans_name', plans_name, '-c', '3d_fullres', '-np', 2])
    tmp = Path(str(tar) + '.tmp')
    with tarfile.open(tmp, 'w') as tf: tf.add(data, arcname=f'{pre_dir.name}/{data.name}')
    os.replace(tmp, tar); return cfg

# 1 · ResEnc-M plans for Dataset 502 (nnU-Net's own residual-encoder planner, self-configured on these data; stored on Drive once)
PLANS_ANAT_DRIVE = NNU / f'{RESENC_PLANS}_{ANAT_NAME}.json'
pf_anat = pre_anat / f'{RESENC_PLANS}.json'
if not pf_anat.exists():
    if PLANS_ANAT_DRIVE.exists(): shutil.copy(PLANS_ANAT_DRIVE, pf_anat)
    else:
        export_anat()                                   # the planner reads the raw dataset (cases already exported are skipped)
        sh(['nnUNetv2_plan_experiment', '-d', CFG['anat_id'], '-pl', CFG['resenc_planner']])
        pr = json.loads(pf_anat.read_text()); c_res = pr['configurations']['3d_fullres']
        same = all(c_res.get(k) == plans_anat.get(k) for k in ('spacing', 'normalization_schemes', 'use_mask_for_norm', 'resampling_fn_data',
                                                       'resampling_fn_data_kwargs', 'resampling_fn_seg', 'resampling_fn_seg_kwargs'))
        if same: c_res['data_identifier'] = plans_anat['data_identifier']   # identical preprocessing → reuse the Dataset 502 arrays
        v3_json(pf_anat, pr); shutil.copy(pf_anat, PLANS_ANAT_DRIVE)
cfg_anat = json.loads(pf_anat.read_text())['configurations']['3d_fullres']
if cfg_anat['data_identifier'] != plans_anat['data_identifier']:          # different preprocessing than Dataset 502 → its own arrays
    cfg_anat = ensure_preprocessed(CFG['anat_id'], pre_anat, RESENC_PLANS, NNU / f'preprocessed_502_{RESENC_PLANS}.tar', export_anat)
v3_json(pre_anat / 'splits_final.json', SPLIT)

# 2 · Dataset 503 = Dataset 502 + the relative-attenuation channel; plans copied from 502 (identical network apart from 2 input channels)
pre_ra = NNU_PRE / RA_NAME; pre_ra.mkdir(parents=True, exist_ok=True)
RA_STATS = NNU / f'ra_stats_train_{RA_CODE}.csv'
DS_RA = dict(channel_names={'0': 'CT', '1': 'noNorm'}, labels=LAB7, numTraining=len(SPLIT[0]['train']) + len(SPLIT[0]['val']), file_ending='.nii.gz',
           name=RA_NAME, description=f'Dataset502 + parenchyma-relative attenuation channel ({RA_CODE})')
def export_ra():
    raw = NNU_RAW / RA_NAME
    for d in ('imagesTr', 'labelsTr'): (raw / d).mkdir(parents=True, exist_ok=True)
    rows = pd.concat([train_df, val_df]); stats = []
    for r in tqdm(rows.itertuples(), total=len(rows), desc='nnU-Net 503 export (CT + relative attenuation)'):
        img, lab = load_case(r, mmap=False); lab = np.asarray(lab)
        ra, info = ra_map(img, lab == 1)                # training reference: annotated parenchyma (tumor excluded)
        t = lab == 2
        stats.append(dict(case_id=str(r.case_id), bin=getattr(r, 'bin', 'none'), tumor_hu=float(np.asarray(img)[t].mean()) if t.any() else np.nan,
                          tumor_ra=float(ra[t].mean()) if t.any() else np.nan, **info))
        if (raw / 'labelsTr' / f'{r.case_id}.nii.gz').exists(): continue
        write_nii(img, raw / 'imagesTr' / f'{r.case_id}_0000.nii.gz'); write_nii_f(ra, raw / 'imagesTr' / f'{r.case_id}_0001.nii.gz')
        write_nii(label_anat(r, lab), raw / 'labelsTr' / f'{r.case_id}.nii.gz', label=True)
    v3_json(raw / 'dataset.json', DS_RA); pd.DataFrame(stats).to_csv(RA_STATS, index=False)
pr_ra = json.loads(pf_anat.read_text()); pr_ra['dataset_name'] = RA_NAME
for cname, cfg in pr_ra['configurations'].items():
    if 'normalization_schemes' in cfg:
        cfg['normalization_schemes'] = [cfg['normalization_schemes'][0], 'NoNormalization']; cfg['use_mask_for_norm'] = [cfg['use_mask_for_norm'][0], False]
    if 'data_identifier' in cfg: cfg['data_identifier'] = f'{RESENC_PLANS}_{cname}'
pr_ra['foreground_intensity_properties_per_channel']['1'] = dict(max=CFG['ra_clip'], mean=0.0, median=0.0, min=-CFG['ra_clip'], std=1.0,
                                                               percentile_00_5=-CFG['ra_clip'], percentile_99_5=CFG['ra_clip'])   # unused: RA is not renormalised
v3_json(pre_ra / f'{RESENC_PLANS}.json', pr_ra); v3_json(pre_ra / 'dataset.json', DS_RA)
# nnU-Net copies dataset_fingerprint.json into each run folder; 503 was planned by copying 502's plans, so its fingerprint is 502's plus the RA channel
_fp_anat = pre_anat / 'dataset_fingerprint.json'
fp_ra = json.loads(_fp_anat.read_text()) if _fp_anat.exists() else dict(foreground_intensity_properties_per_channel={'0': pr_ra['foreground_intensity_properties_per_channel']['0']})
fp_ra['foreground_intensity_properties_per_channel']['1'] = pr_ra['foreground_intensity_properties_per_channel']['1']
v3_json(pre_ra / 'dataset_fingerprint.json', fp_ra)
cfg_ra = ensure_preprocessed(CFG['ra_id'], pre_ra, RESENC_PLANS, RA_PRE_TAR, export_ra)
v3_json(pre_ra / 'splits_final.json', SPLIT)
if cfg_ra['architecture'] != cfg_anat['architecture'] or cfg_ra['patch_size'] != cfg_anat['patch_size']:
    raise RuntimeError('Dataset 503 plans differ from the Dataset 502 ResEnc-M plans: the ablation would not be matched')

# 3 · Sanity: each RA network differs from its ablation only in the first convolution (1 vs 2 input channels);
#     MedNeXt returns outputs at exactly the sizes of nnU-Net's deep-supervision targets and fits this patch on this GPU
npar = lambda m: sum(p.numel() for p in m.parameters())
_m1, _m2 = MXT.MedNeXtNN(1, len(LAB7), True), MXT.MedNeXtNN(2, len(LAB7), True)
print(f"ResEnc-M plans · patch {cfg_ra['patch_size']} · batch {cfg_ra['batch_size']} · spacing {cfg_ra['spacing']} · "
      f"{cfg_ra['architecture']['network_class_name'].rsplit('.', 1)[-1]}")
print(f"parameters · MedNeXt-{CFG['mx_variant']} k{CFG['mx_kernel']} {npar(_m1) / 1e6:.2f} M (RA channel adds {npar(_m2) - npar(_m1)} weights)")
del _m1, _m2; gc.collect()
_want = [tuple(round(s * .5 ** k) for s in cfg_ra['patch_size']) for k in range(MXT.N_DS)]
_bs, _tot = cfg_ra['batch_size'], torch.cuda.get_device_properties(0).total_memory / 2**30

def mx_probe(ckpt):
    # One training step of PARA-Net on the real patch (batch 1, fp16 autocast as in nnU-Net) → (GB for the real batch, s per iteration).
    m = MXT.MedNeXtNN(2, len(LAB7), True, ckpt=ckpt).to(dev).train(); x = torch.randn(1, 2, *cfg_ra['patch_size'], device=dev)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        times = []
        for it in range(3):                               # step 0 = warm-up and memory; steps 1–2 timed
            torch.cuda.synchronize(); t0 = time.time()
            with torch.autocast('cuda', dtype=torch.float16): o = m(x)
            assert [tuple(z.shape[2:]) for z in o] == _want, f'MedNeXt output sizes {[tuple(z.shape[2:]) for z in o]} ≠ nnU-Net targets {_want}'
            sum(z.float().mean() for z in o).backward(); m.zero_grad(set_to_none=True); del o
            torch.cuda.synchronize(); times.append(time.time() - t0)
            if it == 0: gb = torch.cuda.max_memory_allocated() / 2**30 * _bs
        return gb, float(np.mean(times[1:])) * _bs
    except torch.cuda.OutOfMemoryError:
        return float('inf'), float('nan')
    finally:
        del m, x; gc.collect(); torch.cuda.empty_cache()

_mode = CFG['mx_checkpoint']
_gb, _sit = mx_probe(0)
print(f"MedNeXt-{CFG['mx_variant']} without checkpointing: ≈{_gb:.1f} GB for batch {_bs} · GPU {_tot:.0f} GB")
MX_CK = MXT.N_DS if _mode is True else 0 if _mode is False else int(_mode) if _mode != 'auto' else 0
if _mode == 'auto' and _gb > .92 * _tot:
    for MX_CK in range(1, MXT.N_DS + 1):              # fewest highest-resolution levels that fit: least recomputation, fastest
        _gb, _sit = mx_probe(MX_CK)
        if _gb <= .92 * _tot: break
elif MX_CK:
    _gb, _sit = mx_probe(MX_CK)
if MX_CK:
    print(f"MedNeXt-{CFG['mx_variant']} with gradient checkpointing on {MX_CK} of {MXT.N_DS} levels (highest resolution first): "
          f"≈{_gb:.1f} GB for batch {_bs} (same network and weights)")
MXT = write_mx_trainer(MX_CK)
_hrs = CFG['mx_epochs'] * (250 * _sit + 50 * _sit / 3) / 3600     # nnU-Net: 250 training + 50 validation iterations per epoch
print(f"MedNeXt sanity: output sizes match nnU-Net's targets · ≈{_sit:.2f} s per iteration · ≈{_hrs:.0f} h of GPU time per MedNeXt run "
      f"({CFG['mx_epochs']} epochs; data loading can add more)")
if _gb > .92 * _tot and not all((nnu_fold(k) / 'checkpoint_final.pth').exists() for k in ('mxra', 'mxnext')):
    raise RuntimeError(f"MedNeXt-{CFG['mx_variant']} needs ≈{_gb:.0f} GB even with checkpointing on {MX_CK} of {MXT.N_DS} levels: use a GPU with more memory, "
                       "or set mx_checkpoint='auto'")

# 4 · Why relative attenuation: tumor HU depends on the patient's parenchymal enhancement (training cases, annotated reference)
if RA_STATS.exists():
    st = pd.read_csv(RA_STATS); st = st[st.tumor_hu.notna()]
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.6), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    for b in BINS:
        g = st[st.bin == b]; axes[0].scatter(g.ref_median_hu, g.tumor_hu, s=22, color=BIN_COL[b], alpha=.8, edgecolor='white', lw=.4, label=b)
    lo_, hi_ = np.nanpercentile(st.ref_median_hu, [1, 99]); axes[0].plot([lo_, hi_], [lo_, hi_], color='black', ls='--', lw=1)
    rho = spearmanr(st.ref_median_hu, st.tumor_hu).correlation
    axes[0].set(xlabel='parenchyma median HU (this patient)', ylabel='tumor mean HU', title=f'tumor HU follows parenchymal enhancement (Spearman ρ = {rho:.2f})')
    axes[0].legend(title='attenuation bin', fontsize=8.5)
    axes[1].hist(st.ref_median_hu, bins=40, color=fcol(PROPOSED), alpha=.75)
    axes[1].set(xlabel='parenchyma median HU', ylabel='patients',
                title=f'between-patient spread of the reference: IQR {np.subtract(*np.nanpercentile(st.ref_median_hu, [75, 25])):.0f} HU')
    bp = [st[st.bin == b].tumor_ra.dropna().to_numpy() for b in BINS]
    keep_ = [i for i, d in enumerate(bp) if len(d)]
    axes[2].boxplot([bp[i] for i in keep_], positions=[i + 1 for i in keep_], showfliers=False, patch_artist=True, medianprops=dict(color='black'),
                    boxprops=dict(facecolor=fcol(PROPOSED), alpha=.35))
    for i, (b, d) in enumerate(zip(BINS, bp)): axes[2].scatter(np.full(len(d), i + 1) + np.random.default_rng(0).uniform(-.12, .12, len(d)), d, s=6, color=BIN_COL[b], alpha=.6)
    axes[2].set_xticks(range(1, len(BINS) + 1), BINS, rotation=20); axes[2].axhline(0, color='black', lw=1)
    axes[2].set(ylabel='tumor mean RA (z vs own parenchyma)', title='RA channel: tumor contrast in patient-specific units')
    fig.suptitle('Figure 3b · Why a parenchyma-relative attenuation channel (training cases)', fontsize=15, fontweight='bold', x=.02, ha='left')
    fig.tight_layout(); fsave(fig, 'fig03b_relative_attenuation')

# 5 · Architecture figure
fig, ax = plt.subplots(figsize=(19, 6.4)); ax.axis('off'); ax.set_xlim(0, 19); ax.set_ylim(0, 6.4)
_box(.2, 3.9, 2.0, 1.4, 'CT ROI\n1.5×0.8×0.8 mm', '#f6f8fa')
_box(2.8, 4.9, 3.1, 1.2, 'pass 1 · nnU-Net 501\npancreas segmentation', '#e8eaf6')
_box(2.8, 2.9, 3.1, 1.6, 'parenchyma reference\nmedian HU · robust SD\n(training: annotation)', '#fef9e7', bold=True)
_box(6.6, 2.9, 3.0, 1.6, 'relative attenuation\nRA = (HU − median) / SD\nclipped to ±5', '#fadbd8', bold=True)
_box(10.3, 3.0, 2.0, 2.4, '2-channel\ninput\n① CT (nnU-Net\nnormalisation)\n② RA', '#f6f8fa')
_box(13.0, 2.7, 3.0, 3.0, f"MedNeXt-{CFG['mx_variant']}\nConvNeXt blocks\n(k{CFG['mx_kernel']}, residual up/down)\nin the nnU-Net v2\npipeline", '#e8eaf6', bold=True)
_box(16.6, 3.3, 2.2, 1.8, '7 classes\nbg · pancreas · tumor\nduct · CBD · vein · artery', '#fdebd0')
_arrow((2.2, 4.6), (2.8, 5.4)); _arrow((4.35, 4.9), (4.35, 4.5)); _arrow((5.9, 3.7), (6.6, 3.7)); _arrow((9.6, 3.7), (10.3, 3.9))
_arrow((2.2, 4.4), (10.3, 4.8)); _arrow((12.3, 4.2), (13.0, 4.2)); _arrow((16.0, 4.2), (16.6, 4.2))
ax.text(13.0, 2.25, 'Dice + CE · deep supervision (5 scales) · anatomy classes summed back to bg / pancreas / tumor for evaluation', fontsize=9.5, color=PAL['muted'])
ax.text(2.8, 2.45, 'pass 1 provides one median and one SD per patient; no labels are used at inference', fontsize=9.5, color=PAL['muted'])
ax.set_title(f'Figure 1 · {PSHORT}: MedNeXt with anatomy classes and a parenchyma-relative attenuation channel', fontsize=15, fontweight='bold')
fsave(fig, 'fig01_para_net_architecture')

# 6 · Training: the proposed model, then its matched ablation; identical plans, schedule and split;
#     each run resumes from its last checkpoint
for key in MX_TRAIN:
    fold = nnu_fold(key)
    if (fold / 'checkpoint_final.pth').exists(): print(f'{fname(key)} ✓ already trained'); continue
    sh(['nnUNetv2_train', NNU_MODELS[key]['id'], '3d_fullres', 0, '-tr', NNU_MODELS[key]['tr'], '-p', RESENC_PLANS]
       + (['--c'] if (fold / 'checkpoint_latest.pth').exists() else []))
stage_mark('paranet')

# 7 · Training curves (nnU-Net's own logs)
fig, axes = plt.subplots(1, 3, figsize=(20, 5.2))
for key in ('nnunet', *MX_TRAIN[::-1]):
    if not ckpt_of(key).exists(): continue                                  # still training in another session
    lg = torch.load(ckpt_of(key), map_location='cpu', weights_only=False).get('logging', {})
    if not lg: continue
    ep = np.arange(1, len(lg['train_losses']) + 1); tum = [d[1] if len(d) > 1 else np.nan for d in lg['dice_per_class_or_region']]
    kw = dict(color=fcol(key), lw=3 if is_prop(key) else 1.8, label=fname(key))
    axes[0].plot(ep, lg['train_losses'], **kw); axes[0].plot(ep, lg['val_losses'], color=fcol(key), lw=1, ls='--')
    axes[1].plot(ep, pd.Series(tum).rolling(5, min_periods=1).mean(), **kw)
    axes[2].plot(ep, lg['ema_fg_dice'], **kw)
axes[0].set(title='loss (solid: train · dashed: validation)', xlabel='epoch')
axes[1].set(title='tumor pseudo-Dice on validation patches (5-epoch mean)', xlabel='epoch')
axes[2].set(title='EMA foreground pseudo-Dice (nnU-Net selection signal)', xlabel='epoch')
axes[1].legend(fontsize=9.5)
fig.suptitle(f"Figure 2c · Training: {PSHORT} and its matched ablation · vs nnU-Net",
             fontsize=15, fontweight='bold', x=.02, ha='left')
fig.tight_layout(); fsave(fig, "fig02c_paranet_training")
NET_DESC = {MX_TR: (f"MedNeXt-{CFG['mx_variant']} k{CFG['mx_kernel']}", f"AdamW lr {CFG['mx_lr']}"), SCHED_TR: ('ResEnc-M (nnU-Net)', 'SGD lr 0.01'),
        NNU_TR: ('PlainConvUNet (nnU-Net)', 'SGD lr 0.01'), NNU_CMP_TR: ('PlainConvUNet (nnU-Net)', 'SGD lr 0.01')}
ftable(pd.DataFrame([dict(model=fname(k), network=NET_DESC[NNU_MODELS[k]['tr']][0], optimiser=NET_DESC[NNU_MODELS[k]['tr']][1], dataset=NNU_MODELS[k]['name'],
                          plans=nnu_plans(k), trainer=NNU_MODELS[k]['tr'], inputs='CT + RA' if NNU_MODELS[k].get('ra') else 'CT',
                          classes=7 if NNU_MODELS[k]['merge'] else 3,
                          schedule=f"{CFG['nnunet_cmp_epochs']} epochs from scratch" if k == 'nnunet' else f"{CFG['mx_epochs']} epochs from scratch",
                          patch_size=str((cfg_ra if k != 'nnunet' else plans_plain)['patch_size']))
                     for k in (*MX_TRAIN, 'nnunet')]), f"Stage D2 · {PSHORT}, its matched ablation and nnU-Net v2", "model_family")
show_stages()