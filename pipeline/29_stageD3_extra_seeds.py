# ═════════════ STAGE D3 · EXTRA SEEDS (nnU-Net-type models) ═════════════
NNU_SEEDED = [f for f in CFG['nnu_seed_models'] if f in NNU_MODELS and len(fam_seeds(f)) > 1]
TR_MODULE = {NNU_TR: NNU_TR, NNU_CMP_TR: NNU_CMP_TR, SCHED_TR: SCHED_TR, MX_TR: MX_TR}   # trainer class → its module

def write_seed_trainers():
    # One subclass per extra seed: identical to the parent trainer; only the random seed differs (network initialisation and
    # main-process sampling; nnU-Net's augmentation workers are not seeded, as in nnU-Net itself).
    tdir = Path(nnunetv2.__file__).parent / 'training' / 'nnUNetTrainer'
    for f in NNU_SEEDED:
        base = NNU_MODELS[f]['tr']
        for s in fam_seeds(f):
            if s == 1: continue
            (tdir / f'{base}_s{s}.py').write_text(
                'import random, numpy as np, torch\n'
                f'from nnunetv2.training.nnUNetTrainer.{TR_MODULE[base]} import {base}\n\n'
                f'class {base}_s{s}({base}):\n'
                '    def initialize(self):\n'
                f'        random.seed({s}); np.random.seed({s}); torch.manual_seed({s}); torch.cuda.manual_seed_all({s})\n'
                '        super().initialize()\n')
    importlib.invalidate_caches()
write_seed_trainers()

_order = ([k for s in CFG['nnu_seeds'] if s != 1 for f in ('mxra', 'mxnext') if f in NNU_SEEDED for k in [f'{f}_s{s}']]
          + [k for s in CFG['nnu_seeds'] if s != 1 for f in ("nnunet",) if f in NNU_SEEDED for k in [f'{f}_s{s}']])
_todo = [k for k in _order if not ckpt_of(k).exists() and train_here(k)]
_elsewhere = [k for k in _order if not ckpt_of(k).exists() and not train_here(k)]
_mx_todo = [k for k in _todo if NNU_MODELS[fam_of(k)]['tr'] == MX_TR]
if _mx_todo and _gb > .92 * _tot:
    raise RuntimeError(f"MedNeXt-{CFG['mx_variant']} needs ≈{_gb:.0f} GB for {', '.join(_mx_todo)}: use a GPU with more memory, or set mx_checkpoint='auto'")
print(f"extra seeds: {len(_order)} runs · {len(_order) - len(_todo) - len(_elsewhere)} already trained · {len(_todo)} to train here"
      + (f" · {len(_elsewhere)} in another session ({', '.join(_elsewhere)})" if _elsewhere else '')
      + (f" · MedNeXt ≈{_hrs:.0f} h each ({len(_mx_todo)} runs)" if _mx_todo else ''))

for key in _order:
    f, s, fold = fam_of(key), nnu_seed(key), nnu_fold(key)
    if (fold / 'checkpoint_final.pth').exists(): print(f'{fname(f)} · seed {s} ✓ already trained'); continue
    if not train_here(key): print(f'{fname(f)} · seed {s} → trained in another session (train_only)'); continue
    sh(['nnUNetv2_train', NNU_MODELS[f]['id'], '3d_fullres', 0, '-tr', nnu_tr(key), '-p', nnu_plans(key)]
       + (["--c"] if (fold / "checkpoint_latest.pth").exists() else []))
if all(ckpt_of(k).exists() for k in _order): stage_mark('seeds')

# Per-seed training summary (nnU-Net's own logs: last-epoch EMA foreground pseudo-Dice on the validation patches)
def _ema(k):
    lg = torch.load(ckpt_of(k), map_location='cpu', weights_only=False).get('logging', {})
    return (len(lg.get('train_losses', [])), lg['ema_fg_dice'][-1] if lg.get('ema_fg_dice') else np.nan)
_rows = []
for f in NNU_SEEDED:
    for k in model_keys(f):
        if not ckpt_of(k).exists(): continue
        n_ep, ema = _ema(k)
        _rows.append(dict(model=fname(f), seed=nnu_seed(k), trainer=nnu_tr(k), epochs=n_ep, final_ema_pseudo_dice=ema))
ftable(pd.DataFrame(_rows), "Stage D3 · nnU-Net-type models · one row per seed", 'extra_seeds', grad=['final_ema_pseudo_dice'])
_missing = [k for k in ['nnunet', *_order] if not ckpt_of(k).exists()]
if _missing:
    raise RuntimeError(f"This session's runs are done. Still training elsewhere: {', '.join(_missing)}. "
                       "When every run has finished, use Run all once in any one session (train_only=None) to evaluate.")
show_stages()