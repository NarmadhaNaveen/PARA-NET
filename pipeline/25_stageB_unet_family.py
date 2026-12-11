# ═════════════ STAGE B · U-NET-FAMILY TRAINING (U-Net and published architectures, three seeds each) ═════════════
class PubNet(nn.Module):
    # Published architectures (MONAI reference implementations) with the same input handling as the U-Net baseline.
    def __init__(s, kind):
        super().__init__(); s.kind, s.decouple, s.dec, s.ds_logits = kind, False, HUDecouple(), None
        if kind == 'attunet':
            from monai.networks.nets import AttentionUnet
            s.net, s.mult = AttentionUnet(spatial_dims=3, in_channels=1, out_channels=3, channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2)), 16
        elif kind == 'segresnet':
            from monai.networks.nets import SegResNet
            s.net, s.mult = SegResNet(spatial_dims=3, in_channels=1, out_channels=3, init_filters=16, blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1)), 8
        else:
            from monai.networks.nets import BasicUNetPlusPlus
            s.net, s.mult = BasicUNetPlusPlus(spatial_dims=3, in_channels=1, out_channels=3, deep_supervision=False), 16

    def forward(s, hu, aux=False):
        _, _, x, mu = s.dec(hu); shp = x.shape[2:]
        pad = [(-n) % s.mult for n in shp]
        out = s.net(F.pad(x, (0, pad[2], 0, pad[1], 0, pad[0]), value=-1.0))
        if isinstance(out, (list, tuple)): out = out[0]   # BasicUNetPlusPlus returns a list
        out = out[:, :, :shp[0], :shp[1], :shp[2]]
        return (out, None, None, None, mu) if aux else out

# The shared engine's train_run builds models through build_model(); route the published architectures to PubNet.
if '_build_model_engine' not in globals(): _build_model_engine = build_model
def build_model(cfg):
    return PubNet(cfg['arch']) if cfg.get('arch') in CFG['extra_baselines'] else _build_model_engine(cfg)
for _b in CFG['extra_baselines']: RUNS[_b] = {**RUNS['baseline'], 'arch': _b}

@contextlib.contextmanager
def seed_context(seed):
    # Redirects the unchanged training engine to the seed-specific checkpoint folder and the full budget, then restores both.
    g = globals(); saved = dict(RUN_CK=g['RUN_CK'], epochs=C.epochs, iters=C.iters)
    try:
        g['RUN_CK'] = SEED_CK; C.epochs, C.iters = CFG['full_epochs'], CFG['full_iters']
        yield
    finally:
        g['RUN_CK'] = saved['RUN_CK']; C.epochs, C.iters = saved['epochs'], saved['iters']

for seed in CFG['seeds']:
    with seed_context(seed): train_run(f'baseline_s{seed}', seed=seed)
for seed in CFG['extra_seeds']:
    with seed_context(seed):
        for b in CFG['extra_baselines']: train_run(f'{b}_s{seed}', seed=seed)
missing = [k for f in FAMILIES if f not in NNU_MODELS for k in model_keys(f) if not (ckpt_of(k).parent / 'done.json').exists()]
if missing: raise RuntimeError(f'training incomplete: {missing} → rerun this cell')
stage_mark('train')
def _hist(key):
    h = pd.read_csv(ckpt_of(key).parent / 'history.csv'); return h.dropna(subset=['val_dice'])
fams = [f for f in FAMILIES if f not in NNU_MODELS]
nc = 4; nr = -(-len(fams) // nc)
fig, axes = plt.subplots(nr, nc, figsize=(5.2 * nc, 4.6 * nr), sharey=True, squeeze=False); axes = axes.ravel()
for ax in axes[len(fams):]: ax.axis('off')
for ax, f in zip(axes, fams):
    curves, many = [], len(model_keys(f)) > 1
    for k in model_keys(f):
        v = _hist(k); ax.plot(v.epoch, v.val_dice, color=fcol(f), lw=1 if many else 3, alpha=.45 if many else 1); curves.append(v.set_index('epoch').val_dice)
    best = [_hist(k).val_dice.max() for k in model_keys(f)]
    if many:
        m = pd.concat(curves, axis=1).mean(1); ax.plot(m.index, m.values, color=fcol(f), lw=3, label='seed mean')
    spread = f' ± {np.std(best, ddof=1):.3f} ({len(best)} seeds)' if many else ' (1 seed)'
    ax.set_title(f'{fname(f)}\nbest val {np.mean(best):.3f}{spread}', fontsize=11)
    ax.set_xlabel('epoch'); ax.axhline(V3['dice_target'], color='black', ls='--', lw=.8)
for a in axes[::nc]: a.set_ylabel('development validation tumor Dice')
axes[0].legend()
fig.suptitle("Figure 2 · Training dynamics (thin: seeds · thick: seed mean)",
             fontsize=15, fontweight='bold', x=.02, ha='left')
fig.tight_layout(); fsave(fig, 'fig02_training_seeds')
show_stages()