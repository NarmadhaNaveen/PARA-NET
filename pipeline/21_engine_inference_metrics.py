@torch.no_grad()
def v3_predict(model, image):
    # CPU accumulation bounds GPU memory for large volumes.
    shape = np.asarray(image).shape; patch = V3['patch']
    pad = [(max(0, p-s)//2, max(0, p-s)-max(0, p-s)//2) for p, s in zip(patch, shape)]
    volume = np.pad(np.asarray(image, np.float32), pad, constant_values=-1024)
    starts = []
    for size, width in zip(volume.shape, patch):
        step = max(1, int(width * (1 - V3['overlap'])))
        starts.append(sorted(set(range(0, size-width+1, step)) | {size-width}))
    coords = [(a, b, c) for a in starts[0] for b in starts[1] for c in starts[2]]
    out = torch.zeros((3, *volume.shape)); count = torch.zeros(volume.shape)
    gaussian = _gauss_map(patch)
    transforms = [()] + ([(2,), (3,), (4,)] if V3['tta'] else [])
    model.eval()
    for k in range(0, len(coords), V3['inference_batch']):
        chunk = coords[k:k+V3['inference_batch']]
        inputs = np.stack([volume[a:a+patch[0], b:b+patch[1], c:c+patch[2]] for a, b, c in chunk])
        inputs = torch.from_numpy(inputs[:, None]).to(dev)
        probability = None
        for axes in transforms:
            with v3_amp():
                p = model(torch.flip(inputs, axes) if axes else inputs).float().softmax(1)
            if axes: p = torch.flip(p, axes)
            probability = p if probability is None else probability + p
        probability = (probability / len(transforms)).cpu()
        for (a,b,c), p in zip(chunk, probability):
            out[:, a:a+patch[0], b:b+patch[1], c:c+patch[2]] += p * gaussian
            count[a:a+patch[0], b:b+patch[1], c:c+patch[2]] += gaussian
    out /= count.clamp_min(1e-6)
    return out[:, pad[0][0]:pad[0][0]+shape[0], pad[1][0]:pad[1][0]+shape[1], pad[2][0]:pad[2][0]+shape[2]]

def v3_metrics(probability, lab):
    # Same argmax Dice and overlap-based detection definitions as the legacy code.
    # Dice is calculated before component filtering for every comparison.
    probability = probability.detach().cpu(); pred = probability.argmax(0).numpy()
    target = np.asarray(lab); tumor = target == 2; tumor_pred = pred == 2
    def dice(a, b):
        den = int(a.sum()) + int(b.sum())
        return 2 * int((a & b).sum()) / den if den else float('nan')
    cc, n = ndi.label(tumor_pred)
    sizes = np.bincount(cc.ravel()); ids = np.flatnonzero(sizes >= C.min_lesion_vox); ids = ids[ids > 0]
    keep = np.isin(cc, ids); hits = set(np.unique(cc[tumor & keep])) - {0}
    return dict(score=float(F.avg_pool3d(probability[2][None, None], 3, 1, 1).max()),
        dice_tumor=dice(tumor_pred, tumor) if tumor.any() else float('nan'),
        dice_panc=dice(pred >= 1, target >= 1), detected=bool((keep & tumor).any()) if tumor.any() else float('nan'),
        n_fp=len(set(ids.tolist()) - hits), pred_vox=int(keep.sum()))

@torch.no_grad()
def v3_validation(model):
    rows = []
    for r in tqdm(val_df.itertuples(), total=len(val_df), desc='full development validation', leave=False):
        image, lab = load_case(r, mmap=False)
        rows.append(dict(positive=bool(r.positive), lowc=bool(r.lowc), **v3_metrics(v3_predict(model, image), lab)))
    return summarize(pd.DataFrame(rows))

def v3_train(run, texture):
    rd = V3_CK / run; rd.mkdir(exist_ok=True)
    initial_path = RUN_CK / V3['init_run'] / 'best.pt'
    if not initial_path.exists(): raise FileNotFoundError(f'Run the unchanged baseline first: {initial_path}')
    training_config = {k:v for k,v in V3.items() if k not in ('run_heldout','train_matched_control','workers')}
    signature = dict(config=training_config, texture=texture, split_hash=V3_SPLIT_HASH, preprocessing=asdict(C),
                     initial_checkpoint_sha256=v3_hash(initial_path), code_hash=v3_runtime_code_hash())
    fingerprint = v3_digest(signature)
    if (rd / 'manifest.json').exists() and json.loads((rd / 'manifest.json').read_text())['fingerprint'] != fingerprint:
        raise RuntimeError(f'Configuration/code/data changed: set a new V3 version before using {rd}')
    v3_json(rd / 'manifest.json', dict(fingerprint=fingerprint, **signature))
    if (rd / 'done.json').exists():
        print(run, 'already completed with this configuration'); return
    seed_all(V3['seed'])
    model = HURefineV3(texture=texture).to(dev)
    model.initialize(torch.load(initial_path, map_location='cpu', weights_only=False)['model'])
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameter_groups(), weight_decay=V3['weight_decay'])
    def lr_scale(epoch):
        if epoch < V3['warmup']: return (epoch + 1) / V3['warmup']
        progress = (epoch - V3['warmup']) / max(1, V3['epochs'] - V3['warmup'])
        return .01 + .99 * .5 * (1 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    scaler = torch.amp.GradScaler('cuda', enabled=dev.type == 'cuda')
    start, best, history, updates = 0, -float('inf'), [], 0
    if (rd / 'last.pt').exists():
        state = torch.load(rd / 'last.pt', map_location='cpu', weights_only=False)
        if state['fingerprint'] != fingerprint: raise RuntimeError('Resume fingerprint mismatch')
        model.load_state_dict(state['model']); ema.load_state_dict(state['ema'])
        opt.load_state_dict(state['opt']); scheduler.load_state_dict(state['scheduler']); scaler.load_state_dict(state['scaler'])
        start, best, history, updates = state['epoch']+1, state['best'], state['history'], state['updates']
        set_rng_state(state['rng']); print(run, 'resumed from epoch', start)
    count = V3['updates_per_epoch'] * V3['accumulation'] * V3['batch_size']
    ds = V3Dataset(train_df, count, V3['seed']); loader = v3_loader(ds)
    if start == 0 and not history:
        scores = v3_validation(ema); best = scores['dice']
        if not np.isfinite(best): raise ValueError('Nonfinite initial validation Dice')
        save_ckpt(rd / 'best.pt', model=ema.state_dict(), epoch=-1, val=scores,
                  fingerprint=fingerprint, selection='full development validation tumor Dice, EMA')
        history.append(dict(epoch=0, loss=float('nan'), updates=0,
                            **{f'val_{k}':v for k,v in scores.items()}))
    for epoch in range(start, V3['epochs']):
        ds.epoch.value = epoch; model.train(); total = 0.; begin = time.time(); opt.zero_grad(set_to_none=True)
        for step, (x, y) in enumerate(tqdm(loader, desc=f'{run} {epoch+1}/{V3["epochs"]}', leave=False)):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with v3_amp():
                logits, deep = model(x, aux=True); loss = v3_loss(logits, deep, y)
            if not torch.isfinite(loss): raise FloatingPointError(f'{run}: nonfinite loss at {epoch+1}/{step}')
            scaler.scale(loss / V3['accumulation']).backward(); total += float(loss.detach())
            if (step+1) % V3['accumulation'] == 0:
                scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 12)
                scale = scaler.get_scale(); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                if scaler.get_scale() >= scale:
                    updates += 1; v3_ema_update(ema, model, updates)
        scheduler.step()
        row = dict(epoch=epoch+1, loss=total/len(loader), train_seconds=time.time()-begin, updates=updates,
                   lr_backbone=scheduler.get_last_lr()[0], lr_new=scheduler.get_last_lr()[1])
        if (epoch+1) % V3['val_every'] == 0 or epoch+1 == V3['epochs']:
            scores = v3_validation(ema); row.update({f'val_{k}': v for k,v in scores.items()})
            if not np.isfinite(scores['dice']): raise ValueError('Nonfinite validation Dice')
            if scores['dice'] > best:
                best = scores['dice']; save_ckpt(rd / 'best.pt', model=ema.state_dict(), epoch=epoch,
                    val=scores, fingerprint=fingerprint, selection='full development validation tumor Dice, EMA')
            print(run, 'epoch', epoch+1, '| Dice', round(scores['dice'],4), '| best', round(best,4), '| AUC', round(scores['auc'],4))
        history.append(row)
        save_ckpt(rd / 'last.pt', model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
            scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), epoch=epoch, best=best,
            history=history, updates=updates, rng=rng_state(), fingerprint=fingerprint)
        pd.DataFrame(history).to_csv(rd / 'history.csv', index=False)
    v3_json(rd / 'done.json', dict(best_validation_dice=best, fingerprint=fingerprint, epochs=V3['epochs'], updates=updates))
    del model, ema, opt, loader; gc.collect(); torch.cuda.empty_cache()