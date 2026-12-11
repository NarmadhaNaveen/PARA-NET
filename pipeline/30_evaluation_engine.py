# ═════════════ EVALUATION ENGINE (one engine for every model, cohort and ROI source; results cached on Drive) ═════════════
def load_src(r, cohort, source):
    if source == 'gt':
        if cohort in ('val', 'test', 'external'): img, lab = load_case(r, mmap=False); return img, lab, 0.0, True
        with np.load(PROC_C / f'{r.case_id}.npz') as z: return z['img'], z['lab'], 0.0, True
    f = AUTO / cohort / f'{r.case_id}.npz'; info = json.loads(f.with_suffix('.json').read_text())
    if not info.get('found'): return None, None, float(info.get('outside_vox') or r.tumor_ml / VML), False
    with np.load(f) as z: return z['img'], z['lab'], float(info['outside_vox']), True

def roi_metrics(prob, lab, outside_vox):
    m = v3_metrics(prob, lab)
    if outside_vox > 0:
        pred = prob.argmax(0).numpy() == 2; gt = np.asarray(lab) == 2
        m['dice_tumor'] = 2 * int((pred & gt).sum()) / (int(pred.sum()) + int(gt.sum()) + outside_vox)
        if not gt.any(): m['detected'] = False
    return m

def failed_metrics(positive):
    return dict(score=0.0, dice_tumor=0.0 if positive else float('nan'), dice_panc=float('nan'),
                detected=False if positive else float('nan'), n_fp=0, pred_vox=0)

def load_torch(key):
    f = fam_of(key)
    net = {"unet": lambda: build_model(RUNS["baseline"]),
           **{b: (lambda b=b: build_model(RUNS[b])) for b in CFG['extra_baselines']}}[f]().to(dev)
    net.load_state_dict(torch.load(ckpt_of(key), map_location='cpu', weights_only=False)['model']); return net.eval()

def torch_stream(key, rows, cohort, source):
    model = load_torch(key)
    try:
        for r in rows:
            img, lab, outside, ok = load_src(r, cohort, source)
            yield r, (v3_predict(model, img) if ok else None), lab, outside
    finally:
        del model; gc.collect(); torch.cuda.empty_cache()

def merge_classes(prob):
    # 7-class anatomy output → background / pancreas / tumor by summing probabilities (duct and CBD are pancreas, vessels are background).
    return torch.stack([prob[0] + prob[5] + prob[6], prob[1] + prob[3] + prob[4], prob[2]])

def nnu_predict(key, ind, outd, probs=True):
    m = NNU_MODELS[fam_of(key)]
    sh(['nnUNetv2_predict', '-i', ind, '-o', outd, '-d', m['id'], '-c', '3d_fullres', '-f', 0, '-tr', nnu_tr(key), '-p', nnu_plans(key)]
       + (['--save_probabilities'] if probs else []) + ['-npp', 1, '-nps', 1] + ([] if CFG['nnunet_tta'] else ['--disable_tta']))

RA_LAST = {}   # case_id → (RA map, parenchyma reference mask, reference info) when keep_ra=True (Figure 8)
def nnunet_stream(rows, cohort, source, key='nnunet', chunk=40, keep_ra=False):
    m = NNU_MODELS[fam_of(key)]; ind, outd, refd = TMP / 'nnu_in', TMP / 'nnu_out', TMP / 'nnu_ref'
    for k in range(0, len(rows), chunk):
        for p in (ind, outd, refd): shutil.rmtree(p, ignore_errors=True); p.mkdir(parents=True)
        ready = []
        for r in rows[k:k + chunk]:
            img, lab, outside, ok = load_src(r, cohort, source)
            if not ok: yield r, None, None, outside; continue
            write_nii(img, ind / f'{r.case_id}_0000.nii.gz'); ready.append((r, lab, outside, img if m.get('ra') else None))
        if not ready: continue
        if m.get('ra'):
            # pass 1: nnU-Net 501 segments the pancreas; its parenchyma gives this patient's reference for the RA channel.
            # Cached per cohort and ROI source for this session, so every RA model and every seed uses the identical reference (RA_REF: the original nnU-Net run).
            refc = TMP / 'nnu_refc' / f'{cohort}_{source}'; refc.mkdir(parents=True, exist_ok=True)
            need = [x[0] for x in ready if not (refc / f'{x[0].case_id}.nii.gz').exists()]
            if need:
                for r in need: shutil.copy(ind / f'{r.case_id}_0000.nii.gz', refd / f'{r.case_id}_0000.nii.gz')
                nnu_predict(RA_REF, refd, refc, probs=False)
            for r, lab, outside, img in ready:
                ref = sitk.GetArrayFromImage(sitk.ReadImage(str(refc / f'{r.case_id}.nii.gz'))) == 1
                ra, info = ra_map(img, ref); write_nii_f(ra, ind / f'{r.case_id}_0001.nii.gz')
                if keep_ra: RA_LAST[str(r.case_id)] = (ra, ref, info)
        nnu_predict(key, ind, outd)
        for r, lab, outside, _ in ready:
            with np.load(outd / f'{r.case_id}.npz') as z: prob = torch.from_numpy(z['probabilities'].astype(np.float32))
            if m['merge']: prob = merge_classes(prob)
            if tuple(prob.shape[1:]) != tuple(np.asarray(lab).shape): raise RuntimeError(f'nnU-Net output shape mismatch: {r.case_id}')
            yield r, prob, lab, outside

def run_eval(key, cohort, source, frame, every=10):
    d = EVC / key; d.mkdir(parents=True, exist_ok=True)
    out, man = d / f'{cohort}_{source}.csv', d / f'{cohort}_{source}.json'
    fp = v3_digest(dict(model=file_hash(key), code=EVAL_CODE, source=source, min_lesion_vox=C.min_lesion_vox,
                        cases=frame[['dataset', 'case_id']].astype(str).to_dict('records'),
                        inference={k: V3[k] for k in ('patch', 'overlap', 'tta', 'inference_batch')},
                        nnunet_tta=CFG['nnunet_tta'] if is_nnu(key) else None,
                        **({'merge': 'sum-v1'} if NNU_MODELS.get(fam_of(key), {}).get('merge') else {}),
                        **({'ra': dict(code=RA_CODE, reference_model=file_hash(RA_REF), clip=CFG['ra_clip'], min_sd=CFG['ra_min_sd'],
                                       min_vox=CFG['ra_min_vox'])} if NNU_MODELS.get(fam_of(key), {}).get('ra') else {})))
    wanted = list(zip(frame.dataset.astype(str), frame.case_id.astype(str)))
    if out.exists() and man.exists() and json.loads(man.read_text())['fingerprint'] == fp:
        return pd.read_csv(out, dtype={'case_id': str, 'patient_id': str})
    part, pman = d / f'{cohort}_{source}.partial.csv', d / f'{cohort}_{source}.partial.json'
    if part.exists() and (not pman.exists() or json.loads(pman.read_text()).get('fingerprint') != fp): part.unlink()
    v3_json(pman, dict(fingerprint=fp))
    seen = set()
    if part.exists():
        prev = pd.read_csv(part, dtype={'case_id': str, 'patient_id': str}); seen = set(zip(prev.dataset.astype(str), prev.case_id.astype(str)))
    rows = [r for r, k in zip(frame.itertuples(), wanted) if k not in seen]
    if rows:
        stream = nnunet_stream(rows, cohort, source, key) if is_nnu(key) else torch_stream(key, rows, cohort, source)
        buf = []
        def flush(b):
            if b: pd.DataFrame(b).to_csv(part, mode='a', header=not part.exists(), index=False)
        for r, prob, lab, outside in tqdm(stream, total=len(rows), desc=f'{key} · {cohort} · {source} · {len(seen)} cached'):
            m = failed_metrics(bool(r.positive)) if prob is None else roi_metrics(prob, lab, outside)
            buf.append(dict(key=key, family=fam_of(key), cohort=cohort, source=source, dataset=r.dataset, case_id=str(r.case_id),
                            patient_id=str(r.patient_id), positive=bool(r.positive), lowc=bool(r.lowc), bin=r.bin, dHU=r.dHU,
                            tumor_ml=r.tumor_ml, outside_vox=float(outside), **m))
            if len(buf) >= every: flush(buf); buf = []
        flush(buf)
    done_rows = pd.read_csv(part, dtype={'case_id': str, 'patient_id': str})
    cols = list(done_rows.columns); done_rows = done_rows.drop_duplicates(['dataset', 'case_id'], keep='last')
    result = pd.DataFrame(wanted, columns=['dataset', 'case_id']).merge(done_rows, on=['dataset', 'case_id'], how='left', validate='one_to_one')[cols]
    if result['key'].isna().any(): raise RuntimeError(f'{key} · {cohort} · {source}: incomplete, rerun this cell')
    tmp = out.with_suffix('.tmp.csv'); result.to_csv(tmp, index=False); os.replace(tmp, out)
    v3_json(man, dict(fingerprint=fp, n=len(result))); part.unlink(missing_ok=True); pman.unlink(missing_ok=True)
    return pd.read_csv(out, dtype={'case_id': str, 'patient_id': str})

def family_frame(fam, cohort, source, evals):
    # Per-case Dice averaged over seeds (every family with several runs); detection = majority of seeds.
    allf = pd.concat([evals[(k, cohort, source)] for k in model_keys(fam)])
    g = allf.groupby(['dataset', 'case_id', 'patient_id'], sort=False)
    out = g.agg(positive=('positive', 'first'), lowc=('lowc', 'first'), bin=('bin', 'first'), dHU=('dHU', 'first'),
                tumor_ml=('tumor_ml', 'first'), dice_tumor=('dice_tumor', 'mean'), score=('score', 'mean'),
                pred_vox=('pred_vox', 'mean')).reset_index()
    det = g.detected.apply(lambda s: tob(s).mean()).reset_index(drop=True)
    out['detected'] = np.where(out.positive.astype(bool), det >= .5, np.nan)
    return out
print('evaluation engine ready')