def v3_model_for_run(run):
    if run in ('proposed_v3', 'control_v3'):
        path = V3_CK / run / 'best.pt'
        model = HURefineV3(texture=run == 'proposed_v3').to(dev)
    else:
        path = RUN_CK / run / 'best.pt'; model = build_model(RUNS[run]).to(dev)
    if not path.exists(): raise FileNotFoundError(path)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['model'])
    return model.eval(), path

def v3_evaluate(run, frame, split):
    if not len(frame): return pd.DataFrame()
    model, checkpoint = v3_model_for_run(run)
    run_dir = V3_RES / run; run_dir.mkdir(exist_ok=True)
    out, manifest = run_dir / f'{split}.csv', run_dir / f'{split}_manifest.json'
    fingerprint = v3_digest(dict(checkpoint_sha256=v3_hash(checkpoint), code=v3_runtime_code_hash(),
        split=V3_SPLIT_HASH, cases=frame[['dataset','case_id']].astype(str).to_dict('records'),
        inference={k:V3[k] for k in ('patch','overlap','tta','inference_batch')}, min_lesion_vox=C.min_lesion_vox))
    wanted = set(zip(frame.dataset.astype(str), frame.case_id.astype(str)))
    if out.exists() and manifest.exists() and json.loads(manifest.read_text())['fingerprint'] == fingerprint:
        cached = pd.read_csv(out, dtype={'case_id':str, 'patient_id':str})
        if not cached[['dataset','case_id']].duplicated().any() and set(zip(cached.dataset, cached.case_id)) == wanted:
            del model; gc.collect(); torch.cuda.empty_cache(); return cached
    rows = []
    for r in tqdm(frame.itertuples(), total=len(frame), desc=f'{run}: {split}'):
        image, lab = load_case(r, mmap=False)
        rows.append(dict(run=run, split=split, dataset=r.dataset, case_id=str(r.case_id), patient_id=str(r.patient_id),
            positive=bool(r.positive), lowc=bool(r.lowc), bin=r.bin, dHU=r.dHU, tumor_ml=r.tumor_ml,
            **v3_metrics(v3_predict(model, image), lab)))
    result = pd.DataFrame(rows)
    tmp = out.with_suffix('.tmp.csv'); result.to_csv(tmp, index=False); os.replace(tmp, out)
    v3_json(manifest, dict(fingerprint=fingerprint, checkpoint_sha256=v3_hash(checkpoint), n=len(result),
        selection='development validation Dice, EMA for V3 runs', ROI_conditioned=True,
        detection='at least one overlapping voxel in predicted component >= minimum size; legacy definition'))
    del model; gc.collect(); torch.cuda.empty_cache()
    return result

def v3_pair(candidate, reference):
    keys = ['dataset','case_id','patient_id']
    merged = candidate.merge(reference, on=keys, suffixes=('_p','_b'), validate='one_to_one', how='outer', indicator=True)
    if not (merged['_merge'] == 'both').all(): raise ValueError('Incomplete paired case coverage')
    if not (merged.positive_p.astype(bool) == merged.positive_b.astype(bool)).all(): raise ValueError('Label metadata mismatch')
    return merged

def v3_paired_dice(candidate, reference, repeats=2000):
    from scipy.stats import wilcoxon
    pairs = v3_pair(candidate, reference); pairs = pairs[pairs.positive_p.astype(bool)].copy()
    pairs['difference'] = pairs.dice_tumor_p - pairs.dice_tumor_b
    if not np.isfinite(pairs.difference).all() or not len(pairs): raise ValueError('Missing positive-case Dice')
    clusters = pairs.groupby(['dataset','patient_id']).difference.agg(['sum','count']).to_numpy()
    rng = np.random.default_rng(V3['seed']); samples = []
    for _ in range(repeats):
        drawn = clusters[rng.integers(0, len(clusters), len(clusters))]
        samples.append(drawn[:,0].sum() / drawn[:,1].sum())
    low, high = np.percentile(samples,[2.5,97.5]); diff = pairs.difference.to_numpy()
    return dict(n_cases=len(pairs), n_patients=len(clusters), mean_delta=float(diff.mean()),
        delta_CI_low=float(low), delta_CI_high=float(high),
        wilcoxon_p=float(wilcoxon(diff).pvalue) if len(diff)>=5 and np.any(diff) else float('nan'))

def v3_bins(candidate, reference):
    from scipy.stats import wilcoxon
    pairs = v3_pair(candidate, reference); pairs = pairs[pairs.positive_p.astype(bool)]; rows=[]
    for name in BINS:
        group = pairs[pairs.bin_p == name]
        if not len(group): continue
        diff = group.dice_tumor_p - group.dice_tumor_b
        rows.append(dict(bin=name, n=len(group), dice_baseline=group.dice_tumor_b.mean(),
            dice_proposed=group.dice_tumor_p.mean(), delta=diff.mean(), wins=int((diff>0).sum()),
            losses=int((diff<0).sum()), wilcoxon_p=wilcoxon(diff).pvalue if len(diff)>=5 and (diff!=0).any() else np.nan))
    return pd.DataFrame(rows)

def v3_report(results, split):
    scores = {name:summarize(frame) for name,frame in results.items() if len(frame)}
    table = pd.DataFrame([dict(run=name, n=len(results[name]), **score) for name,score in scores.items()])
    table.to_csv(V3_RES / f'{split}_summary.csv', index=False)
    show_table(table, f'V3 · {split} · common inference settings · measured results', grad=['dice','auc'])
    proposal = results['proposed_v3']; reference = results['baseline']
    paired = pd.DataFrame([dict(reference=name, **v3_paired_dice(proposal, result))
                          for name,result in results.items() if name!='proposed_v3' and len(result)])
    paired.to_csv(V3_RES / f'{split}_paired_dice.csv', index=False)
    show_table(paired, f'V3 · {split} · paired Dice differences · patient bootstrap 95% CI')
    bins = v3_bins(proposal, reference)
    bins.to_csv(V3_RES / f'{split}_contrast_bins.csv', index=False)
    show_table(bins, f'V3 · {split} · contrast bins vs original U-Net', grad=['delta'], cmap='RdYlGn')
    sp, sb = scores['proposed_v3'], scores['baseline']; iso = bins[bins.bin=='iso']
    criteria = dict(dice_above_0_60=bool(sp['dice'] > V3['dice_target']),
        no_bin_significantly_worse=bool(not ((bins.delta<0)&(bins.wilcoxon_p<.05)).any()),
        iso_Dice_at_least_baseline=bool(len(iso) and iso.delta.iloc[0]>=0),
        overall_Dice_at_least_baseline=bool(sp['dice']>=sb['dice']),
        AUC_at_least_baseline=bool(np.isfinite(sp['auc']) and np.isfinite(sb['auc']) and sp['auc']>=sb['auc']))
    status = dict(split=split, criteria=criteria, all_criteria_met=all(criteria.values()),
        status='exploratory development validation' if split=='val' else 'held-out evaluation of frozen checkpoints',
        measured_dice=sp['dice'], target=V3['dice_target'],
        interpretation='The bin rule reproduces the earlier rule. Nonsignificance does not establish noninferiority. P values are exploratory after adaptive validation reuse.')
    v3_json(V3_RES / f'{split}_status.json', status)
    show_table(pd.DataFrame([dict(criterion=k, met=v) for k,v in criteria.items()]), f'V3 · {split} · target and earlier gate criteria')
    # The legacy gate.json is deliberately preserved, including its failed decisions.
    fig, axes = plt.subplots(1,2,figsize=(13,4))
    axes[0].bar(table.run, table.dice, color=[PAL['prop'] if r=='proposed_v3' else PAL['base'] for r in table.run])
    axes[0].axhline(V3['dice_target'], color='black', linestyle='--', label='target 0.60')
    axes[0].set_ylim(0,1); axes[0].set_ylabel('Mean positive-case tumor Dice'); axes[0].legend()
    axes[0].tick_params(axis='x',rotation=30)
    m=v3_pair(proposal,reference); m=m[m.positive_p.astype(bool)]
    axes[1].scatter(m.dice_tumor_b,m.dice_tumor_p,alpha=.7)
    axes[1].plot([0,1],[0,1],'k--'); axes[1].set(xlabel='Original U-Net Dice',ylabel='V3 Dice',xlim=(0,1),ylim=(0,1))
    fig.suptitle(f'V3 {split}: measured predictions, common inference protocol')
    fig.tight_layout(); fig.savefig(V3_RES / f'{split}_dice.png',dpi=160); plt.show(); plt.close(fig)
    return status