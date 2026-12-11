# ═════════════ STAGE I · STATISTICS ═════════════
def perm_p(cand, ref):
    pairs = v3_pair(cand, ref); pairs = pairs[pairs.positive_p.astype(bool)].copy()
    sums = (pairs.dice_tumor_p - pairs.dice_tumor_b).groupby([pairs.dataset, pairs.patient_id]).sum().to_numpy()
    if len(sums) < 2: return float('nan')
    if np.all(sums == 0): return 1.0
    return float(permutation_test((sums,), np.sum, permutation_type='samples', vectorized=True, alternative='two-sided',
                                  n_resamples=CFG['perms'], batch=512, random_state=V3['seed']).pvalue)
def boot_dice_ci(pred):
    pos = pred[pred.positive.astype(bool)]; cl = pos.groupby(['dataset', 'patient_id']).dice_tumor.agg(['sum', 'count']).to_numpy()
    i = np.random.default_rng(V3['seed']).integers(0, len(cl), (CFG['boots'], len(cl)))
    return tuple(np.percentile(cl[i, 0].sum(1) / cl[i, 1].sum(1), [2.5, 97.5]))
def holm(p):
    p = np.where(np.isfinite(p), p, 1.0); o = np.argsort(p); a = np.empty(len(p))
    a[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o])); return a

SF = {k: TAB / f'{k}.csv' for k in ('summary', 'seed_summary', 'comparisons', 'bins')}
if stage_state().get('stats') == PROTO_SHA and all(p.exists() for p in SF.values()):
    SUMM, SEEDS_T, COMP, BINS_T = (pd.read_csv(SF[k]) for k in ('summary', 'seed_summary', 'comparisons', 'bins'))
    print('statistics loaded from Drive (protocol unchanged)')
else:
    summ, seeds_t, comp, bins = [], [], [], []
    for c, s in ORDER:
        FF = {f: family_frame(f, c, s, EV) for f in FAMILIES}
        for f in FAMILIES:
            per = [summarize(EV[(k, c, s)]) for k in model_keys(f)]
            for k, x in zip(model_keys(f), per): seeds_t.append(dict(cohort=c, source=s, family=f, key=k, **x))
            lo, hi = boot_dice_ci(FF[f])
            summ.append(dict(cohort=c, source=s, family=f, model=fname(f), n_tumor=int(FF[f].positive.sum()), dice=FF[f][FF[f].positive].dice_tumor.mean(),
                             dice_lo=lo, dice_hi=hi, dice_seed_sd=np.std([x['dice'] for x in per], ddof=1) if len(per) > 1 else np.nan,
                             sens=np.mean([x['sens'] for x in per]), lowc_sens=np.nanmean([x['lowc_sens'] for x in per]),
                             # AUROC of the seed-averaged score: the same quantity as the detection table and its DeLong tests
                             auc=roc_auc_score(FF[f].positive.astype(bool), FF[f].score) if FF[f].positive.astype(bool).nunique() == 2 else np.nan))
        block = []
        for ref in COMPARATORS:
            d = v3_paired_dice(FF[PROPOSED], FF[ref], repeats=CFG['boots'])
            block.append(dict(cohort=c, source=s, comparator=ref, model=fname(ref), primary=(c, s) == (PRIMARY['cohort'], PRIMARY['source']),
                              dice_prop=FF[PROPOSED][FF[PROPOSED].positive].dice_tumor.mean(), dice_comparator=FF[ref][FF[ref].positive].dice_tumor.mean(),
                              **d, permutation_p=perm_p(FF[PROPOSED], FF[ref])))
            b = v3_bins(FF[PROPOSED], FF[ref]).rename(columns={'dice_baseline': 'dice_comparator', 'dice_proposed': 'dice_prop'})
            b.insert(0, 'comparator', ref); b.insert(0, 'source', s); b.insert(0, 'cohort', c); bins.append(b)
        bdf = pd.DataFrame(block); bdf['role'] = bdf.comparator.map(ROLE); bdf['p_holm'] = np.nan
        for idx in bdf.groupby('role').groups.values():   # Holm within each comparator group, cohort and ROI source
            bdf.loc[idx, 'p_holm'] = holm(bdf.loc[idx, 'permutation_p'].to_numpy())
        bdf['significant'] = (bdf.mean_delta > 0) & (bdf.delta_CI_low > 0) & (bdf.p_holm < CFG['alpha'])
        bdf['comparator_better'] = (bdf.mean_delta < 0) & (bdf.delta_CI_high < 0) & (bdf.p_holm < CFG['alpha'])
        comp.append(bdf)
    SUMM, SEEDS_T, COMP, BINS_T = pd.DataFrame(summ), pd.DataFrame(seeds_t), pd.concat(comp, ignore_index=True), pd.concat(bins, ignore_index=True)
    for k, t in [('summary', SUMM), ('seed_summary', SEEDS_T), ('comparisons', COMP), ('bins', BINS_T)]: t.to_csv(SF[k], index=False)
    stage_mark('stats', PROTO_SHA)
for col in ('significant', 'comparator_better', 'primary'): COMP[col] = COMP[col].astype(str).str.lower().eq('true')
def verdict(r):
    return f'{PSHORT} better' if r.significant else f'{r.model} better' if r.comparator_better else 'no significant difference'

pc = COMP[COMP.primary]
ftable(pd.DataFrame([{'Hypothesis': f'H{i + 1}', 'Group': ROLE_LAB[r.role], f'{PSHORT} vs': r.model, f'Dice {PSHORT}': f'{r.dice_prop:.4f}',
                      'Dice comparator': f'{r.dice_comparator:.4f}', 'Δ Dice [95% CI]': ci(r.mean_delta, r.delta_CI_low, r.delta_CI_high, 4),
                      'P (Holm)': fmt_p(r.p_holm), 'Result': verdict(r)} for i, r in enumerate(pc.itertuples())]),
       f"PRIMARY · {CLAB[PRIMARY['cohort']]} · {SLAB[PRIMARY['source']]} · H1–H{len(pc)}", 'primary')
ftable(SUMM.assign(cohort=SUMM.cohort.map(CLAB), source=SUMM.source.map(SLAB)).drop(columns='family'),
       'All cohorts · seed-averaged performance (95% patient-bootstrap CI; AUC of the seed-averaged score)', 'performance', grad=['dice'])
ftable(COMP[~COMP.primary].drop(columns=['wilcoxon_p', 'primary']), 'Secondary comparisons (Holm within each comparator group, cohort and ROI source)', 'secondary', digits=5)
for role in ROLE_LAB:
    g = pc[pc.role == role]
    if len(g): print(f'{ROLE_LAB[role]}:', ' · '.join(f'{r.model}: {verdict(r)}' for r in g.itertuples()))

# ── Patient-level PDAC detection (secondary endpoint): cohorts with tumor-free controls ──
from sklearn.metrics import average_precision_score
from scipy.stats import norm
def _midrank(x):
    o = np.argsort(x, kind='mergesort'); z = x[o]; n = len(x); t = np.empty(n); i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]: j += 1
        t[i:j] = .5 * (i + j - 1) + 1; i = j
    r = np.empty(n); r[o] = t; return r
def delong(y, a, b):
    # Paired DeLong (fast algorithm of Sun & Xu 2014): both AUCs, their variances and covariance.
    X = np.vstack([a, b]).astype(float); P_, N_ = X[:, y], X[:, ~y]; m, n = P_.shape[1], N_.shape[1]
    tx = np.array([_midrank(v) for v in P_]); ty = np.array([_midrank(v) for v in N_]); tz = np.array([_midrank(v) for v in np.hstack([P_, N_])])
    auc = tz[:, :m].sum(1) / (m * n) - (m + 1) / (2 * n)
    S_ = np.cov((tz[:, :m] - tx) / n) / m + np.cov(1 - (tz[:, m:] - ty) / m) / n
    return auc[0], auc[1], S_[0, 0], S_[1, 1], S_[0, 1]
def sens_at_spec(y, s, spec):
    neg = np.sort(s[~y]); thr = neg[min(len(neg) - 1, max(0, int(np.ceil(spec * len(neg))) - 1))]
    return float((s[y] > thr).mean())

DET_BLOCKS = [(c, s) for c, s in ORDER if (~COHORTS[c].positive.astype(bool)).any()]
det, dcomp = [], []
for c, s in DET_BLOCKS:
    FF = {f: family_frame(f, c, s, EV) for f in FAMILIES}
    ix = pd.MultiIndex.from_frame(FF[PROPOSED][['dataset', 'case_id']].astype(str))
    y = FF[PROPOSED].positive.astype(bool).to_numpy()
    SC = {f: FF[f].assign(dataset=FF[f].dataset.astype(str), case_id=FF[f].case_id.astype(str)).set_index(['dataset', 'case_id'])
               .score.reindex(ix).fillna(0).to_numpy(float) for f in FAMILIES}
    for f in FAMILIES:
        a_, _, va, _, _ = delong(y, SC[f], SC[f]); h = 1.96 * np.sqrt(max(va, 0))
        det.append(dict(cohort=c, source=s, family=f, model=fname(f), n_pdac=int(y.sum()), n_control=int((~y).sum()),
                        auc=a_, auc_lo=max(0, a_ - h), auc_hi=min(1, a_ + h), ap=average_precision_score(y, SC[f]),
                        sens_at_spec90=sens_at_spec(y, SC[f], .90), sens_at_spec95=sens_at_spec(y, SC[f], .95)))
    blk = []
    for ref in COMPARATORS:
        a_, b_, va, vb, cv = delong(y, SC[PROPOSED], SC[ref]); se = np.sqrt(max(va + vb - 2 * cv, 0)); d_ = a_ - b_
        blk.append(dict(cohort=c, source=s, comparator=ref, model=fname(ref), role=ROLE[ref], auc_prop=a_, auc_comparator=b_,
                        delta_auc=d_, delta_lo=d_ - 1.96 * se, delta_hi=d_ + 1.96 * se,
                        delong_p=float(2 * norm.sf(abs(d_) / se)) if se > 0 else 1.0))
    bd = pd.DataFrame(blk); bd['p_holm'] = np.nan
    for g_ in bd.groupby('role').groups.values(): bd.loc[g_, 'p_holm'] = holm(bd.loc[g_, 'delong_p'].to_numpy())
    bd['significant'] = (bd.delta_auc > 0) & (bd.delta_lo > 0) & (bd.p_holm < CFG['alpha'])
    bd['comparator_better'] = (bd.delta_auc < 0) & (bd.delta_hi < 0) & (bd.p_holm < CFG['alpha'])
    dcomp.append(bd)
DET = pd.DataFrame(det); DCOMP = pd.concat(dcomp, ignore_index=True) if dcomp else pd.DataFrame()
DET.to_csv(TAB / 'detection.csv', index=False); DCOMP.to_csv(TAB / 'detection_comparisons.csv', index=False)
if len(DET):
    ftable(DET.assign(cohort=DET.cohort.map(CLAB), source=DET.source.map(SLAB)).drop(columns='family'),
           'Detection · patient-level PDAC vs control (seed-averaged score; AUROC with DeLong 95% CI)', 'detection_summary', grad=['auc'])
    ftable(DCOMP.assign(cohort=DCOMP.cohort.map(CLAB), source=DCOMP.source.map(SLAB)).drop(columns=['comparator']),
           f'Detection · {PSHORT} vs every comparator (paired DeLong, Holm within comparator group)', 'detection_tests', digits=4)
    for (c, s), g in DCOMP.groupby(['cohort', 'source'], sort=False):
        print(f'{CLAB[c]} · {SLAB[s]}:', ' · '.join(f"{r.model}: {verdict(r).replace('no significant difference', 'n.s.')}" for r in g.itertuples()))
show_stages()