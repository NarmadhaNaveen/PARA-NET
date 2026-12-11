# ═════════════ STAGE H · EVALUATION (resumable every 10 cases) ═════════════
ORDER = [(PRIMARY['cohort'], PRIMARY['source'])] + [(c, s) for c in COHORTS for s in cohort_sources(c) if (c, s) != (PRIMARY['cohort'], PRIMARY['source'])]
EV = {}
for c, s in ORDER:
    keep = set(zip(COHORTS[c].dataset.astype(str), COHORTS[c].case_id.astype(str)))
    for k in ALL_KEYS:
        e = run_eval(k, c, s, EVAL_FRAME.get(c, COHORTS[c]))      # MSD: cached full-cohort predictions, restricted to the leakage-free cases
        EV[(k, c, s)] = e[[x in keep for x in zip(e.dataset.astype(str), e.case_id.astype(str))]].reset_index(drop=True)
stage_mark('eval')
ftable(pd.DataFrame([dict(cohort=CLAB[c], source=SLAB[s], model=fname(fam_of(k)), key=k, mean_dice=summarize(EV[(k, c, s)])['dice'])
                     for (k, c, s) in EV]), 'Stage H · Evaluations complete (per model run)', 'eval_runs', grad=['mean_dice'])
show_stages()