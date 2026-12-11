# ═════════════ STAGE G · ANALYSIS PROTOCOL ═════════════
PRIMARY = dict(cohort='confirm', source='auto' if CFG['auto_roi'] else 'gt')
ALL_KEYS = [k for f in FAMILIES for k in model_keys(f)]
for k in ALL_KEYS:
    if not ckpt_of(k).exists(): raise FileNotFoundError(f'{k}: checkpoint missing; finish training first')
PROTOCOL = dict(run=CFG["run_id"], eval_code=EVAL_CODE, checkpoints={k: file_hash(k) for k in ALL_KEYS},
    seeds={f: list(fam_seeds(f)) for f in FAMILIES},
    comparator_set=("PARA-Net, its matched ablation, nnU-Net v2 and the published architectures. The original analysis protocol also included "
                    "earlier in-house designs; those comparisons are reported separately and are not part of this analysis or its Holm groups."),
    nnu_extra_seeds=dict(models=[f for f in CFG['nnu_seed_models'] if f in FAMILIES], seeds=list(CFG['nnu_seeds']),
                         rule="seed 1 = original run (nnU-Net v2: all three runs new at the raised budget); other seeds: identical trainer, plans, schedule and split with a fixed random seed; "
                              "the RA reference always comes from the 100-epoch reference nnU-Net run",
                         added_after_first_paranet_results=True) if len(CFG['nnu_seeds']) > 1 else None,
    nnunet_epochs=dict(comparator=CFG["nnunet_cmp_epochs"], ra_reference=CFG["nnunet_epochs"],
                       comparator_budget_raised_after_first_paranet_results=CFG['nnunet_cmp_epochs'] != CFG['nnunet_epochs']) if CFG['nnunet'] else None,
    proposed=PROPOSED, comparators=COMPARATORS,
    hypotheses=[f'H{i + 1} ({ROLE[c]}): {PSHORT} Dice vs {fname(c)}' for i, c in enumerate(COMPARATORS)],
    nnu_ra=dict(dataset=RA_NAME, ablation_dataset=ANAT_NAME, plans=RESENC_PLANS, planner=CFG['resenc_planner'], trainer=SCHED_TR, epochs=CFG['mx_epochs'],
                proposed_backbone=dict(network=f"MedNeXt-{CFG['mx_variant']} (MONAI)", kernel=CFG['mx_kernel'], trainer=MX_TR,
                                       optimiser=f"AdamW lr {CFG['mx_lr']} poly", ablation=ABLATION),
                init="from scratch", ra=dict(code=RA_CODE, clip=CFG['ra_clip'], min_sd=CFG['ra_min_sd'], min_vox=CFG['ra_min_vox'],
                reference_training='annotated parenchyma', reference_inference=f"nnU-Net 501 predicted pancreas (original {CFG['nnunet_epochs']}-epoch run, two-pass)",
                reference_checkpoint=file_hash(RA_REF)),
                designed_after_earlier_analyses_of_the_panorama_and_msd_cohorts=True, class_merge='sum: bg+vein+artery · pancreas+duct+CBD · tumor'),
    published_baselines=dict(archs=list(CFG['extra_baselines']), seeds=list(CFG['extra_seeds']),
                             recipe='identical to the U-Net baseline (shared engine train_run)'),
    primary=dict(**PRIMARY, endpoint='positive-case mean tumor Dice, per-case Dice averaged over seeds; out-of-ROI tumor counted as false negative',
                 test='two-sided paired patient-cluster sign-flip permutation test',
                 correction="Holm within each comparator group (matched ablation · nnU-Net · published architectures)",
                 superiority='mean Δ > 0, patient-bootstrap 95% CI lower bound > 0, Holm P < alpha'),
    secondary='reference ROI; internal-test and MSD cohorts; sensitivity, contrast bins (descriptive)',
    independent=dict(cohort='indep', source='auto', pdac='CPTAC-PDA baseline CT with radiologist tumour segmentation (RTSTRUCT)',
                     controls='CPTAC-CCRCC baseline CT, patients without any pancreatic lesion',
                     selection='per patient: earliest annotated pre-dose CT series; every case with readable CT and annotation',
                     endpoints='tumor Dice (automatic ROI) and patient-level AUROC; same tests, superiority rule and Holm groups as the primary analysis',
                     timing='added and specified before any result on these patients; never used for design or tuning') if CFG['indep'] else None,
    msd_overlap=dict(rule='MSD cases whose PANORAMA copy (identical image size and spacing) was in the training or validation split are excluded',
                     removed=MSD_OVERLAP['removed'], kept=MSD_OVERLAP['kept']),
    detection=dict(task='patient-level PDAC detection in cohorts with tumor-free controls (secondary endpoint, added after the Dice results)',
                   score='peak 3×3×3-smoothed tumor probability, averaged over seeds; failed localization scores 0',
                   metrics='AUROC (DeLong 95% CI), average precision, sensitivity at 90% and 95% specificity',
                   test='two-sided paired DeLong test', correction='Holm within each comparator group, cohort and ROI source'),
    alpha=CFG['alpha'], bootstraps=CFG['boots'], permutations=CFG['perms'],
    cohorts={c: v3_digest(f[['dataset', 'case_id', 'patient_id']].astype(str).sort_values(['dataset', 'case_id']).to_dict('records'))
             for c, f in COHORTS.items()},
    auto_roi=dict(tool='TotalSegmentator', roi_subset='pancreas', fast=CFG['ts_fast'], margin_mm=C.roi_margin_mm,
                  fallback=(f"full model 1.5 mm pancreas → {' + '.join(ROI_NEIGHBOURS)} (added after the first evaluation; all models alike)"
                            if CFG['auto_roi_fallback'] else None)) if CFG['auto_roi'] else None)
# OUT/"protocol.json" is the original analysis protocol (with the earlier in-house designs); this restatement never overwrites it
ORIG_PROTO = dict(file="protocol.json", sha256="d079e73aff4e07ad0ed3621e859d56918e18a82cd02abc792985961141eafecb")
PROTO_FILE = OUT / "protocol_main.json"
PROTO_SHA = v3_digest(json.loads(json.dumps(PROTOCOL, default=str)))
_old = json.loads(PROTO_FILE.read_text()) if PROTO_FILE.exists() else {}
_when = _old["written_utc"] if _old.get("sha256") == PROTO_SHA else time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())   # keeps the first-written time
v3_json(PROTO_FILE, dict(protocol=PROTOCOL, written_utc=_when, sha256=PROTO_SHA, restated_from=ORIG_PROTO,
                         restatement=("original protocol without the earlier in-house designs, written after the main results; settings, cohorts, checkpoints "
                                      "and tests unchanged, Holm groups without the earlier designs")))
_orig = json.loads((OUT / ORIG_PROTO["file"]).read_text()).get("sha256") if (OUT / ORIG_PROTO["file"]).exists() else None
if _orig != ORIG_PROTO["sha256"]:
    print(f"⚠ {ORIG_PROTO['file']} is not the original protocol (sha {str(_orig)[:8]}, expected {ORIG_PROTO['sha256'][:8]}): restore it from Drive Trash or the file's "
          "Manage versions, or rerun SignNet_PDAC_V9.ipynb up to Stage G, which rewrites it with the same sha")
stage_mark('protocol')
print('Protocol written ·', PROTO_FILE.name, '· sha256', PROTO_SHA)
ftable(pd.DataFrame([dict(item=k, value=str(v)[:150]) for k, v in PROTOCOL.items() if k != 'checkpoints']), 'Stage G · Analysis protocol', 'protocol')
show_stages()