# ═════════════ STAGE K · REPORT ═════════════
pc = COMP[COMP.primary]; P = json.loads(PROTO_FILE.read_text()); RL = json.loads(RETRY_LOG.read_text()) if RETRY_LOG.exists() else dict(n=0)
FL = json.loads(FB_LOG.read_text()) if FB_LOG.exists() else dict(n=0)
lines = [f"# Report · {PSHORT}: MedNeXt in the nnU-Net pipeline with anatomy classes and a parenchyma-relative attenuation channel for PDAC segmentation", "",
         f"Analysis protocol `{PROTO_FILE.name}` · sha256 `{P['sha256']}` · restated on {P['written_utc'][:10]} from the original protocol `{P['restated_from']['file']}` "
         f"(sha256 `{P['restated_from']['sha256'][:16]}…`, which also included the earlier in-house designs) · not pre-registered",
         f"Models: " + ', '.join(fname(f) for f in FAMILIES), '',
         f"## Primary analysis · {CLAB[PRIMARY['cohort']]} · {SLAB[PRIMARY['source']]}"]
for i, r in enumerate(pc.itertuples()):
    lines.append(f"- H{i + 1} [{ROLE_LAB[r.role]}] {PSHORT} vs {r.model}: Δ Dice {ci(r.mean_delta, r.delta_CI_low, r.delta_CI_high, 4)}, "
                 f"P(Holm) {fmt_p(r.p_holm)} — " + (f'**{verdict(r)}**' if r.significant else verdict(r)))

if 'indep' in COHORTS:
    IC = json.loads((OUT / 'indep_cohort.json').read_text())
    ic = COMP[(COMP.cohort == 'indep') & (COMP.source == 'auto')]
    sI = SUMM[(SUMM.cohort == 'indep') & (SUMM.source == 'auto')].set_index('family')
    lines += ['', f"## Independent validation · {CLAB['indep']} · automatic ROI ({IC['n_pdac']} PDAC / {IC['n_control']} controls; never used in development)",
              f"- {PSHORT}: Dice {ci(sI.loc[PROPOSED].dice, sI.loc[PROPOSED].dice_lo, sI.loc[PROPOSED].dice_hi)} · best Dice: {fname(sI.dice.idxmax())} ({sI.dice.max():.3f}) · detection results in the detection section"]
    for r in ic.itertuples():
        lines.append(f"- Dice vs {r.model} [{ROLE_LAB[r.role]}]: Δ {ci(r.mean_delta, r.delta_CI_low, r.delta_CI_high, 4)}, P(Holm) {fmt_p(r.p_holm)} — "
                     + (f'**{verdict(r)}**' if r.significant else verdict(r)))

def key_section(ref, title, what):
    nb = COMP[COMP.comparator == ref]
    out = ['', f'## {title} in every cohort and ROI source']
    for r in nb.itertuples():
        out.append(f"- {CLAB[r.cohort]} · {SLAB[r.source]}: Δ Dice {ci(r.mean_delta, r.delta_CI_low, r.delta_CI_high, 4)}, P(Holm) {fmt_p(r.p_holm)} — {verdict(r)}")
    if not len(nb): return out
    if nb.significant.all(): s_ = f'{PSHORT} was significantly better than {what} in every cohort and ROI source.'
    elif nb.comparator_better.any():
        s_ = (f'{fname(ref)} was significantly better than {PSHORT} in: ' + '; '.join(f'{CLAB[r.cohort]} · {SLAB[r.source]}' for r in nb[nb.comparator_better].itertuples())
              + ('. Elsewhere ' + PSHORT + ' was significantly better in: ' + '; '.join(f'{CLAB[r.cohort]} · {SLAB[r.source]}' for r in nb[nb.significant].itertuples())
                 if nb.significant.any() else '') + '. Report this alongside any favourable result.')
    elif nb.significant.any():
        s_ = (f'{PSHORT} was significantly better than {what} in: ' + '; '.join(f'{CLAB[r.cohort]} · {SLAB[r.source]}' for r in nb[nb.significant].itertuples())
              + '; elsewhere the difference was not significant.')
    else: s_ = f'{PSHORT} and {what} did not differ significantly in any cohort (not a formal equivalence test).'
    return out + ['- **Summary:** ' + s_]
lines += key_section(ABLATION, f'{PSHORT} vs its matched ablation (identical model without the RA channel)', 'the matched ablation')
lines += key_section('nnunet', f'{PSHORT} vs standard nnU-Net v2', 'standard nnU-Net')

if len(DET):
    lines += ['', '## Patient-level PDAC detection (secondary endpoint; paired DeLong, Holm within comparator group)']
    for c, s in DET_BLOCKS:
        r = DET[(DET.cohort == c) & (DET.source == s) & (DET.family == PROPOSED)].iloc[0]
        g = DCOMP[(DCOMP.cohort == c) & (DCOMP.source == s)]
        best = DET[(DET.cohort == c) & (DET.source == s)].sort_values('auc', ascending=False).iloc[0]
        lines.append(f"- {CLAB[c]} · {SLAB[s]} ({r.n_pdac} PDAC / {r.n_control} controls): {PSHORT} AUROC {ci(r.auc, r.auc_lo, r.auc_hi)}, AP {r.ap:.3f}, "
                     f"sensitivity {r.sens_at_spec90:.3f} at 90% and {r.sens_at_spec95:.3f} at 95% specificity · highest AUROC: {best.model} ({best.auc:.3f})")
        sig, worse = g[g.significant], g[g.comparator_better]
        lines.append(f"  - {PSHORT} significantly better than: " + (', '.join(f'{x.model} (Δ {x.delta_auc:+.3f}, P {fmt_p(x.p_holm)})' for x in sig.itertuples()) or 'none')
                     + (' · significantly worse than: ' + ', '.join(f'{x.model} (Δ {x.delta_auc:+.3f}, P {fmt_p(x.p_holm)})' for x in worse.itertuples()) if len(worse) else ''))

lines += ['', '## Performance (seed-averaged where applicable, 95% patient-bootstrap CI)']
for r in SUMM.itertuples():
    sd_ = f' (seed SD {r.dice_seed_sd:.3f})' if np.isfinite(r.dice_seed_sd) else ''
    lines.append(f'- {CLAB[r.cohort]} · {SLAB[r.source]} · {r.model}: Dice {ci(r.dice, r.dice_lo, r.dice_hi)}{sd_}, sensitivity {r.sens:.3f}'
                 + (f', low-contrast sensitivity {r.lowc_sens:.3f}' if np.isfinite(r.lowc_sens) else '') + (f', AUC {r.auc:.3f}' if np.isfinite(r.auc) else ''))
lines += ['', '## Required statements',
          f'- **Cohorts and design timing.** {PSHORT} was designed after earlier analyses (with earlier in-house designs) of the PANORAMA confirmation, internal-test and MSD patients, '
          'so results on those cohorts are development results. The confirmation patients never entered training or checkpoint selection. '
          + ('The CPTAC cohort was added with its protocol fixed before any of its results and was never used for design or tuning; it is the independent test. ' if 'indep' in COHORTS else '')
          + 'The analysis was not pre-registered.',
          f"- **External (MSD) cohort.** MSD Task07 labels resected pancreatic masses (PDAC, intraductal papillary mucinous neoplasms, neuroendocrine tumours), so it validates "
          f"pancreatic mass segmentation, not PDAC specifically. The PANORAMA public set contains {MSD_OVERLAP['in_panorama']} MSD cases (matched by identical image size, spacing and origin); the "
          f"{MSD_OVERLAP['removed']} MSD cases whose copy (or possible copy, for 7 indistinguishable pairs) was in our training or validation split were removed ({MSD_OVERLAP['kept']} cases kept).",
          *([f"- **Independent cohort.** CPTAC-PDA patients with radiologist tumour segmentations on the baseline CT (RTSTRUCT, TCIA) and CPTAC-CCRCC controls "
             f"(baseline CT of renal cancer patients without a pancreatic lesion). Excluded for unreadable data: {len(IC['excluded']['data_error'])}; "
             f"for an empty or sub-threshold annotation: {len(IC['excluded']['empty_annotation'])}. No pancreas labels exist, so only the automatic ROI is evaluated. "
             'Cases and controls come from different CPTAC collections, so absolute AUROC may differ from a screening population; every model is tested on identical cases. '
             'NIH Pancreas-CT was not used: it is part of the PANORAMA public set.'] if 'indep' in COHORTS else []),
          '- **ROI.** The *reference ROI* is derived from the reference annotation (label-dependent, an upper bound). The *automatic ROI* uses TotalSegmentator pancreas segmentation '
          '(fast model on a 3 mm copy of the CT) plus a 20 mm margin with no labels; tumor outside it counts as missed.'
          + (f" {RL['n']} confirmation cases whose automatic localization had crashed (out of memory) were re-run once with the fixed pipeline, identically for every model." if RL.get('n') else '')
          + (f" After the first evaluation, a label-free fallback was added for the {FL['n']} cases in which the fast model found no pancreas: the full TotalSegmentator model "
             f"(1.5 mm), then the duodenum + portal/splenic vein when the pancreas was still not found ({', '.join(f'{k}: {v}' for k, v in FL['methods'].items())}). "
             'Only these cases were re-localized and re-evaluated, identically for every model.' if FL.get('n') else ''),
          '- **Detection.** Patient-level PDAC detection (score = peak smoothed tumor probability, averaged over seeds; AUROC of that score in every table) '
          'was added as a secondary endpoint after the PANORAMA Dice results and before the CPTAC evaluation; it is tested only in cohorts with tumor-free controls '
          '(MSD has none). A failed localization scores 0.',
          f"- **{PSHORT}.** MedNeXt-{CFG['mx_variant']} with {CFG['mx_kernel']}×{CFG['mx_kernel']}×{CFG['mx_kernel']} kernels (MONAI implementation of Roy et al., MICCAI 2023; "
          f"5-scale deep supervision), trained inside the nnU-Net v2 pipeline with the ResEnc-M plans ({CFG['resenc_planner']}, self-configured on Dataset 502; patch {cfg_ra['patch_size']}, "
          f"batch {cfg_ra['batch_size']}): nnU-Net preprocessing, augmentation, Dice + CE loss, sliding-window inference. Optimiser AdamW, lr {CFG['mx_lr']}, poly decay "
          f"(the MedNeXt authors' recipe; nnU-Net v2 uses its default SGD). 7 output classes (anatomy summed back to background / pancreas / tumor for evaluation) and a second input channel: relative attenuation "
          f"RA = clip((HU − parenchyma median) / parenchyma robust SD, ±{CFG['ra_clip']}), SD floor {CFG['ra_min_sd']} HU. The reference is the annotated parenchyma during training "
          'and the pancreas predicted by the trained nnU-Net 501 at inference (two-pass; one median and one SD per case; no labels). RA settings were set a priori and not tuned on any evaluation cohort.',
          f"- **Matched ablation.** MedNeXt + anatomy uses identical plans, architecture (apart from the input channel), optimiser, schedule ({CFG['mx_epochs']} epochs from scratch), "
          'split and inference settings. It is the clean test of the RA channel.',
          "- **Proposed-model choice.** PARA-Net was named the proposed model before any of its results existed.",
          "- **Earlier in-house designs.** The original analysis protocol also compared PARA-Net with earlier in-house designs developed on the same cohorts. "
          "Those comparisons are reported separately (supplement); they are not part of this analysis or its Holm groups.",
          f"- **Comparison with standard nnU-Net.** nnU-Net v2 (plain U-Net plans, {CFG['nnunet_cmp_epochs']} epochs from scratch) differs from {PSHORT} in architecture (MedNeXt), optimiser, "
          + (f"training length ({CFG['mx_epochs']} epochs), " if CFG['nnunet_cmp_epochs'] != CFG['mx_epochs'] else '')
          + "anatomy classes and the RA channel, so that comparison does not isolate any single change. "
          + (f"Its budget was raised from {CFG['nnunet_epochs']} to {CFG['nnunet_cmp_epochs']} epochs after the first {PSHORT} results, to match {PSHORT}; "
             f"the original {CFG['nnunet_epochs']}-epoch run is kept only as the RA reference. "
             if CFG['nnunet_cmp_epochs'] != CFG['nnunet_epochs'] else '')
          + "No nnU-Net-type model uses test-time augmentation; fold 0 = our split for every run. "
          + (f"{', '.join(fname(f) for f in CFG['nnu_seed_models'] if f in FAMILIES)}: seeds {list(CFG['nnu_seeds'])} (seed 1 = original run, except nnU-Net v2, whose three runs are new at the raised budget; "
             "later seeds added after the first PARA-Net results; the RA reference always comes from the original nnU-Net run)." if len(CFG['nnu_seeds']) > 1 else 'Each is one run.'),
          f"- **U-Net-family training.** U-Net and the published baselines (Attention U-Net, SegResNet, UNet++; MONAI reference implementations): {CFG['full_epochs']} epochs × "
          f"{CFG['full_iters']} iterations, seeds {list(CFG['seeds'])}, identical recipe and no architecture-specific tuning.",
          '- **Anatomy labels.** Automatically generated PANORAMA anatomy labels (duct, bile duct, vessels) are used for training only; inference needs only CT. '
          '7 development cases whose anatomy failed the alignment check keep only their pancreas/tumor labels.',
          '- **Multiplicity.** Holm correction within each comparator group (' + ' · '.join(ROLE_LAB[g] for g in dict.fromkeys(ROLE[c] for c in COMPARATORS))
          + '), separately for each cohort × ROI block, for Dice and AUROC alike. Contrast-bin results are descriptive.',
          '- **Non-significance.** A non-significant comparison is inconclusive and is not evidence of equivalence.']
(OUT / "report_main.md").write_text('\n'.join(lines)); print('\n'.join(lines))
stage_mark('report'); show_stages("Pipeline complete")
print('\nOutputs:', OUT)