# ═════════════ STAGE C · nnU-Net v2 (reference run for the RA channel + the nnU-Net v2 comparator) ═════════════
def nnunet_export():
    raw = NNU_RAW / NNU_NAME
    for d in ('imagesTr', 'labelsTr'): (raw / d).mkdir(parents=True, exist_ok=True)
    rows = pd.concat([train_df, val_df])
    for r in tqdm(rows.itertuples(), total=len(rows), desc='nnU-Net raw export'):
        if (raw / 'labelsTr' / f'{r.case_id}.nii.gz').exists(): continue
        img, lab = load_case(r, mmap=False)
        write_nii(img, raw / 'imagesTr' / f'{r.case_id}_0000.nii.gz'); write_nii(lab, raw / 'labelsTr' / f'{r.case_id}.nii.gz', label=True)
    v3_json(raw / 'dataset.json', dict(channel_names={'0': 'CT'}, labels={'background': 0, 'pancreas': 1, 'tumor': 2},
                                        numTraining=len(rows), file_ending='.nii.gz', name=NNU_NAME,
                                        description='PANORAMA reference-ROI crops at 1.5×0.8×0.8 mm (same inputs as the other models)'))

def nnunet_splits():
    v3_json(NNU_PRE / NNU_NAME / 'splits_final.json', [dict(train=sorted(train_df.case_id.astype(str)), val=sorted(val_df.case_id.astype(str)))])

if CFG['nnunet']:
    if subprocess.run(['which', 'nnUNetv2_train'], capture_output=True).returncode:
        raise RuntimeError('nnU-Net v2 is not installed: run the install cell at the top, restart, then Run all')
    import nnunetv2
    def write_sched_trainer(name, epochs):
        (Path(nnunetv2.__file__).parent / 'training' / 'nnUNetTrainer' / f'{name}.py').write_text(
        'from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer\n\n'
        f'class {name}(nnUNetTrainer):\n'
        '    # Only the schedule length and checkpoint frequency differ from the default trainer.\n'
        '    def initialize(self):\n'
        f"        self.num_epochs = {epochs}\n"
        f"        self.save_every = {CFG['nnunet_save_every']}\n"
        '        super().initialize()\n\n'
        '    # FAST: skip the built-in final validation; the notebook evaluates checkpoint_final.pth itself (same metrics for every model).\n'
        '    def perform_actual_validation(self, save_probabilities: bool = False):\n'
        "        self.print_to_log_file('final validation skipped: evaluated by the notebook')\n")
    write_sched_trainer(NNU_TR, CFG['nnunet_epochs'])                                     # reference run (pancreas for the RA channel at inference)
    if NNU_CMP_TR != NNU_TR: write_sched_trainer(NNU_CMP_TR, CFG['nnunet_cmp_epochs'])    # nnU-Net v2 comparator
    importlib.invalidate_caches()
    pre = NNU_PRE / NNU_NAME
    if not (pre / 'nnUNetPlans.json').exists():
        if NNU_PRE_TAR.exists():
            with tarfile.open(NNU_PRE_TAR) as tf: tf.extractall(NNU_PRE)
        else:
            nnunet_export()
            sh(['nnUNetv2_plan_and_preprocess', '-d', CFG['nnunet_id'], '-c', '3d_fullres', '--verify_dataset_integrity', '-np', 2])
            nnunet_splits(); tmp = Path(str(NNU_PRE_TAR) + '.tmp')
            with tarfile.open(tmp, 'w') as tf: tf.add(pre, arcname=NNU_NAME)
            os.replace(tmp, NNU_PRE_TAR)
    nnunet_splits()
    for key in (('nnref', 'nnunet') if NNU_CMP_TR != NNU_TR else ('nnunet',)):    # the original run first, then the comparator (seed 1)
        fold = ckpt_of(key).parent
        if not ckpt_of(key).exists():
            if not train_here(key): print(f'{fname(fam_of(key)) if key in FAM else key}: trained in another session (train_only)'); continue
            sh(['nnUNetv2_train', CFG['nnunet_id'], '3d_fullres', 0, '-tr', nnu_tr(key)] + (['--c'] if (fold / 'checkpoint_latest.pth').exists() else []))
    fold = ckpt_of('nnunet').parent
    stage_mark('nnunet')
    if (fold / 'progress.png').exists(): display(IPImage(filename=str(fold / 'progress.png'), width=1100))
    plans = json.loads((pre / 'nnUNetPlans.json').read_text())['configurations']['3d_fullres']
    ftable(pd.DataFrame([dict(patch_size=str(plans.get('patch_size')), batch_size=plans.get('batch_size'), spacing=str(plans.get('spacing')),
                              epochs=CFG['nnunet_cmp_epochs'], trainer=NNU_CMP_TR, fold='0 = our train/validation split')]),
           'Stage D · nnU-Net v2 self-configured plan', 'nnunet_plan')
show_stages()