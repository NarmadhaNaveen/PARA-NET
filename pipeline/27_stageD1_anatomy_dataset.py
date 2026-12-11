# ═════════════ STAGE D1 · ANATOMY-CLASS DATASET (Dataset 502 = Dataset 501 + duct, bile duct, veins, arteries) ═════════════
import importlib, pydoc
LAB7 = {'background': 0, 'pancreas': 1, 'tumor': 2, 'duct': 3, 'cbd': 4, 'vein': 5, 'artery': 6}
def label_anat(r, lab):
    y = np.asarray(lab).astype(np.uint8).copy()
    if ANAT.get(r.case_id, {}).get('ok'):
        a = np.load(anat_cache_path(r)); al = CFG['anat_labels']
        free = y == 0
        y[free & (a == al['vein'])] = LAB7['vein']; y[free & (a == al['artery'])] = LAB7['artery']
        keep = y != LAB7['tumor']                                   # the tumor label always wins
        y[keep & (a == al['cbd'])] = LAB7['cbd']; y[keep & (a == al['duct'])] = LAB7['duct']
    return y

def export_anat():
    raw = NNU_RAW / ANAT_NAME
    for d in ('imagesTr', 'labelsTr'): (raw / d).mkdir(parents=True, exist_ok=True)
    rows = pd.concat([train_df, val_df])
    for r in tqdm(rows.itertuples(), total=len(rows), desc='nnU-Net 502 export (anatomy classes)'):
        if (raw / 'labelsTr' / f'{r.case_id}.nii.gz').exists(): continue
        img, lab = load_case(r, mmap=False)
        write_nii(img, raw / 'imagesTr' / f'{r.case_id}_0000.nii.gz'); write_nii(label_anat(r, lab), raw / 'labelsTr' / f'{r.case_id}.nii.gz', label=True)
    v3_json(raw / 'dataset.json', dict(channel_names={'0': 'CT'}, labels=LAB7, numTraining=len(rows), file_ending='.nii.gz', name=ANAT_NAME,
                                        description='Dataset501 images and labels plus automatic PANORAMA anatomy (duct, CBD, veins, arteries)'))

pre_anat = NNU_PRE / ANAT_NAME
if not (pre_anat / 'nnUNetPlans.json').exists() or not (pre_anat / 'nnUNetPlans_3d_fullres').exists():
    if ANAT_PRE_TAR.exists():
        with tarfile.open(ANAT_PRE_TAR) as tf: tf.extractall(NNU_PRE)
    else:
        export_anat()
        sh(['nnUNetv2_extract_fingerprint', '-d', CFG['anat_id'], '-np', 2, '--verify_dataset_integrity'])
        plans = json.loads((NNU_PRE / NNU_NAME / 'nnUNetPlans.json').read_text()); plans['dataset_name'] = ANAT_NAME
        pre_anat.mkdir(parents=True, exist_ok=True)
        v3_json(pre_anat / 'nnUNetPlans.json', plans)      # identical architecture, patch, spacing and CT normalisation to nnU-Net 501
        shutil.copy(NNU_RAW / ANAT_NAME / 'dataset.json', pre_anat / 'dataset.json')   # the preprocessor reads it from here
        sh(['nnUNetv2_preprocess', '-d', CFG['anat_id'], '-plans_name', 'nnUNetPlans', '-c', '3d_fullres', '-np', 2])
        v3_json(pre_anat / 'splits_final.json', [dict(train=sorted(train_df.case_id.astype(str)), val=sorted(val_df.case_id.astype(str)))])
        tmp = Path(str(ANAT_PRE_TAR) + '.tmp')
        with tarfile.open(tmp, 'w') as tf: tf.add(pre_anat, arcname=ANAT_NAME)
        os.replace(tmp, ANAT_PRE_TAR)
v3_json(pre_anat / 'splits_final.json', [dict(train=sorted(train_df.case_id.astype(str)), val=sorted(val_df.case_id.astype(str)))])
plans_plain = json.loads((NNU_PRE / NNU_NAME / 'nnUNetPlans.json').read_text())['configurations']['3d_fullres']
plans_anat = json.loads((pre_anat / 'nnUNetPlans.json').read_text())['configurations']['3d_fullres']
if plans_plain['patch_size'] != plans_anat['patch_size'] or plans_plain['architecture'] != plans_anat['architecture']:
    raise RuntimeError('Dataset 502 plans differ from Dataset 501: the backbone would not be identical')

def build_backbone(arch, n_out, deep_supervision, n_in=1):
    # Builds nnU-Net's network straight from the plans (the same class and kwargs nnU-Net uses), independent of the
    # nnU-Net version's build_network_architecture signature. Parameter names and shapes match nnU-Net's own checkpoints.
    kw = dict(arch['arch_kwargs'])
    for k in arch['_kw_requires_import']:
        if kw.get(k) is not None: kw[k] = pydoc.locate(kw[k])
    net = pydoc.locate(arch['network_class_name'])(input_channels=n_in, num_classes=n_out, deep_supervision=deep_supervision, **kw)
    if hasattr(net, 'initialize'): net.apply(net.initialize)
    return net

# drawing helpers for the architecture figure
def _box(x, y, w, h, text, fc, fs=10.5, bold=False, ec='#1f2328'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04,rounding_size=0.18', fc=fc, ec=ec, lw=1.5))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal')
def _arrow(a, b, c='#57606a'): ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='-|>', color=c, lw=1.7))
stage_mark('anat_data')
show_stages()