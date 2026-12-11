# ═════════════ STAGE 1 · MSD TASK07 (EXTERNAL) · SOURCE → DRIVE ═════════════
MSD_URL = 'https://msd-for-monai.s3-us-west-2.amazonaws.com/Task07_Pancreas.tar'
if not done('msd_proc'):
    root = TMP / 'msd'; task = root / 'Task07_Pancreas'
    if not (task / 'labelsTr').exists():
        tar_drive = RAW / 'Task07_Pancreas.tar'
        tar = tar_drive if tar_drive.exists() else http_download(MSD_URL, TMP / 'Task07_Pancreas.tar')
        if C.keep_raw_on_drive and not tar_drive.exists(): shutil.copy(tar, tar_drive)
        with tarfile.open(tar) as tf: tf.extractall(root)
        if tar != tar_drive: tar.unlink()
    imgs = sorted((task / 'imagesTr').glob('pancreas_*.nii.gz'))

    def _msd(ip):
        cid = ip.name[:-7]
        st = process_case(ip, task / 'labelsTr' / ip.name, remap_msd, PROC_M / f'{cid}.npz')
        return None if st is None else dict(case_id=cid, patient_id=cid, dataset='msd', **st)

    rows = [r for r in run_isolated(_msd, imgs, workers=2, desc='MSD → Drive', per_child=10) if r]
    pd.DataFrame(rows).to_csv(META / 'msd_cases.csv', index=False)
    shutil.rmtree(root, ignore_errors=True); mark('msd_proc')

msd_raw = pd.read_csv(META / 'msd_cases.csv', dtype={'case_id': str, 'patient_id': str})
g = msd_raw[msd_raw.tumor_vox >= 10]
fig = make_subplots(1, 3, subplot_titles=['Tumor volume (mL)', 'Tumor ΔHU vs peritumoral parenchyma', 'ROI depth (slices)'])
fig.add_trace(go.Histogram(x=g.tumor_ml, nbinsx=40, marker_color=PAL['acc']), 1, 1)
fig.add_trace(go.Histogram(x=g.dHU, nbinsx=50, marker_color=PAL['prop']), 1, 2)
fig.add_trace(go.Histogram(x=msd_raw['shape'].map(lambda s: json.loads(s)[0] if isinstance(s, str) else np.nan), nbinsx=30,
                           marker_color=PAL['pur']), 1, 3)
fig.update_layout(title=f'MSD Task07 cached on Drive · {len(msd_raw)} cases · {len(g)} with tumor', showlegend=False, height=380)
save(fig, '01_msd_overview')
show_table(pd.DataFrame([{'cases': len(msd_raw), 'with tumor': len(g), 'tumor mL · median': g.tumor_ml.median(),
                          'ΔHU · median': g.dHU.median(), 'ΔHU · IQR': f'{g.dHU.quantile(.25):.1f} to {g.dHU.quantile(.75):.1f}',
                          'ROI slices · median': msd_raw['shape'].map(lambda s: json.loads(s)[0]).median()}]),
           'Stage 1 · MSD Task07 (external) summary', digits=1)
ex = g.sort_values('tumor_ml').iloc[np.unique(np.linspace(0, len(g) - 1, min(6, len(g))).round().astype(int))]
if len(ex):
    fig, axes = plt.subplots(2, len(ex), figsize=(3.3 * len(ex), 7.0), squeeze=False)
    for j, (_, r) in enumerate(ex.iterrows()):
        img, lab = load_npz(r); z = tumor_slice(lab)
        overlay(axes[0, j], img[z], lab[z], title=f'{r.case_id} · {r.tumor_ml:.1f} mL · ΔHU {r.dHU:+.0f}')
        overlay(axes[1, j], img[z], lab[z], title=f'zoom · slice {z}', box=zoom_box(lab[z]))
    fig.legend(handles=CONTOUR_LEGEND[:2], loc='upper right', fontsize=10)
    fig.suptitle(f'MSD Task07 · sample cases across the tumour-volume range ({len(ex)} of {len(g)})', fontsize=14, fontweight='bold')
    save(fig, '01b_msd_samples')