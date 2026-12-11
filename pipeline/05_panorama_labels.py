# ═════════════ STAGE 2 · PANORAMA LABELS · INDEX & CASE SELECTION ═════════════
LAB_REPO = 'https://github.com/DIAGNijmegen/panorama_labels.git'
lab_zip, lab_root = RAW / 'panorama_labels.zip', TMP / 'panorama_labels'
if not lab_zip.exists():
    shutil.rmtree(lab_root, ignore_errors=True)
    subprocess.run(['git', 'clone', '--depth', '1', LAB_REPO, str(lab_root)], check=True)
    shutil.rmtree(lab_root / '.git', ignore_errors=True)
    shutil.make_archive(str(lab_zip)[:-4], 'zip', lab_root)
if not lab_root.exists():
    with zipfile.ZipFile(lab_zip) as z: z.extractall(lab_root)

rec = {}
for p in lab_root.rglob('*.nii.gz'):
    m = re.fullmatch(r'(\d+_\d+)\.nii\.gz', p.name)
    if not m: continue
    rel = str(p.relative_to(lab_root)); cid = m.group(1)
    d = rec.setdefault(cid, dict(case_id=cid, auto='', manual=''))
    d['manual' if 'manual' in rel.lower() else 'auto'] = rel
idx_path, sel_path = META / 'panorama_label_index.csv', META / 'panorama_selection.csv'
if done('panorama_labels') and (not idx_path.exists() or len(pd.read_csv(idx_path)) < len(rec)):
    print('incomplete label index from an earlier run → rebuilding'); mark('panorama_labels', False)
    idx_path.unlink(missing_ok=True); sel_path.unlink(missing_ok=True)

if not done('panorama_labels'):
    idx = pd.DataFrame(rec.values())
    part = META / 'panorama_label_scan_partial.csv'
    seen = set(pd.read_csv(part, dtype={'case_id': str}).case_id) if part.exists() else set()
    todo = [r for r in idx.to_dict('records') if r['case_id'] not in seen]

    def _scan(r):
        try: cnt = label_counts(lab_root / (r['manual'] or r['auto']))
        except Exception as e: print('unreadable', r['case_id'], e); return None
        return dict(case_id=r['case_id'], pdac_vox=int(cnt[C.pano_pdac_label]),
                    labels_present=' '.join(str(k) for k in np.nonzero(cnt)[0]))

    buf = []
    for res in run_isolated(_scan, todo, workers=2, desc=f'scan labels · {len(seen)} already saved'):
        if res: buf.append(res)
        if len(buf) >= 25: pd.DataFrame(buf).to_csv(part, mode='a', header=not part.exists(), index=False); buf = []
    if buf: pd.DataFrame(buf).to_csv(part, mode='a', header=not part.exists(), index=False)
    scan = pd.read_csv(part, dtype={'case_id': str, 'labels_present': str}).drop_duplicates('case_id')
    idx = idx.merge(scan, on='case_id', how='inner')
    idx['positive'] = idx.pdac_vox > 0; idx['patient_id'] = idx.case_id.str.split('_').str[0]
    idx.to_csv(idx_path, index=False)
    if len(idx) == len(rec): mark('panorama_labels')
    else: raise RuntimeError(f'{len(rec) - len(idx)} labels not scanned yet → re-run this cell')

idx = pd.read_csv(META / 'panorama_label_index.csv', dtype={'case_id': str, 'patient_id': str, 'auto': str, 'manual': str})
idx[['auto', 'manual']] = idx[['auto', 'manual']].fillna('')

if not sel_path.exists():
    pos, neg = idx[idx.positive], idx[~idx.positive]
    pos = pos.sample(n=min(len(pos), C.panorama_max_pos or len(pos)), random_state=C.seed)
    neg = neg.sample(n=min(len(neg), C.panorama_max_neg or len(neg)), random_state=C.seed)
    pd.concat([pos, neg]).to_csv(sel_path, index=False)
sel = pd.read_csv(sel_path, dtype={'case_id': str, 'patient_id': str, 'auto': str, 'manual': str})
sel[['auto', 'manual']] = sel[['auto', 'manual']].fillna('')

lv = pd.Series(' '.join(idx.labels_present).split()).value_counts().sort_index()
sb = idx.assign(status=np.where(idx.positive, 'PDAC', 'no PDAC'),
                use=np.where(idx.case_id.isin(sel.case_id), 'selected', 'not used')).groupby(['status', 'use']).size().reset_index(name='n')
fig = make_subplots(1, 2, specs=[[{'type': 'xy'}, {'type': 'domain'}]],
                    subplot_titles=['Label values present (#cases)', 'PANORAMA cohort → selection'])
fig.add_trace(go.Bar(x=[f'label {k}' for k in lv.index], y=lv.values, marker_color=PAL['prop'], text=lv.values,
                     textposition='outside'), 1, 1)
fig.add_trace(go.Sunburst(labels=['PANORAMA'] + list(sb.status.unique()) + [f'{a} · {b}' for a, b in zip(sb.status, sb.use)],
                          parents=[''] + ['PANORAMA'] * sb.status.nunique() + list(sb.status),
                          values=[sb.n.sum()] + [sb[sb.status == s].n.sum() for s in sb.status.unique()] + list(sb.n),
                          branchvalues='total', marker=dict(colors=[PAL['panel'], PAL['base'], PAL['prop']] + [PAL['acc'] if u == 'selected' else PAL['grid'] for u in sb.use])), 1, 2)
fig.update_layout(title=f'PANORAMA labels · {len(idx)} cases · {idx.positive.sum()} PDAC · {len(sel)} selected', height=430,
                  showlegend=False)
save(fig, '02_panorama_labels')
show_table(pd.DataFrame([{'label files': len(idx), 'PDAC': int(idx.positive.sum()), 'no PDAC': int((~idx.positive).sum()),
                          'manual labels': int((idx.manual != '').sum()), 'selected PDAC': int(sel.positive.sum()),
                          'selected no PDAC': int((~sel.positive).sum())}]), 'Stage 2 · PANORAMA labels and selection')