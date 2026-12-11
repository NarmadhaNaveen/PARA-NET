# ═════════════ STAGE 3 · PANORAMA IMAGES · ZENODO → DRIVE (resumable per case) ═════════════
from remotezip import RemoteZip
ZENODO_IDS = [13715870, 13742336, 11034011, 10999754]

def load_pano_label(row):
    auto = sitk.ReadImage(str(lab_root / row.auto), sitk.sitkUInt8) if row.auto else None
    man = sitk.ReadImage(str(lab_root / row.manual), sitk.sitkUInt8) if row.manual else None
    if man is None: return auto
    ma = sitk.GetArrayViewFromImage(man)
    if auto is None or np.isin(ma, C.pano_pancreas_labels).any(): return man
    man = sitk.Resample(man, auto, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    aa = sitk.GetArrayFromImage(auto).copy(); ma = sitk.GetArrayFromImage(man)
    aa[aa == C.pano_pdac_label] = C.pano_pancreas_labels[0]; aa[ma == C.pano_pdac_label] = C.pano_pdac_label
    out = sitk.GetImageFromArray(aa); out.CopyInformation(auto); return out

if not done('panorama_proc'):
    zidx_path = META / 'panorama_zip_index.json'
    if not zidx_path.exists():
        recs = []
        for rid in ZENODO_IDS:
            try:
                j = requests.get(f'https://zenodo.org/api/records/{rid}', timeout=60).json()
                if 'panorama' in j['metadata']['title'].lower(): recs.append(j)
            except Exception as e:
                print('record', rid, e)
        if not recs:
            j = requests.get('https://zenodo.org/api/records', params={'q': 'PANORAMA pancreatic CT', 'size': 50}, timeout=60).json()
            recs = [h for h in j['hits']['hits'] if 'panorama' in h['metadata']['title'].lower()]
        zindex = {}
        for j in recs:
            for f in j.get('files', []):
                if not f['key'].lower().endswith('.zip'): continue
                with RemoteZip(f['links']['self']) as z:
                    for n in z.namelist():
                        m = re.search(r'(\d+_\d+)_0000\.nii(\.gz)?$', n)
                        if m: zindex[m.group(1)] = [f['links']['self'], n]
        zidx_path.write_text(json.dumps(zindex))
    zindex = json.loads(zidx_path.read_text())
    todo = sel[sel.case_id.isin(zindex) & ~sel.case_id.map(lambda c: (PROC_P / f'{c}.json').exists())]
    print(f'{len(zindex)} images on Zenodo · {len(todo)} to fetch · {(~sel.case_id.isin(zindex)).sum()} selected cases not found')

    def _pano(row):
        row = SimpleNamespace(**row); url, member = zindex[row.case_id]; tdir = TMP / 'pano' / row.case_id; tdir.mkdir(parents=True, exist_ok=True)
        try:
            for t in range(5):
                try:
                    with RemoteZip(url) as z: p = Path(z.extract(member, tdir))
                    break
                except Exception as e:
                    if t == 4: print('fetch failed', row.case_id, e); return
                    time.sleep(10 * (t + 1))
            process_case(p, lambda: load_pano_label(row), remap_panorama, PROC_P / f'{row.case_id}.npz')
        except Exception as e:
            print('process failed', row.case_id, e)
        finally:
            shutil.rmtree(tdir, ignore_errors=True)

    for _ in run_isolated(_pano, todo.to_dict('records'), workers=2, desc='PANORAMA → Drive', per_child=10): pass
    rows = []
    for r in sel.itertuples():
        js = PROC_P / f'{r.case_id}.json'
        if js.exists():
            st = json.loads(js.read_text())
            if not st.get('skip'): rows.append(dict(case_id=r.case_id, patient_id=r.patient_id, dataset='panorama', **st))
    pd.DataFrame(rows).to_csv(META / 'panorama_cases.csv', index=False)
    remaining = sel[sel.case_id.isin(zindex) & ~sel.case_id.map(lambda c: (PROC_P / f'{c}.json').exists())]
    if len(remaining) == 0: mark('panorama_proc')
    else: print(f'{len(remaining)} cases still pending → re-run this cell')

pano_raw = pd.read_csv(META / 'panorama_cases.csv', dtype={'case_id': str, 'patient_id': str})
st = sel.assign(status=np.where(sel.positive, 'PDAC', 'no PDAC'), cached=sel.case_id.isin(pano_raw.case_id))
fig = make_subplots(1, 2, specs=[[{'type': 'domain'}, {'type': 'domain'}]], subplot_titles=['PDAC cases cached', 'Non-PDAC cases cached'])
for i, s in enumerate(['PDAC', 'no PDAC']):
    v = st[st.status == s].cached.value_counts().reindex([True, False]).fillna(0)
    fig.add_trace(go.Pie(labels=['on Drive', 'pending'], values=v.values, hole=.62, marker=dict(colors=[PAL['ok'], PAL['grid']]),
                         sort=False), 1, i + 1)
fig.update_layout(title=f'PANORAMA cached on Drive · {len(pano_raw)}/{len(sel)} cases', height=380)
save(fig, '03_panorama_cache')
show_table(st.groupby('status').agg(selected=('case_id', 'size'), cached=('cached', 'sum')).assign(
    pending=lambda d: d.selected - d.cached).reset_index(), 'Stage 3 · PANORAMA images cached on Drive')
pos_c = pano_raw[pano_raw.tumor_vox >= 10].sort_values('tumor_ml'); neg_c = pano_raw[pano_raw.tumor_vox == 0]; n_neg = min(2, len(neg_c))
ex = pd.concat([pos_c.iloc[np.unique(np.linspace(0, len(pos_c) - 1, min(4, len(pos_c))).round().astype(int))],
                neg_c.sample(n_neg, random_state=C.seed)])
if len(ex):
    fig, axes = plt.subplots(2, len(ex), figsize=(3.3 * len(ex), 7.2), squeeze=False)
    for j, (_, r) in enumerate(ex.iterrows()):
        img, lab = load_npz(r); z = tumor_slice(lab)
        t = f'{r.case_id}\nPDAC · {r.tumor_ml:.1f} mL · ΔHU {r.dHU:+.0f}' if r.tumor_vox >= 10 else f'{r.case_id}\nno PDAC'
        overlay(axes[0, j], img[z], lab[z], title=t, raw=True, vmin=-40, vmax=200)
        overlay(axes[1, j], img[z], lab[z], title=f'zoom · slice {z}', box=zoom_box(lab[z]), raw=True, vmin=-40, vmax=200)
    fig.legend(handles=CONTOUR_LEGEND[:2], loc='upper right', fontsize=10)
    fig.suptitle(f'PANORAMA · sample cases ({len(ex) - n_neg} PDAC across the tumour-volume range · {n_neg} without PDAC)',
                 fontsize=14, fontweight='bold')
    save(fig, '03b_panorama_samples')