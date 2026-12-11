# ═════════════ STAGE F · CONFIRMATION COHORT · AUTOMATIC ROI (resumable per case) ═════════════
from remotezip import RemoteZip
AUTO_TRIES = 3   # a failed case is retried (same run, then on reruns); only after 3 failures is it counted as a localization failure
def ts_run(img, out_dir, fast, subset):
    # Separate process, so TotalSegmentator's memory is freed after every case. It gets a copy resampled to its own working
    # resolution (3 mm fast model, 1.5 mm full model): large full-resolution scans got the process killed for RAM (exit -9).
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    mm = 3.0 if fast else 1.5
    inp = out_dir / 'ct_ts.nii.gz'; sitk.WriteImage(_resample(img, (mm, mm, mm), sitk.sitkLinear, -1024), str(inp))
    cmd = ['TotalSegmentator', '-i', str(inp), '-o', str(out_dir / 'seg'), '--roi_subset', *subset, '-nr', '1', '-ns', '1', '-q']
    p = subprocess.run(cmd + (['--fast'] if fast else []), capture_output=True, text=True)
    if p.returncode: raise RuntimeError(f'TotalSegmentator exit {p.returncode}: {(p.stderr or p.stdout)[-300:]}')
    return out_dir / 'seg'

def ts_union(img, seg_dir, names):
    # Union of TotalSegmentator masks, resampled from physical space onto the original grid (None if all are absent).
    m = None
    for s in names:
        f = Path(seg_dir) / f'{s}.nii.gz'
        if not f.exists(): continue
        a = sitk.GetArrayFromImage(sitk.Resample(sitk.ReadImage(str(f), sitk.sitkUInt8), img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)) > 0
        m = a if m is None else (m | a)
    return m

ROI_NEIGHBOURS = ['duodenum', 'portal_vein_and_splenic_vein']
def roi_mask(img, tsd, skip_fast=False):
    # Label-free localization chain, identical for every model: fast pancreas → full-model pancreas → duodenum + portal/splenic vein.
    ok = lambda m: m is not None and int(m.sum()) >= CFG['ts_min_vox']
    if not skip_fast:
        m = ts_union(img, ts_run(img, Path(tsd) / 'fast', CFG['ts_fast'], ['pancreas']), ['pancreas'])
        if ok(m): return m, 'ts_fast' if CFG['ts_fast'] else 'ts_full'
        if not CFG['auto_roi_fallback']: return None, 'none'
        del m
    seg = ts_run(img, Path(tsd) / 'full', False, ['pancreas', *ROI_NEIGHBOURS])
    m = ts_union(img, seg, ['pancreas'])
    if ok(m): return m, 'ts_full'
    m = ts_union(img, seg, ROI_NEIGHBOURS)
    return (m, 'ts_neighbours') if ok(m) else (None, 'none')

def auto_pending(cohort, cid):
    js = AUTO / cohort / f'{cid}.json'
    if not js.exists(): return True
    st = json.loads(js.read_text()); return 'error' in st and st.get('attempts', 1) < AUTO_TRIES

def free_ram():
    gc.collect(); _LIBC.malloc_trim(0)

def process_auto(img_path, lab_src, remap, out_npz):
    # Same crop margin, orientation and resampling as process_case, but the ROI comes from TotalSegmentator's pancreas.
    out_npz = Path(out_npz); js = out_npz.with_suffix('.json')
    if not auto_pending(out_npz.parent.name, out_npz.stem): return json.loads(js.read_text())
    img = sitk.ReadImage(str(img_path), sitk.sitkInt16)
    lab = lab_src() if callable(lab_src) else sitk.ReadImage(str(lab_src), sitk.sitkUInt8)
    lab = sitk.Resample(lab, img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    la = remap(sitk.GetArrayViewFromImage(lab)); del lab
    tsd = TMP / 'ts' / out_npz.stem; shutil.rmtree(tsd, ignore_errors=True)
    pa, method = roi_mask(img, tsd, skip_fast=js.with_suffix('.fast.json').exists()); shutil.rmtree(tsd, ignore_errors=True)
    vml_raw = float(np.prod(img.GetSpacing())) / 1000; t_total = int((la == 2).sum())
    info = dict(found=pa is not None, roi_method=method, roi_ml=float(pa.sum()) * vml_raw if pa is not None else 0.0,
                pancreas_ml=float(pa.sum()) * vml_raw if method in ('ts_fast', 'ts_full') else float('nan'), tumor_total_ml=t_total * vml_raw)
    if not info['found']:
        info.update(outside_vox=t_total * vml_raw / VML, tumor_recall=0.0 if t_total else float('nan')); v3_json(js, info); return info
    zz, yy, xx = np.nonzero(pa); del pa
    sp = np.array(img.GetSpacing()); m = np.ceil(C.roi_margin_mm / sp).astype(int)
    lo = np.maximum(np.array([xx.min(), yy.min(), zz.min()]) - m, 0)
    hi = np.minimum(np.array([xx.max(), yy.max(), zz.max()]) + m + 1, np.array(img.GetSize())); del zz, yy, xx
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    t_in = int((la[sl[2], sl[1], sl[0]] == 2).sum())
    lab2 = sitk.GetImageFromArray(la); lab2.CopyInformation(img); del la
    imc, lbc = sitk.DICOMOrient(sitk.Cast(img[sl], sitk.sitkFloat32), 'LPS'), sitk.DICOMOrient(lab2[sl], 'LPS')
    del img, lab2
    sp_xyz = tuple(C.spacing[::-1])
    a = sitk.GetArrayFromImage(_resample(imc, sp_xyz, sitk.sitkLinear, -1024.0))
    b = sitk.GetArrayFromImage(_resample(lbc, sp_xyz, sitk.sitkNearestNeighbor, 0)).astype(np.uint8)
    a = np.clip(np.round(a), *C.hu_clip).astype(np.int16)
    np.savez_compressed(out_npz, img=a, lab=b)
    info.update(outside_vox=(t_total - t_in) * vml_raw / VML, tumor_recall=t_in / t_total if t_total else float('nan'), shape=list(a.shape))
    v3_json(js, info); return info

def safe_auto(*args):
    js = Path(args[-1]).with_suffix('.json')
    try: return process_auto(*args)
    except Exception as e:
        n = json.loads(js.read_text()).get('attempts', 1) + 1 if js.exists() else 1
        v3_json(js, dict(found=False, error=str(e)[:300], attempts=n))
        print(f'automatic ROI failed (attempt {n}/{AUTO_TRIES}{", will retry on rerun" if n < AUTO_TRIES else ", counted as a miss"}):', args[-1], e)
    finally:
        free_ram()

zindex = json.loads((META / 'panorama_zip_index.json').read_text())
def pano_prepare(row, cohort, want_gt):
    cid = row['case_id']
    need_gt = want_gt and not (PROC_C / f'{cid}.json').exists()
    need_auto = CFG['auto_roi'] and auto_pending(cohort, cid)
    if not (need_gt or need_auto) or cid not in zindex: return
    url, member = zindex[cid]; tdir = TMP / "dl" / cid; tdir.mkdir(parents=True, exist_ok=True); ns = SimpleNamespace(**row)
    try:
        for t in range(5):
            try:
                with RemoteZip(url) as z: p = Path(z.extract(member, tdir))
                break
            except Exception as e:
                if t == 4: print('fetch failed', cid, e); return
                time.sleep(10 * (t + 1))
        if need_gt: process_case(p, lambda: load_pano_label(ns), remap_panorama, PROC_C / f'{cid}.npz')
        if need_auto: safe_auto(p, lambda: load_pano_label(ns), remap_panorama, AUTO / cohort / f'{cid}.npz')
    finally:
        shutil.rmtree(tdir, ignore_errors=True); free_ram()

def prepare_all(rows, cohort, want_gt, desc):
    pb = tqdm(rows, desc=desc)
    for row in pb:
        pano_prepare(row, cohort, want_gt); pb.set_postfix(ram=f'{psutil.virtual_memory().percent:.0f}%')

# 1 · confirmation selection: patient-disjoint from every case selected for development or testing
conf_sel_path = META / f"confirm_selection_{CFG['run_id']}.csv"
if not conf_sel_path.exists():
    used = set(sel.patient_id.astype(str)) | set(meta.patient_id.astype(str))
    pool = idx[~idx.patient_id.astype(str).isin(used) & idx.case_id.isin(list(zindex))]
    pool = pool.sample(frac=1, random_state=CFG['confirm_seed']).drop_duplicates('patient_id')
    pos = pool[pool.positive & ((pool.manual != '') if CFG['confirm_manual_only'] else True)]
    neg = pool[~pool.positive]
    pos = pos.head(CFG['confirm_max_pos'] or len(pos)); neg = neg.head(CFG['confirm_max_neg'] or len(neg))
    pd.concat([pos, neg]).to_csv(conf_sel_path, index=False)
conf_sel = pd.read_csv(conf_sel_path, dtype={'case_id': str, 'patient_id': str, 'auto': str, 'manual': str})
conf_sel[['auto', 'manual']] = conf_sel[['auto', 'manual']].fillna('')
print(f'confirmation selection: {int(conf_sel.positive.sum())} PDAC + {int((~conf_sel.positive).sum())} controls')

# 1b · one-time re-run of automatic-ROI cases that CRASHED (out of memory, before the 3 mm TotalSegmentator fix).
#      Genuine "no pancreas found" results are kept. The re-run applies to every model alike and is logged for the report.
RETRY_LOG = AUTO / 'confirm_retry_crashed.json'
if CFG['auto_roi'] and CFG['auto_retry_crashed'] and not RETRY_LOG.exists():
    crashed = [c for c in conf_sel.case_id if (AUTO / 'confirm' / f'{c}.json').exists()
               and 'error' in json.loads((AUTO / 'confirm' / f'{c}.json').read_text())]
    if crashed:
        for c in crashed: (AUTO / 'confirm' / f'{c}.json').unlink()
        st_ = stage_state(); st_.pop('cohort_confirm', None); v3_json(STATE_FILE, st_)
        for d in EVC.iterdir():   # cached automatic-ROI evaluations of the confirmation cohort are now stale for every model
            for suf in ('csv', 'json', 'partial.csv', 'partial.json'): (d / f'confirm_auto.{suf}').unlink(missing_ok=True)
    v3_json(RETRY_LOG, dict(n=len(crashed), cases=crashed, utc=time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())))
    print(f'automatic ROI: {len(crashed)} crashed confirmation cases queued for a re-run with the fixed pipeline')

# 2 · download and process (reference ROI + automatic ROI)
if not stage_done('cohort_confirm'):
    def conf_pending(c): return not (PROC_C / f'{c}.json').exists() or (CFG['auto_roi'] and auto_pending('confirm', c))
    for k in range(AUTO_TRIES):   # failed cases are retried in the same run, up to AUTO_TRIES attempts in total
        todo = [r for r in conf_sel.to_dict('records') if conf_pending(r['case_id'])]
        if not todo: break
        prepare_all(todo, 'confirm', True, 'confirmation cohort' + (f' · retry {k}' if k else ''))
    left = [c for c in conf_sel.case_id if conf_pending(c)]
    if left: raise RuntimeError(f'{len(left)} confirmation cases pending → rerun this cell')
    stage_mark('cohort_confirm')

# 2b · localization fallback for cases where the fast model found no pancreas (localized before the fallback chain existed).
#      The fast result is kept as <case>.fast.json; only these cases are re-localized, and only their cached automatic-ROI
#      evaluations are dropped (every model alike), so Stage H re-predicts just these cases.
FB_LOG = AUTO / 'confirm_fallback.json'
if CFG['auto_roi'] and CFG['auto_roi_fallback'] and not FB_LOG.exists():
    def _legacy_miss(c):
        js = AUTO / 'confirm' / f'{c}.json'
        if (AUTO / 'confirm' / f'{c}.fast.json').exists(): return True
        if not js.exists(): return False
        st = json.loads(js.read_text()); return not st.get('found') and 'roi_method' not in st
    miss = [c for c in conf_sel.case_id if _legacy_miss(c)]
    for c in miss:
        js, fj = AUTO / 'confirm' / f'{c}.json', AUTO / 'confirm' / f'{c}.fast.json'
        if not fj.exists(): os.replace(js, fj)
    for k in range(AUTO_TRIES):
        todo = [r for r in conf_sel.to_dict('records') if r['case_id'] in set(miss) and auto_pending('confirm', r['case_id'])]
        if not todo: break
        prepare_all(todo, 'confirm', False, 'automatic ROI · fallback' + (f' · retry {k}' if k else ''))
    left = [c for c in miss if auto_pending('confirm', c)]
    if left: raise RuntimeError(f'{len(left)} fallback localizations pending → rerun this cell')
    gone = set(map(str, miss))
    for d in EVC.iterdir():
        out, man = d / 'confirm_auto.csv', d / 'confirm_auto.json'
        part, pman = d / 'confirm_auto.partial.csv', d / 'confirm_auto.partial.json'
        if out.exists() and man.exists():
            t = pd.read_csv(out, dtype={'case_id': str, 'patient_id': str}); t[~t.case_id.isin(gone)].to_csv(part, index=False)
            v3_json(pman, dict(fingerprint=json.loads(man.read_text())['fingerprint'])); out.unlink(); man.unlink()
        elif part.exists():
            t = pd.read_csv(part, dtype={'case_id': str, 'patient_id': str}); t[~t.case_id.isin(gone)].to_csv(part, index=False)
    for c in gone: (TMP / 'nnu_refc' / 'confirm_auto' / f'{c}.nii.gz').unlink(missing_ok=True)
    meth = [json.loads((AUTO / 'confirm' / f'{c}.json').read_text()).get('roi_method', 'none') for c in miss]
    v3_json(FB_LOG, dict(n=len(miss), cases=miss, methods={m: meth.count(m) for m in sorted(set(meth))},
                         utc=time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())))
    print(f'automatic ROI fallback: {len(miss)} cases re-localized ·', ', '.join(f'{m}: {meth.count(m)}' for m in sorted(set(meth))))
crow = []
for r in conf_sel.itertuples():
    st = json.loads((PROC_C / f'{r.case_id}.json').read_text())
    if not st.get('skip'): crow.append(dict(case_id=r.case_id, patient_id=r.patient_id, dataset='panorama', **st))
conf_df = _prep(pd.DataFrame(crow)); conf_df['split'] = 'confirm'
for k in ('positive', 'lowc'): conf_df[k] = conf_df[k].astype(bool)
if conf_df.positive.sum() < CFG['confirm_min_pos']:
    print(f'⚠ only {int(conf_df.positive.sum())} tumor cases: the confirmation analysis will be underpowered')
if set(conf_df.patient_id.astype(str)) & set(meta.patient_id.astype(str)): raise RuntimeError('confirmation patients overlap development/test')

# 3 · automatic ROI for the previously used cohorts (secondary)
if CFG['auto_roi'] and CFG['auto_roi_secondary']:
    if not stage_done('auto_test'):
        trow = test_df.merge(idx[['case_id', 'auto', 'manual']], on='case_id', how='left').fillna({'auto': '', 'manual': ''})
        prepare_all(trow.to_dict('records'), 'test', False, 'test · automatic ROI')
        if not any(auto_pending('test', c) for c in test_df.case_id): stage_mark('auto_test')
    if not stage_done('auto_external'):
        todo = [r for r in ext_df.itertuples() if auto_pending('external', r.case_id)]
        if todo:
            root = TMP / 'msd_auto'; task = root / 'Task07_Pancreas'
            if not (task / 'labelsTr').exists():
                tar = http_download(MSD_URL, TMP / 'Task07_Pancreas.tar')
                with tarfile.open(tar) as tf: tf.extractall(root)
                tar.unlink()
            for r in tqdm(todo, desc='external · automatic ROI'):
                ip = task / 'imagesTr' / f'{r.case_id}.nii.gz'
                safe_auto(ip, task / 'labelsTr' / ip.name, remap_msd, AUTO / 'external' / f'{r.case_id}.npz')
        if not any(auto_pending('external', c) for c in ext_df.case_id):
            stage_mark('auto_external'); shutil.rmtree(TMP / 'msd_auto', ignore_errors=True)
stage_mark('cohorts')

COHORTS = {'confirm': conf_df}
if CFG['secondary_eval']: COHORTS.update(test=test_df, external=ext_df)
SOURCES = ['auto', 'gt'] if CFG['auto_roi'] else ['gt']   # union over cohorts; cohort_sources(c) gives each cohort's own
loc = []
for c, frame in COHORTS.items():
    if 'auto' not in cohort_sources(c) or not all((AUTO / c / f'{x}.json').exists() for x in frame.case_id): continue
    for r in frame.itertuples():
        info = json.loads((AUTO / c / f'{r.case_id}.json').read_text())
        method = info.get('roi_method', ('ts_fast' if CFG['ts_fast'] else 'ts_full') if info.get('found') else 'none')
        loc.append(dict(cohort=c, case_id=r.case_id, positive=bool(r.positive), found=bool(info.get('found')), crashed='error' in info,
                        method=method, recall=info.get('tumor_recall', np.nan), pancreas_ml=info.get('pancreas_ml', np.nan)))
LOC = pd.DataFrame(loc)
if len(LOC):
    lt = LOC.groupby('cohort').apply(lambda g: pd.Series(dict(cases=len(g), fast_model=int((g.method == 'ts_fast').sum()),
            full_model=int((g.method == 'ts_full').sum()), neighbouring_organs=int((g.method == 'ts_neighbours').sum()),
            localization_failures=int((~g.found).sum()), of_which_crashed=int(g.crashed.sum()),
            tumor_recall_median=g[g.positive].recall.median(), tumor_fully_inside_pct=100 * (g[g.positive].recall >= .999).mean(),
            tumor_mostly_inside_pct=100 * (g[g.positive].recall >= .9).mean()))).reset_index()
    ftable(lt, 'Stage F · Automatic ROI (TotalSegmentator chain + 20 mm): localization quality', 'auto_roi_quality', digits=2)
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.8))
    for c in LOC.cohort.unique():
        g = LOC[(LOC.cohort == c) & LOC.positive]
        axes[0].hist(g.recall.fillna(0), bins=np.linspace(0, 1, 21), alpha=.55, label=f'{CLAB[c]} (n={len(g)})')
        axes[1].hist(LOC[LOC.cohort == c].pancreas_ml.dropna(), bins=40, alpha=.55, label=CLAB[c])
    axes[0].set(xlabel='fraction of reference tumor inside the automatic ROI', ylabel='tumor cases', title='Tumor recall of the automatic ROI'); axes[0].legend(fontsize=8.5)
    axes[1].set(xlabel='TotalSegmentator pancreas volume (mL)', ylabel='cases', title='Automatic pancreas volume'); axes[1].legend(fontsize=8.5)
    fig.suptitle('Figure 3 · Automatic localization without labels', fontsize=15, fontweight='bold', x=.02, ha='left')
    fsave(fig, 'fig03_localization')
ftable(pd.DataFrame([dict(cohort=CLAB[c], cases=len(f), tumor_cases=int(f.positive.sum()), controls=int((~f.positive.astype(bool)).sum()),
                          patients=f.patient_id.nunique()) for c, f in COHORTS.items()]), 'Stage F · Evaluation cohorts', 'cohorts')
show_stages()