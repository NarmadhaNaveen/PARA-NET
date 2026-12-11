# ═════════════ STAGE F2 · LEAKAGE-FREE MSD COHORT · INDEPENDENT CPTAC COHORT (resumable per case) ═════════════
import io
# 1 · MSD Task07 cases contained in PANORAMA: MSD case → PANORAMA study id(s) with identical image size and spacing
#     (PANORAMA clinical_information.xlsx, level = MSD_dataset; matched on the NIfTI headers of both public releases).
MSD_IN_PANORAMA = {
    'pancreas_005': ['101663_00001'], 'pancreas_010': ['102103_00001'], 'pancreas_018': ['101759_00001'], 'pancreas_019': ['100034_00001'], 'pancreas_021': ['100629_00001', '102112_00001'],
    'pancreas_032': ['100140_00001'], 'pancreas_035': ['101963_00001'], 'pancreas_037': ['101557_00001'], 'pancreas_040': ['100286_00001'], 'pancreas_042': ['102047_00001'],
    'pancreas_043': ['101556_00001'], 'pancreas_045': ['101460_00001'], 'pancreas_046': ['101536_00001'], 'pancreas_048': ['101722_00001'], 'pancreas_049': ['101601_00001'],
    'pancreas_050': ['100365_00001'], 'pancreas_051': ['100480_00001'], 'pancreas_052': ['101334_00001'], 'pancreas_056': ['101414_00001'], 'pancreas_058': ['101584_00001'],
    'pancreas_061': ['101754_00001'], 'pancreas_066': ['101435_00001'], 'pancreas_067': ['100147_00001'], 'pancreas_069': ['101370_00001'], 'pancreas_070': ['100930_00001'],
    'pancreas_071': ['101235_00001'], 'pancreas_074': ['100036_00001'], 'pancreas_075': ['100342_00001'], 'pancreas_077': ['100924_00001', '101404_00001'], 'pancreas_078': ['101465_00001'],
    'pancreas_080': ['101594_00001'], 'pancreas_081': ['100762_00001'], 'pancreas_083': ['100829_00001'], 'pancreas_084': ['100165_00001'], 'pancreas_086': ['101056_00001'],
    'pancreas_087': ['101116_00001'], 'pancreas_088': ['101701_00001'], 'pancreas_089': ['100589_00001'], 'pancreas_091': ['101750_00001'], 'pancreas_092': ['100105_00001'],
    'pancreas_095': ['101094_00001'], 'pancreas_096': ['100142_00001'], 'pancreas_098': ['102120_00001'], 'pancreas_100': ['101949_00001'], 'pancreas_101': ['101736_00001'],
    'pancreas_102': ['100292_00001'], 'pancreas_103': ['101198_00001'], 'pancreas_104': ['100858_00001'], 'pancreas_105': ['101848_00001'], 'pancreas_107': ['100927_00001'],
    'pancreas_109': ['100198_00001'], 'pancreas_111': ['100280_00001'], 'pancreas_114': ['100696_00001'], 'pancreas_117': ['101234_00001'], 'pancreas_119': ['100855_00001'],
    'pancreas_120': ['102035_00001'], 'pancreas_122': ['101940_00001'], 'pancreas_124': ['100706_00001'], 'pancreas_125': ['101570_00001'], 'pancreas_126': ['100448_00001'],
    'pancreas_127': ['102163_00001'], 'pancreas_129': ['101443_00001'], 'pancreas_130': ['101293_00001'], 'pancreas_131': ['100558_00001'], 'pancreas_135': ['100964_00001'],
    'pancreas_137': ['102223_00001'], 'pancreas_138': ['101496_00001', '101741_00001'], 'pancreas_140': ['100085_00001'], 'pancreas_147': ['100542_00001'], 'pancreas_148': ['101129_00001'],
    'pancreas_149': ['101147_00001'], 'pancreas_155': ['100687_00001'], 'pancreas_157': ['100943_00001'], 'pancreas_160': ['101133_00001'], 'pancreas_165': ['101342_00001'],
    'pancreas_166': ['101591_00001'], 'pancreas_167': ['101078_00001'], 'pancreas_175': ['100589_00001'], 'pancreas_178': ['102026_00001'], 'pancreas_179': ['100727_00001'],
    'pancreas_180': ['101421_00001'], 'pancreas_181': ['101064_00001'], 'pancreas_182': ['100588_00001'], 'pancreas_183': ['101538_00001'], 'pancreas_186': ['102205_00001'],
    'pancreas_187': ['101872_00001'], 'pancreas_193': ['102082_00001'], 'pancreas_194': ['101451_00001'], 'pancreas_196': ['101168_00001'], 'pancreas_198': ['101220_00001'],
    'pancreas_199': ['100162_00001'], 'pancreas_203': ['100058_00001'], 'pancreas_213': ['101496_00001', '101741_00001'], 'pancreas_214': ['101955_00001'], 'pancreas_224': ['100629_00001', '102112_00001'],
    'pancreas_231': ['101838_00001'], 'pancreas_234': ['100924_00001', '101404_00001'], 'pancreas_235': ['101768_00001'], 'pancreas_239': ['101163_00001'], 'pancreas_241': ['102171_00001'],
    'pancreas_242': ['102024_00001'], 'pancreas_243': ['100913_00001'], 'pancreas_244': ['100167_00001'], 'pancreas_247': ['101334_00001'], 'pancreas_253': ['100860_00001'],
    'pancreas_254': ['100261_00001'], 'pancreas_255': ['100480_00001'], 'pancreas_256': ['101697_00001'], 'pancreas_259': ['100116_00001'], 'pancreas_261': ['101547_00001'],
    'pancreas_262': ['101219_00001'], 'pancreas_265': ['100009_00001'], 'pancreas_266': ['102013_00001'], 'pancreas_267': ['100349_00001'], 'pancreas_268': ['101139_00001'],
    'pancreas_269': ['102082_00001'], 'pancreas_270': ['100875_00001'], 'pancreas_274': ['101123_00001'], 'pancreas_275': ['100796_00001'], 'pancreas_278': ['101815_00001'],
    'pancreas_279': ['101000_00001'], 'pancreas_280': ['101127_00001'], 'pancreas_284': ['102141_00001'], 'pancreas_286': ['101274_00001'], 'pancreas_289': ['100163_00001'],
    'pancreas_290': ['100205_00001', '100278_00001'], 'pancreas_291': ['100205_00001', '100278_00001'], 'pancreas_293': ['102128_00001'], 'pancreas_294': ['100267_00001'], 'pancreas_295': ['100463_00001'],
    'pancreas_296': ['101635_00001'], 'pancreas_297': ['100093_00001'], 'pancreas_298': ['100424_00001'], 'pancreas_299': ['100664_00001'], 'pancreas_302': ['101111_00001'],
    'pancreas_304': ['100418_00001'], 'pancreas_309': ['100368_00001'], 'pancreas_311': ['100056_00001'], 'pancreas_313': ['101266_00001'], 'pancreas_315': ['101931_00001'],
    'pancreas_316': ['100110_00001'], 'pancreas_323': ['100506_00001'], 'pancreas_326': ['102083_00001'], 'pancreas_333': ['100176_00001', '101555_00001'], 'pancreas_334': ['100976_00001'],
    'pancreas_336': ['101976_00001'], 'pancreas_339': ['102037_00001'], 'pancreas_343': ['101406_00001'], 'pancreas_344': ['101837_00001'], 'pancreas_345': ['101613_00001'],
    'pancreas_346': ['100995_00001'], 'pancreas_354': ['101969_00001'], 'pancreas_355': ['100722_00001'], 'pancreas_356': ['101021_00001'], 'pancreas_357': ['100403_00001'],
    'pancreas_358': ['101485_00001'], 'pancreas_361': ['101733_00001'], 'pancreas_362': ['100086_00001'], 'pancreas_364': ['100153_00001'], 'pancreas_365': ['100390_00001'],
    'pancreas_366': ['100768_00001'], 'pancreas_367': ['101748_00001'], 'pancreas_369': ['100176_00001', '101555_00001'], 'pancreas_370': ['101609_00001'], 'pancreas_372': ['101319_00001'],
    'pancreas_374': ['101138_00001'], 'pancreas_375': ['102176_00001'], 'pancreas_376': ['100325_00001'], 'pancreas_377': ['101450_00001'], 'pancreas_378': ['101700_00001'],
    'pancreas_379': ['102215_00001'], 'pancreas_380': ['102019_00001'], 'pancreas_385': ['100793_00001'], 'pancreas_386': ['100412_00001'], 'pancreas_387': ['101576_00001'],
    'pancreas_389': ['100396_00001'], 'pancreas_391': ['101526_00001'], 'pancreas_392': ['101681_00001'], 'pancreas_393': ['101288_00001'], 'pancreas_395': ['101567_00001'],
    'pancreas_398': ['100319_00001'], 'pancreas_399': ['100999_00001'], 'pancreas_400': ['101469_00001'], 'pancreas_401': ['102172_00001'], 'pancreas_402': ['100062_00001'],
    'pancreas_404': ['101239_00001'], 'pancreas_406': ['100693_00001'], 'pancreas_409': ['102155_00001'], 'pancreas_410': ['101604_00001'], 'pancreas_411': ['101086_00001'],
    'pancreas_412': ['100868_00001'], 'pancreas_413': ['101455_00001'], 'pancreas_414': ['100073_00001'], 'pancreas_415': ['101821_00001'], 'pancreas_416': ['101049_00001'],
    'pancreas_418': ['100282_00001'], 'pancreas_419': ['100108_00001'], 'pancreas_421': ['100601_00001']}
EVAL_FRAME = {}                                      # cohorts evaluated on a superset (cached) and then restricted
if CFG['msd_drop_overlap'] and 'external' in COHORTS:
    dev_ids = set(meta[meta.split.isin(['train', 'val'])].case_id.astype(str))
    leak = sorted(m for m, p in MSD_IN_PANORAMA.items() if set(p) & dev_ids)
    EVAL_FRAME['external'] = ext_df
    COHORTS['external'] = ext_df[~ext_df.case_id.astype(str).isin(leak)].reset_index(drop=True)
    MSD_OVERLAP = dict(in_panorama=len(set().union(*MSD_IN_PANORAMA.values())), removed=len(leak), kept=len(COHORTS['external']), cases=leak)
    v3_json(OUT / 'msd_overlap.json', MSD_OVERLAP)
    print(f"MSD external: PANORAMA contains {MSD_OVERLAP['in_panorama']} MSD copies · {len(leak)} MSD cases had a copy in our training/validation split "
          f"→ removed · {len(COHORTS['external'])} of {len(ext_df)} kept")
else:
    MSD_OVERLAP = dict(in_panorama=len(set().union(*MSD_IN_PANORAMA.values())), removed=0, kept=len(ext_df), cases=[])

# 2 · independent cohort from TCIA (public collections; no login)
if CFG['indep']:
    try: import pydicom
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pydicom'], check=True); import pydicom
    from skimage.draw import polygon as _polygon
    NBIA = 'https://services.cancerimagingarchive.net/nbia-api/services/v1'
    IND = DRIVE / 'proc' / 'cptac'
    for p in (IND / 'rt', IND / 'meta'): p.mkdir(parents=True, exist_ok=True)
    IND_SRC = {'CPTAC-PDA': dict(dataset='cptac_pda', pdac=True, lesion=r'^Pre-Dose,\s*PANCREAS\b'),
               'CPTAC-CCRCC': dict(dataset='cptac_ccrcc', pdac=False, lesion=r'^Pre-Dose,\s*(LEFT|RIGHT) KIDNEY\b')}

    def nbia_json(q, **params):
        for t in range(5):
            try:
                r = requests.get(f'{NBIA}/{q}', params=params, timeout=180); r.raise_for_status(); return r.json()
            except Exception as e:
                if t == 4: raise
                time.sleep(10 * (t + 1))

    def nbia_zip(uid, dst):
        dst = Path(dst)
        if dst.exists(): return dst
        dst.parent.mkdir(parents=True, exist_ok=True); tmp = dst.with_suffix('.part')
        for t in range(5):
            try:
                with requests.get(f'{NBIA}/getImage', params=dict(SeriesInstanceUID=uid), stream=True, timeout=600) as r:
                    r.raise_for_status()
                    with open(tmp, 'wb') as f:
                        for ch in r.iter_content(1 << 22): f.write(ch)
                with zipfile.ZipFile(tmp) as z:
                    if not any(n.lower().endswith('.dcm') for n in z.namelist()): raise RuntimeError('no DICOM in archive')
                os.replace(tmp, dst); return dst
            except Exception as e:
                tmp.unlink(missing_ok=True)
                if t == 4: raise
                time.sleep(15 * (t + 1))

    def rt_datasets(zp):
        with zipfile.ZipFile(zp) as z:
            return [pydicom.dcmread(io.BytesIO(z.read(n))) for n in z.namelist() if n.lower().endswith('.dcm')]

    def rt_ref_series(ds):
        return {str(se.SeriesInstanceUID) for fr in getattr(ds, 'ReferencedFrameOfReferenceSequence', [])
                for st in getattr(fr, 'RTReferencedStudySequence', []) for se in getattr(st, 'RTReferencedSeriesSequence', [])}

    def rt_label(img, zips):
        # Closed planar contours → tumor mask (value 2) on the CT grid; even-odd fill within each ROI (holes stay holes).
        lab = np.zeros(sitk.GetArrayViewFromImage(img).shape, np.uint8)
        for zp in zips:
            for ds in rt_datasets(zp):
                for roi in getattr(ds, 'ROIContourSequence', []):
                    m = np.zeros(lab.shape, bool)
                    for c in getattr(roi, 'ContourSequence', []):
                        if str(getattr(c, 'ContourGeometricType', '')).upper() != 'CLOSED_PLANAR': continue
                        pts = np.asarray(c.ContourData, float).reshape(-1, 3)
                        if len(pts) < 3: continue
                        ij = np.array([img.TransformPhysicalPointToContinuousIndex(tuple(map(float, p))) for p in pts])
                        k = int(round(float(np.median(ij[:, 2]))))
                        if not 0 <= k < lab.shape[0]: continue
                        rr, cc = _polygon(ij[:, 1], ij[:, 0], lab.shape[1:])
                        s = np.zeros(lab.shape[1:], bool); s[rr, cc] = True; m[k] ^= s
                    lab[m] = 2
        return lab

    # 2a · case index: per patient, the earliest baseline CT series referenced by a lesion annotation (cached on Drive)
    ind_idx_path = META / 'cptac_index.csv'
    if not ind_idx_path.exists():
        rows = []
        for col, spec in IND_SRC.items():
            rts = nbia_json('getSeries', Collection=col, Modality='RTSTRUCT')
            cts = {s['SeriesInstanceUID']: s for s in nbia_json('getSeries', Collection=col, Modality='CT')}
            pancreatic = {s['PatientID'] for s in rts if 'PANCREA' in str(s.get('SeriesDescription', '')).upper()}
            for s in tqdm([s for s in rts if re.match(spec['lesion'], str(s.get('SeriesDescription', '')), re.I)
                           and 'SEED' not in str(s.get('SeriesDescription', '')).upper()], desc=f'{col} · annotations'):
                if not spec['pdac'] and s['PatientID'] in pancreatic: continue        # controls: no pancreatic lesion at any time point
                zp = nbia_zip(s['SeriesInstanceUID'], IND / 'rt' / f"{s['SeriesInstanceUID']}.zip")
                for ref in set().union(*[rt_ref_series(d) for d in rt_datasets(zp)] or [set()]):
                    if ref in cts:
                        rows.append(dict(collection=col, dataset=spec['dataset'], patient_id=s['PatientID'], rt_uid=s['SeriesInstanceUID'],
                                         ct_uid=ref, study_date=str(cts[ref].get('StudyDate', '')), positive=spec['pdac']))
        pd.DataFrame(rows).to_csv(ind_idx_path, index=False)
    ind_idx = pd.read_csv(ind_idx_path, dtype=str)
    ind_idx['positive'] = ind_idx.positive.astype(str).str.lower().eq('true')
    cases = []
    for (ds_, pid), g in ind_idx.groupby(['dataset', 'patient_id']):
        g = g.assign(n=g.groupby('ct_uid').rt_uid.transform('nunique')).sort_values(['study_date', 'n'], ascending=[True, False])
        ct = g.ct_uid.iloc[0]
        cases.append(dict(case_id=f'{ds_}_{pid}', patient_id=pid, dataset=ds_, positive=bool(g.positive.iloc[0]), ct_uid=ct,
                          rt_uids=';'.join(sorted(set(g[g.ct_uid == ct].rt_uid)))))
    ind_sel = pd.DataFrame(cases)
    print(f"independent cohort candidates: {int(ind_sel.positive.sum())} CPTAC-PDA patients · {int((~ind_sel.positive).sum())} CPTAC-CCRCC controls")

    # 2b · download → tumor mask from the RTSTRUCT → the same automatic ROI as the confirmation cohort
    def cptac_prepare(r):
        cid = r['case_id']; mj = IND / 'meta' / f'{cid}.json'
        if not auto_pending('indep', cid): return
        tdir = TMP / 'cptac' / cid; shutil.rmtree(tdir, ignore_errors=True); (tdir / 'dcm').mkdir(parents=True)
        try:
            with zipfile.ZipFile(nbia_zip(r['ct_uid'], tdir / 'ct.zip')) as z: z.extractall(tdir / 'dcm')
            rd = sitk.ImageSeriesReader()
            files = rd.GetGDCMSeriesFileNames(str(tdir / 'dcm'), r['ct_uid'], False, True) or rd.GetGDCMSeriesFileNames(str(tdir / 'dcm'), '', False, True)
            if len(files) < 20: raise RuntimeError(f'only {len(files)} CT slices')
            rd.SetFileNames(files); img = rd.Execute()
            img = sitk.Cast(sitk.Clamp(img, sitk.sitkFloat32, -1024, 3071), sitk.sitkInt16)
            ip = tdir / 'ct.nii.gz'; sitk.WriteImage(img, str(ip))
            la = rt_label(img, [IND / 'rt' / f'{u}.zip' for u in r['rt_uids'].split(';')]) if r['positive'] else np.zeros(sitk.GetArrayViewFromImage(img).shape, np.uint8)
            lab = sitk.GetImageFromArray(la); lab.CopyInformation(img)
            vml_raw = float(np.prod(img.GetSpacing())) / 1000
            v3_json(mj, dict(ct_uid=r['ct_uid'], rt_uids=r['rt_uids'], tumor_ml=float((la == 2).sum()) * vml_raw, slices=int(img.GetSize()[2]),
                             spacing=[float(v) for v in img.GetSpacing()]))
            del img, la
        except Exception as e:
            js = AUTO / 'indep' / f'{cid}.json'; n = json.loads(js.read_text()).get('attempts', 1) + 1 if js.exists() else 1
            v3_json(js, dict(found=False, error=f'data: {str(e)[:250]}', data_error=True, attempts=n))
            print(f'CPTAC case failed (attempt {n}/{AUTO_TRIES}):', cid, e); shutil.rmtree(tdir, ignore_errors=True); free_ram(); return
        try: safe_auto(ip, lambda: lab, lambda a: (np.asarray(a) == 2).astype(np.uint8) * 2, AUTO / 'indep' / f'{cid}.npz')
        finally: shutil.rmtree(tdir, ignore_errors=True); free_ram()

    if not stage_done('indep'):
        for k in range(AUTO_TRIES):
            todo = [r for r in ind_sel.to_dict('records') if auto_pending('indep', r['case_id'])]
            if not todo: break
            pb = tqdm(todo, desc='independent cohort · CPTAC' + (f' · retry {k}' if k else ''))
            for r in pb: cptac_prepare(r); pb.set_postfix(ram=f'{psutil.virtual_memory().percent:.0f}%')
        left = [c for c in ind_sel.case_id if auto_pending('indep', c)]
        if left: raise RuntimeError(f'{len(left)} independent cases pending → rerun this cell')
        stage_mark('indep')

    # 2c · cohort frame: cases whose CT or annotation could not be read are excluded (data failures, identical for every model)
    irow, ind_excl = [], dict(data_error=[], empty_annotation=[])
    for r in ind_sel.itertuples():
        info = json.loads((AUTO / 'indep' / f'{r.case_id}.json').read_text()); mj = IND / 'meta' / f'{r.case_id}.json'
        if info.get('data_error') or not mj.exists(): ind_excl['data_error'].append(r.case_id); continue
        tml = json.loads(mj.read_text())['tumor_ml']
        if r.positive and tml / VML < 10: ind_excl['empty_annotation'].append(r.case_id); continue
        irow.append(dict(case_id=r.case_id, patient_id=r.patient_id, dataset=r.dataset, positive=bool(r.positive), lowc=False, bin='none',
                         dHU=np.nan, tumor_ml=tml if r.positive else 0.0, tumor_vox=tml / VML if r.positive else 0.0, split='indep'))
    indep_df = pd.DataFrame(irow)
    if set(indep_df.patient_id) & set(meta.patient_id.astype(str)) or set(indep_df.patient_id) & set(conf_df.patient_id.astype(str)):
        raise RuntimeError('independent patients overlap PANORAMA')
    COHORTS['indep'] = indep_df
    v3_json(OUT / 'indep_cohort.json', dict(n_pdac=int(indep_df.positive.sum()), n_control=int((~indep_df.positive).sum()), excluded=ind_excl))
    print(f"independent cohort: {int(indep_df.positive.sum())} PDAC + {int((~indep_df.positive).sum())} controls · excluded: "
          + ', '.join(f'{k} {len(v)}' for k, v in ind_excl.items()))
    il = []
    for r in indep_df.itertuples():
        info = json.loads((AUTO / 'indep' / f'{r.case_id}.json').read_text())
        il.append(dict(positive=r.positive, found=bool(info.get('found')), method=info.get('roi_method', 'none'), recall=info.get('tumor_recall', np.nan)))
    il = pd.DataFrame(il)
    ftable(pd.DataFrame([dict(cohort=CLAB['indep'], cases=len(il), fast_model=int((il.method == 'ts_fast').sum()), full_model=int((il.method == 'ts_full').sum()),
                              neighbouring_organs=int((il.method == 'ts_neighbours').sum()), localization_failures=int((~il.found).sum()),
                              tumor_recall_median=il[il.positive].recall.median(), tumor_fully_inside_pct=100 * (il[il.positive].recall >= .999).mean())]),
           'Stage F2 · Independent cohort · automatic ROI localization quality', 'indep_roi_quality', digits=2)

SOURCES = sorted({s for c in COHORTS for s in cohort_sources(c)}, key=['auto', 'gt'].index)
ftable(pd.DataFrame([dict(cohort=CLAB[c], cases=len(f), tumor_cases=int(f.positive.sum()), controls=int((~f.positive.astype(bool)).sum()),
                          patients=f.patient_id.nunique()) for c, f in COHORTS.items()]), 'Stage F2 · Evaluation cohorts', 'cohorts')
show_stages()