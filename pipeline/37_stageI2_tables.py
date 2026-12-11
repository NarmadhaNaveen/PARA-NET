# ═════════════ STAGE I2 · ADDITIONAL TABLES · COHORT CHARACTERISTICS · SUBGROUPS · COMPUTATIONAL COST ═════════════
_miss = [v for v in ("EV", "COHORTS", "ORDER", "PRIMARY") if v not in globals()]
if _miss:
    raise RuntimeError(f"Missing {_miss}: run Stages G (protocol), H (evaluation) and I (statistics) first, or Runtime ▸ Run before on this cell.")
import re, time, threading, subprocess
TRIO = [PROPOSED, ABLATION, 'nnunet']
def eq_diam(ml): return (6 * np.asarray(ml, float) / np.pi) ** (1 / 3)
def med_iqr(s, d=1):
    s = pd.Series(s, dtype=float).dropna()
    return '—' if not len(s) else f'{s.median():.{d}f} [{s.quantile(.25):.{d}f}–{s.quantile(.75):.{d}f}]'
def n_pct(m):
    m = pd.Series(m).dropna().astype(bool)
    return '—' if not len(m) else f'{int(m.sum())} ({100 * m.mean():.0f}%)'
def in_keys(fr, keys): return np.array([k in keys for k in zip(fr.dataset.astype(str), fr.case_id.astype(str))])

CLIN = None
_cf = sorted([*RAW.rglob('clinical_information*.xlsx'), *RAW.rglob('clinical_information*.csv')]) if RAW.exists() else []
if _cf:
    _c = pd.read_excel(_cf[0]) if _cf[0].suffix == '.xlsx' else pd.read_csv(_cf[0])
    _col = lambda pat: next((c for c in _c.columns if re.fullmatch(pat, str(c).strip().lower())), None)
    _pid, _age, _sex = _col(r'patient_?id'), _col(r'(patient_)?age(_years)?'), _col(r'(patient_)?(sex|gender)')
    if _pid and _age and _sex:
        CLIN = _c.rename(columns={_pid: 'patient_id', _age: 'age', _sex: 'sex'})[['patient_id', 'age', 'sex']]
        CLIN['patient_id'] = CLIN.patient_id.astype(str); CLIN = CLIN.drop_duplicates('patient_id').set_index('patient_id')
print('clinical information:', _cf[0].name if CLIN is not None else 'not found or columns not recognised (age and sex left out)')

char_cohorts = [('Development · training', train_df), ('Development · validation', val_df)] + [(CLAB[c], COHORTS[c]) for c in COHORTS]
char_rows = []
for name, df in char_cohorts:
    pos = df.positive.astype(bool); t = df[pos]; d = eq_diam(t.tumor_ml)
    row = {'Cohort': name, 'Cases': len(df), 'Patients': df.patient_id.nunique(), 'PDAC': int(pos.sum()), 'Controls': int((~pos).sum())}
    if CLIN is not None:
        pa = df.patient_id.astype(str).map(CLIN.age); px_ = df.patient_id.astype(str).map(CLIN.sex)
        row['Age, years · median [IQR]'] = med_iqr(pd.to_numeric(pa, errors='coerce'), 0) if pa.notna().any() else '—'
        row['Female · n (%)'] = n_pct(px_.dropna().astype(str).str.strip().str.lower().str.startswith('f')) if px_.notna().any() else '—'
        row['Clinical data available · n'] = int(pa.notna().sum())
    row['Tumour volume, mL · median [IQR]'] = med_iqr(t.tumor_ml, 1)
    row['Equivalent tumour diameter, cm · median [IQR]'] = med_iqr(d, 1)
    row['Tumour < 2 cm · n (%)'] = n_pct(d < 2) if len(t) else '—'
    has_hu = t.dHU.notna().any()
    row['Tumour ΔHU · median [IQR]'] = med_iqr(t.dHU, 0) if has_hu else '—'
    row[f'Low contrast (|ΔHU| ≤ {C.lowc_T:.0f} HU) · n (%)'] = n_pct(t.lowc) if has_hu else '—'
    char_rows.append(row)
CHAR = pd.DataFrame(char_rows)
CHAR.to_csv(TAB / 'cohort_characteristics.csv', index=False)
ftable(CHAR.set_index('Cohort').T.reset_index().rename(columns={'index': 'Characteristic'}), 'Cohort characteristics', 'cohort_characteristics')
print('training-split datasets:', train_df.dataset.value_counts().to_dict(), '· validation:', val_df.dataset.value_counts().to_dict())

sub_rows = []
for c, s in ORDER:
    FF = {f: family_frame(f, c, s, EV) for f in TRIO}
    base = FF[PROPOSED]; pos = base.positive.astype(bool).to_numpy(); d = eq_diam(base.tumor_ml)
    lowc = base.lowc.astype(bool).to_numpy(); has_hu = base.dHU.notna().to_numpy()
    groups = [(f'Low contrast (|ΔHU| ≤ {C.lowc_T:.0f} HU)', pos & lowc & has_hu), (f'High contrast (|ΔHU| > {C.lowc_T:.0f} HU)', pos & ~lowc & has_hu),
              ('Tumour < 2 cm', pos & (d < 2)), ('Tumour ≥ 2 cm', pos & (d >= 2))]
    for g, m in groups:
        if m.sum() < 5: continue
        keys = set(zip(base.dataset[m].astype(str), base.case_id[m].astype(str)))
        sel = {f: FF[f][in_keys(FF[f], keys)] for f in TRIO}
        row = dict(cohort=c, source=s, subgroup=g, n_pdac=int(m.sum()))
        for f in TRIO: row[f'dice_{f}'] = float(sel[f].dice_tumor.mean())
        for ref in (ABLATION, 'nnunet'):
            dd = v3_paired_dice(sel[PROPOSED], sel[ref], repeats=CFG['boots'])
            row[f'delta_vs_{ref}'] = ci(dd['mean_delta'], dd['delta_CI_low'], dd['delta_CI_high'], 3)
        if (~pos).any():
            row['n_control'] = int((~pos).sum())
            for f in TRIO:
                fr = FF[f]; use = in_keys(fr, keys) | ~fr.positive.astype(bool).to_numpy()
                row[f'auc_{f}'] = float(roc_auc_score(fr.positive.astype(bool)[use], fr.score[use]))
        sub_rows.append(row)
SUBG = pd.DataFrame(sub_rows)
SUBG.to_csv(TAB / 'subgroups.csv', index=False)
ftable(SUBG.assign(cohort=SUBG.cohort.map(CLAB), source=SUBG.source.map(SLAB)), 'Subgroups: tumour contrast and tumour size', 'subgroups', digits=3)

N_TIME = 10
class GpuPeak:
    def _used(s):
        o = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()
        return int(o[0]) if o else 0
    def __enter__(s):
        gc.collect(); torch.cuda.empty_cache(); s.base, s.peak, s.stop = s._used(), 0, threading.Event()
        def run():
            while not s.stop.is_set(): s.peak = max(s.peak, s._used()); time.sleep(.2)
        s.t = threading.Thread(target=run, daemon=True); s.t.start(); return s
    def __exit__(s, *a): s.stop.set(); s.t.join()
def n_params(key):
    if is_nnu(key):
        o = torch.load(ckpt_of(key), map_location='cpu', weights_only=False)['network_weights']
        return sum(v.numel() for v in o.values() if torch.is_tensor(v)) / 1e6
    m = load_torch(key); n = sum(p.numel() for p in m.parameters()) / 1e6; del m; gc.collect(); torch.cuda.empty_cache(); return n
t_rows = list(COHORTS[PRIMARY['cohort']].itertuples())[:N_TIME]
cost = []
for f in FAMILIES:
    k = model_keys(f)[0]
    if is_nnu(k) and NNU_MODELS[f].get('ra'):
        shutil.rmtree(TMP / 'nnu_refc' / f"{PRIMARY['cohort']}_{PRIMARY['source']}", ignore_errors=True)
    stream = (nnunet_stream(t_rows, PRIMARY['cohort'], PRIMARY['source'], k) if is_nnu(k)
              else torch_stream(k, t_rows, PRIMARY['cohort'], PRIMARY['source']))
    with GpuPeak() as gp:
        t0 = time.time(); n_ok = sum(1 for _r, prob, _l, _o in stream if prob is not None); torch.cuda.synchronize(); sec = time.time() - t0
    cost.append({'Model': fname(f), 'Parameters (M)': round(n_params(k), 2), 'Inference time per case (s)': round(sec / len(t_rows), 1),
                 'Peak GPU memory (GB)': round((gp.peak - gp.base) / 1024, 1), 'Two-pass (RA reference)': 'yes' if NNU_MODELS.get(f, {}).get('ra') else 'no',
                 'Cases timed': len(t_rows), 'Cases predicted': n_ok})
COST = pd.DataFrame(cost)
COST.to_csv(TAB / 'compute_cost.csv', index=False)
ftable(COST, f"Computational cost · {torch.cuda.get_device_name()} · {N_TIME} {CLAB[PRIMARY['cohort']]} cases, {SLAB[PRIMARY['source']]}", 'compute_cost', digits=2)
stage_mark('tables_extra'); show_stages()