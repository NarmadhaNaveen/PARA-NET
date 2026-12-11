# ═════════════ STAGE 4 · METADATA · CONTRAST BINS · PATIENT-LEVEL SPLIT ═════════════
def _prep(df):
    df = df.copy(); df['positive'] = df.tumor_vox >= 10
    df['bin'] = [hu_bin(d) if p else 'none' for d, p in zip(df.dHU, df.positive)]
    df['lowc'] = df.positive & (df.dHU.abs() <= C.lowc_T)
    return df

split_path = META / 'split.csv'
if not done('split'):
    pano = _prep(pd.read_csv(META / 'panorama_cases.csv', dtype={'case_id': str, 'patient_id': str}))
    msd = _prep(pd.read_csv(META / 'msd_cases.csv', dtype={'case_id': str, 'patient_id': str}))
    rng = np.random.default_rng(C.seed)
    pt = pano.groupby('patient_id').agg(pos=('positive', 'max'), lowc=('lowc', 'max')).reset_index()
    assign = {}
    for _, g in pt.groupby(['pos', 'lowc']):
        ids = g.patient_id.values.copy(); rng.shuffle(ids); n = len(ids)
        a = int(round(C.split[0] * n)); b = a + int(round(C.split[1] * n))
        for i, p in enumerate(ids): assign[p] = 'train' if i < a else ('val' if i < b else 'test')
    pano['split'] = pano.patient_id.map(assign); msd['split'] = 'external'
    pd.concat([pano, msd]).to_csv(split_path, index=False); mark('split')

if not done('stats_v2'):
    meta0 = pd.read_csv(split_path, dtype={'case_id': str, 'patient_id': str})
    res = list(run_isolated(lambda r: contrast_stats(*load_npz(SimpleNamespace(**r))), meta0.to_dict('records'),
                            workers=2, desc='robust contrast stats (median, soft-tissue ring)'))
    for k in ['dHU', 'cnr', 't_mean', 'p_mean']: meta0[k] = [s[k] for s in res]
    _prep(meta0).to_csv(split_path, index=False); mark('stats_v2')

meta = pd.read_csv(split_path, dtype={'case_id': str, 'patient_id': str})
meta['positive'] = meta.positive.astype(bool); meta['lowc'] = meta.lowc.astype(bool)
train_df, val_df = meta[meta.split == 'train'].reset_index(drop=True), meta[meta.split == 'val'].reset_index(drop=True)
test_df, ext_df = meta[meta.split == 'test'].reset_index(drop=True), meta[meta.split == 'external'].reset_index(drop=True)

tab = pd.crosstab(meta.split, meta.bin).reindex(['train', 'val', 'test', 'external']).reindex(columns=BINS + ['none'], fill_value=0)
fig = go.Figure()
for b in BINS + ['none']:
    fig.add_trace(go.Bar(x=tab.index, y=tab[b], name=b if b != 'none' else 'no tumor',
                         marker_color=BIN_COL.get(b, PAL['grid']), text=tab[b], textposition='inside'))
fig.update_layout(barmode='stack', title='Patient-level split · cases by contrast bin', height=430, yaxis_title='cases')
save(fig, '04_split')
show_table(tab.assign(total=tab.sum(1)).reset_index().rename(columns={'split': 'split', 'none': 'no tumor'}),
           'Stage 4 · Patient-level split by contrast bin', grad=BINS + ['no tumor'])