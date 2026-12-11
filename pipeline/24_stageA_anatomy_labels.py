# ═════════════ STAGE A · ANATOMY LABELS (alignment-verified, resumable per case) ═════════════
if "AUXP" not in globals():
    raise RuntimeError("Run the cell 'SETUP · CONFIGURATION · PATHS · STATE · HELPERS' above first (or Runtime ▸ Run before), then this cell.")
sel_lab = sel.set_index('case_id')[['auto', 'manual']]

def build_anatomy(r):
    out, js = AUXP / f'{r.case_id}.npz', AUXP / f'{r.case_id}.json'
    if js.exists(): return json.loads(js.read_text())
    row = SimpleNamespace(case_id=r.case_id, **sel_lab.loc[r.case_id].to_dict())
    lab = load_pano_label(row); full = sitk.GetArrayFromImage(lab).astype(np.uint8)
    la = remap_panorama(full)
    if la.max() == 0: info = dict(ok=False, reason='empty'); v3_json(js, info); return info
    zz, yy, xx = np.nonzero(la)
    sp = np.array(lab.GetSpacing()); m = np.ceil(C.roi_margin_mm / sp).astype(int)
    lo = np.maximum(np.array([xx.min(), yy.min(), zz.min()]) - m, 0)
    hi = np.minimum(np.array([xx.max(), yy.max(), zz.max()]) + m + 1, np.array(lab.GetSize()))
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi)); sp_xyz = tuple(C.spacing[::-1])
    def prep(a):
        im = sitk.GetImageFromArray(a); im.CopyInformation(lab)
        return sitk.GetArrayFromImage(_resample(sitk.DICOMOrient(im[sl], 'LPS'), sp_xyz, sitk.sitkNearestNeighbor, 0)).astype(np.uint8)
    rebuilt, anat = prep(la), prep(full)
    with np.load(PROC_P / f'{r.case_id}.npz') as z: stored = z['lab']
    ok = rebuilt.shape == stored.shape and np.array_equal(rebuilt, stored)
    info = dict(ok=bool(ok), reason='' if ok else 'geometry mismatch', shape=list(anat.shape),
                **{k: int((anat == v).sum()) for k, v in CFG['anat_labels'].items()})
    if ok: np.savez_compressed(out, anat=anat)
    v3_json(js, info); return info

dev_pano = pd.concat([train_df, val_df]); dev_pano = dev_pano[dev_pano.dataset == 'panorama']
ANAT = {r.case_id: info for r, info in zip(dev_pano.itertuples(),
        run_isolated(build_anatomy, list(dev_pano.itertuples()), workers=2, desc='anatomy labels'))}

def anat_cache_path(r): return ANAT_CACHE / f'{r.case_id}.npy'
def _cache_anat(r):
    dst = anat_cache_path(r)
    if dst.exists() or not ANAT[r.case_id].get('ok'): return
    with np.load(AUXP / f'{r.case_id}.npz') as z: a = z['anat']
    pads = [(max(0, p - s) // 2, max(0, p - s) - max(0, p - s) // 2) for p, s in zip(C.patch, a.shape)]
    if any(x for pr in pads for x in pr): a = np.pad(a, pads, constant_values=0)   # same padding as the image cache
    tmp = str(dst)[:-4] + '.tmp.npy'; np.save(tmp, a); os.replace(tmp, dst)
with ThreadPoolExecutor(4) as ex: list(tqdm(ex.map(_cache_anat, dev_pano.itertuples()), total=len(dev_pano), desc='anatomy cache'))
for r in dev_pano.itertuples():
    if ANAT[r.case_id].get('ok'):
        a, (img, _) = np.load(anat_cache_path(r), mmap_mode='r'), load_case(r)
        if a.shape != img.shape: raise RuntimeError(f'{r.case_id}: anatomy cache shape {a.shape} != image cache {img.shape}')
stage_mark('anat')

av = pd.DataFrame([dict(case_id=k, **v) for k, v in ANAT.items()])
summary = dict(cases=len(av), verified=int(av.ok.sum()), excluded=int((~av.ok).sum()))
summary.update({f'{k} present (%)': 100 * float((av.loc[av.ok, k] > 0).mean()) for k in CFG['anat_labels']})
ftable(pd.DataFrame([summary]), 'Stage A · Anatomy labels: alignment check and structure coverage (development cases)', 'anatomy_coverage', digits=1)


vox_ml = float(np.prod(C.spacing)) / 1000
avg = av[av.ok].merge(dev_pano[['case_id', 'positive']], on='case_id', how='left')
avg['group'] = np.where(avg.positive, 'PDAC', 'no PDAC')
cov = pd.concat([avg.groupby('group')[k].apply(lambda s: 100 * float((s > 0).mean())).rename('pct').reset_index().assign(structure=k)
                 for k in CFG['anat_labels']])
vol = pd.concat([avg.loc[avg[k] > 0, ['group']].assign(structure=k, ml=avg.loc[avg[k] > 0, k] * vox_ml) for k in CFG['anat_labels']])
GCOL = {'PDAC': PAL['base'], 'no PDAC': PAL['prop']}
fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
sns.barplot(data=cov, x='structure', y='pct', hue='group', palette=GCOL, ax=ax[0], order=list(CFG['anat_labels']), hue_order=list(GCOL))
for c_ in ax[0].containers: ax[0].bar_label(c_, fmt='%.0f', fontsize=8)
ax[0].set(ylabel='cases with structure labelled (%)', xlabel='', ylim=(0, 108), title='Structure coverage')
sns.boxplot(data=vol, x='structure', y='ml', hue='group', palette=GCOL, ax=ax[1], order=list(CFG['anat_labels']), hue_order=list(GCOL),
            showfliers=False)
sns.stripplot(data=vol, x='structure', y='ml', hue='group', palette=GCOL, ax=ax[1], order=list(CFG['anat_labels']), hue_order=list(GCOL),
              dodge=True, size=2, alpha=.35, legend=False)
ax[1].set_yscale('log'); ax[1].set(ylabel='labelled volume in ROI (mL, log)', xlabel='', title='Structure volume')
fig.suptitle(f'Stage A · Automatic anatomy labels on {len(avg)} verified development cases '
             f'({int(avg.positive.sum())} PDAC · {int((~avg.positive).sum())} no PDAC)', fontsize=14, fontweight='bold', y=1.03)
fsave(fig, 'figA_anatomy_coverage')

ex = train_df[train_df.positive & train_df.case_id.map(lambda c: ANAT.get(c, {}).get('ok', False))]
ex = ex.assign(absd=ex.dHU.abs()).sort_values('absd').head(3)
from matplotlib.colors import to_rgba
SC = dict(pancreas='#FFD60A', tumor='#FF4FD8', duct='#FF9F1C', cbd='#7CFC00', vein='#4895EF', artery='#E63946')
SC_NAME = dict(pancreas='pancreas', tumor='tumour', duct='pancreatic duct', cbd='common bile duct', vein='vein', artery='artery')
MIP_W, MIP_MM = (-50, 450), 10.0

def _draw(ax, m, c, lw=1.6, ls='-', fill=0.0):
    m = np.asarray(m, bool)
    if not m.any(): return
    if fill: ax.contourf(m.astype(float), [.5, 1.5], colors=[c], alpha=fill)
    ax.contour(m.astype(float), [.5], colors=[c], linewidths=lw, linestyles=ls)

def _rng(m1d, pad, n):
    i = np.flatnonzero(m1d)
    return (0, n) if not len(i) else (max(0, int(i[0]) - pad), min(n, int(i[-1]) + pad + 1))

H = 5 * len(ex); fig, axes = plt.subplots(len(ex), 4, figsize=(21, H), squeeze=False)
asp = C.spacing[0] / C.spacing[2]
for i, r in enumerate(ex.itertuples()):
    img, lab = load_case(r, mmap=False); a = np.load(anat_cache_path(r)); z = tumor_slice(lab); box = zoom_box(lab[z], 128)
    panc, tum = lab >= 1, lab == 2
    mk = {k: a == v for k, v in CFG['anat_labels'].items()}
    roi = panc | mk['duct'] | mk['cbd']; Z, Y, X = img.shape
    z0, z1 = _rng(panc.any((1, 2)), 2, Z); zc0, zc1 = _rng(roi.any((1, 2)), 6, Z)
    y0, y1 = _rng(roi.any((0, 2)), 12, Y); x0, x1 = _rng(roi.any((0, 1)), 12, X)
    near = ndi.distance_transform_edt(~roi, sampling=C.spacing) <= MIP_MM
    vol_ = np.where(near, img, -1000)
    overlay(axes[i, 0], img[z], title=f'{r.case_id} · CT · ΔHU {r.dHU:+.0f} ({r.bin})', box=box)
    _draw(axes[i, 0], panc[z][box], SC['pancreas'], lw=1.1)
    _draw(axes[i, 0], tum[z][box], SC['tumor'], lw=2.2, fill=.18)
    overlay(axes[i, 1], img[z], title='Secondary-sign anatomy (automatic labels)', box=box)
    for k in ('vein', 'artery', 'duct', 'cbd'): _draw(axes[i, 1], mk[k][z][box], SC[k], lw=1.6, fill=.28)
    _draw(axes[i, 1], tum[z][box], SC['tumor'], lw=2.2, ls='--')
    s3 = np.s_[z0:z1, y0:y1, x0:x1]
    axes[i, 2].imshow(win(vol_[s3].max(0), *MIP_W), cmap='gray')
    for k, m_, lw, fl in [('pancreas', panc, 1.0, 0), ('duct', mk['duct'], 1.7, .25), ('cbd', mk['cbd'], 1.7, .25), ('tumor', tum, 2.2, .2)]:
        _draw(axes[i, 2], m_[s3].max(0), SC[k], lw=lw, fill=fl)
    axes[i, 2].set_title(f'Axial MIP · duct on {int(mk["duct"].any((1, 2)).sum())} slices\nwithin {MIP_MM:.0f} mm of pancreas + ducts', fontsize=9.5)
    axes[i, 2].axis('off')
    c3 = np.s_[zc0:zc1, y0:y1, x0:x1]
    axes[i, 3].imshow(win(vol_[c3].max(1), *MIP_W), cmap='gray', origin='lower', aspect=asp)
    for k, m_, lw, fl in [('pancreas', panc, 1.0, 0), ('duct', mk['duct'], 1.7, .25), ('cbd', mk['cbd'], 1.7, .25), ('tumor', tum, 2.2, .2)]:
        _draw(axes[i, 3], m_[c3].max(1), SC[k], lw=lw, fill=fl)
    axes[i, 3].set_title(f'Coronal MIP · superior up\nwithin {MIP_MM:.0f} mm of pancreas + ducts', fontsize=9.5); axes[i, 3].axis('off')
fig.subplots_adjust(top=1 - 1.1 / H, hspace=0.15, wspace=0.05)
fig.legend(handles=[Patch(ec=c, fc=to_rgba(c, .3), lw=2, label=SC_NAME[k]) for k, c in SC.items()],
           loc='upper center', ncol=6, bbox_to_anchor=(.5, 1 - 0.45 / H), fontsize=10, frameon=False)
fig.suptitle('Stage A · Lowest-contrast training tumours with their secondary-sign anatomy', fontsize=15, fontweight='bold', y=1 - 0.12 / H)
fsave(fig, 'figA_anatomy')
show_stages()