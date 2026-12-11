# ═════════════ STAGE 5 · LOCAL FAST CACHE (Drive npz → local mmap) ═════════════
def cache_paths(r):
    b = str(CACHE / r.dataset / r.case_id); return Path(b + '_img.npy'), Path(b + '_lab.npy')

def _pad_min(a, b):
    pads = [(max(0, p - s) // 2, max(0, p - s) - max(0, p - s) // 2) for p, s in zip(C.patch, a.shape)]
    if any(x for pr in pads for x in pr):
        a = np.pad(a, pads, constant_values=-1024); b = np.pad(b, pads, constant_values=0)
    return a, b

def _cache(r):
    ip, lp = cache_paths(r)
    if ip.exists() and lp.exists(): return
    ip.parent.mkdir(parents=True, exist_ok=True)
    a, b = _pad_min(*load_npz(r))
    for arr, dst in [(a, ip), (b, lp)]:
        tmp = str(dst)[:-4] + '.tmp.npy'; np.save(tmp, arr); os.replace(tmp, dst)

def load_case(r, mmap=True):
    ip, lp = cache_paths(r); mode = 'r' if mmap else None
    return np.load(ip, mmap_mode=mode), np.load(lp, mmap_mode=mode)

COORDS = {}
def build_coords(df):
    def _f(r):
        k = (r.dataset, r.case_id)
        if k in COORDS: return
        _, lab = load_case(r, mmap=False); rs = np.random.default_rng(0)
        t, p = np.argwhere(lab == 2), np.argwhere(lab >= 1)
        if len(t) > 3000: t = t[rs.choice(len(t), 3000, replace=False)]
        if len(p) > 6000: p = p[rs.choice(len(p), 6000, replace=False)]
        COORDS[k] = (t.astype(np.int16), p.astype(np.int16))
    with ThreadPoolExecutor(4) as ex: list(tqdm(ex.map(_f, df.itertuples()), total=len(df), desc='voxel index', leave=False))

with ThreadPoolExecutor(4) as ex: list(tqdm(ex.map(_cache, meta.itertuples()), total=len(meta), desc='local cache'))
build_coords(meta)
du = shutil.disk_usage(str(LOCAL))
sizes = meta.apply(lambda r: sum(p.stat().st_size for p in cache_paths(r)) / 2 ** 20, axis=1)
fig = make_subplots(1, 2, specs=[[{'type': 'domain'}, {'type': 'xy'}]], subplot_titles=['Local disk', 'Cached ROI size (MB)'])
fig.add_trace(go.Pie(labels=['used', 'free'], values=[du.used, du.free], hole=.65, marker=dict(colors=[PAL['pur'], PAL['grid']])), 1, 1)
fig.add_trace(go.Histogram(x=sizes, nbinsx=40, marker_color=PAL['prop']), 1, 2)
fig.update_layout(title=f'Local cache ready · {len(meta)} ROIs · {sizes.sum() / 1024:.1f} GB', height=360, showlegend=False)
save(fig, '09_cache')
show_table(pd.DataFrame([{'ROIs cached': len(meta), 'total GB': sizes.sum() / 1024, 'median MB / ROI': sizes.median(),
                          'disk free GB': du.free / 2 ** 30, 'voxel indices built': len(COORDS)}]), 'Stage 5 · Local cache', digits=2)