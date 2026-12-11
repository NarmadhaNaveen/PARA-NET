# ═════════════ STAGE 0 · DOWNLOAD · PREPROCESSING · VISUAL HELPERS ═════════════
import requests, psutil, ctypes
from types import SimpleNamespace

import SimpleITK as sitk
sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(2)
_LIBC = ctypes.CDLL('libc.so.6')

def _trimmed(fn):
    def w(x):
        try: return fn(x)
        finally: gc.collect(); _LIBC.malloc_trim(0)
    return w

def run_isolated(fn, items, workers=1, desc='', per_child=None):
    items = list(items)
    with ThreadPoolExecutor(workers) as ex:
        pb = tqdm(ex.map(_trimmed(fn), items), total=len(items), desc=desc)
        for i, res in enumerate(pb):
            if i % 5 == 0: pb.set_postfix(ram=f'{psutil.virtual_memory().percent:.0f}%')
            yield res

import gzip, nibabel as nib

def label_counts(path, chunk_mb=32):
    px = nib.load(str(path)).dataobj
    dt, off, slope, inter = np.dtype(px.dtype), int(px.offset), float(px.slope), float(px.inter)
    scale = np.isfinite(slope) and slope != 0 and (slope != 1 or inter != 0)
    step = max(1, (chunk_mb << 20) // dt.itemsize) * dt.itemsize; cnt = np.zeros(256, np.int64)
    with (gzip.open if str(path).endswith('.gz') else open)(str(path), 'rb') as f:
        f.read(off)
        while True:
            b = f.read(step)
            if not b: break
            a = np.frombuffer(b, dtype=dt, count=len(b) // dt.itemsize)
            if scale: a = a * slope + inter
            if a.dtype.kind == 'f': a = np.rint(a)
            cnt += np.bincount(np.clip(a, 0, 255).astype(np.uint8), minlength=256)
    return cnt

def http_download(url, dst, tries=8):
    dst = Path(dst); dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists(): return dst
    tmp = Path(str(dst) + '.part')
    for t in range(tries):
        try:
            pos = tmp.stat().st_size if tmp.exists() else 0
            hdr = {'Range': f'bytes={pos}-'} if pos else {}
            with requests.get(url, headers=hdr, stream=True, timeout=120) as r:
                if pos and r.status_code != 206:
                    tmp.unlink(missing_ok=True); continue
                r.raise_for_status()
                total = int(r.headers.get('Content-Length', 0)) + pos
                with open(tmp, 'ab') as f, tqdm(total=total, initial=pos, unit='B', unit_scale=True, desc=dst.name, leave=False) as pb:
                    for chunk in r.iter_content(1 << 22):
                        f.write(chunk); pb.update(len(chunk))
            tmp.rename(dst); return dst
        except Exception as e:
            print(f'retry {t + 1}/{tries}: {e}'); time.sleep(min(60, 5 * 2 ** t))
    raise RuntimeError(f'download failed: {url}')

def _resample(im, sp_xyz, interp, default):
    osz, osp = np.array(im.GetSize()), np.array(im.GetSpacing())
    nsz = [int(max(1, round(v))) for v in osz * osp / np.array(sp_xyz)]
    f = sitk.ResampleImageFilter()
    f.SetOutputSpacing(tuple(float(v) for v in sp_xyz)); f.SetSize(nsz)
    f.SetOutputDirection(im.GetDirection()); f.SetOutputOrigin(im.GetOrigin())
    f.SetInterpolator(interp); f.SetDefaultPixelValue(default)
    return f.Execute(im)

def remap_panorama(a):
    o = np.zeros(a.shape, np.uint8); o[np.isin(a, C.pano_pancreas_labels)] = 1; o[a == C.pano_pdac_label] = 2; return o

def remap_msd(a):
    o = np.zeros(a.shape, np.uint8); o[a == 1] = 1; o[a == 2] = 2; return o

def tumor_ring(lab, sp=None):
    sp = sp or C.spacing; t = np.asarray(lab) == 2; p = np.asarray(lab) == 1
    if t.sum() < 10: return t, np.zeros_like(t)
    d = ndi.distance_transform_edt(~t, sampling=sp)
    ring = p & (d > 5) & (d <= 10)
    if ring.sum() < 20: ring = p & (d > 2) & (d <= 20)
    if ring.sum() < 20: ring = p.copy()
    core = ndi.binary_erosion(t)
    return (core if core.sum() >= 10 else t), ring

def soft_ring_values(img, ring):
    rv = np.asarray(img)[ring].astype(np.float32); s = rv[(rv > 20) & (rv < 300)]
    return s if len(s) >= 20 else rv

def contrast_stats(img, lab):
    t = lab == 2; r = dict(tumor_vox=int(t.sum()), panc_vox=int((lab > 0).sum()))
    vml = float(np.prod(C.spacing)) / 1000
    if t.sum() < 10:
        p = lab == 1
        r.update(dHU=float('nan'), cnr=float('nan'), t_mean=float('nan'),
                 p_mean=float(img[p].mean()) if p.any() else float('nan'), tumor_ml=0.0)
        return r
    core, ring = tumor_ring(lab)
    tv, rv = img[core].astype(np.float32), soft_ring_values(img, ring)
    tm, pm, ps = float(np.median(tv)), float(np.median(rv)), float(rv.std()) + 1e-6
    r.update(dHU=tm - pm, cnr=abs(tm - pm) / ps, t_mean=tm, p_mean=pm, tumor_ml=float(t.sum()) * vml)
    return r

def process_case(img_path, lab_src, remap, out_npz):
    out_npz = Path(out_npz); js = out_npz.with_suffix('.json')
    if js.exists():
        st = json.loads(js.read_text())
        if st.get('skip') or out_npz.exists(): return None if st.get('skip') else st
    img = sitk.ReadImage(str(img_path), sitk.sitkInt16)
    lab = lab_src() if callable(lab_src) else (lab_src if isinstance(lab_src, sitk.Image) else sitk.ReadImage(str(lab_src), sitk.sitkUInt8))
    lab = sitk.Resample(lab, img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    la = remap(sitk.GetArrayViewFromImage(lab)); del lab
    if la.max() == 0:
        js.write_text(json.dumps({'skip': True})); return None
    zz, yy, xx = np.nonzero(la)
    sp = np.array(img.GetSpacing()); m = np.ceil(C.roi_margin_mm / sp).astype(int)
    lo = np.maximum(np.array([xx.min(), yy.min(), zz.min()]) - m, 0)
    hi = np.minimum(np.array([xx.max(), yy.max(), zz.max()]) + m + 1, np.array(img.GetSize()))
    lab2 = sitk.GetImageFromArray(la); lab2.CopyInformation(img); del la
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    imc, lbc = sitk.DICOMOrient(sitk.Cast(img[sl], sitk.sitkFloat32), 'LPS'), sitk.DICOMOrient(lab2[sl], 'LPS')
    del img, lab2
    sp_xyz = tuple(C.spacing[::-1])
    a = sitk.GetArrayFromImage(_resample(imc, sp_xyz, sitk.sitkLinear, -1024.0))
    b = sitk.GetArrayFromImage(_resample(lbc, sp_xyz, sitk.sitkNearestNeighbor, 0)).astype(np.uint8)
    a = np.clip(np.round(a), *C.hu_clip).astype(np.int16)
    np.savez_compressed(out_npz, img=a, lab=b)
    st = contrast_stats(a, b); st['shape'] = [int(v) for v in a.shape]
    js.write_text(json.dumps(st)); return st

def load_npz(r):
    with np.load((PROC_P if r.dataset == 'panorama' else PROC_M) / f'{r.case_id}.npz') as z:
        return z['img'], z['lab']

def tumor_slice(lab):
    a = (np.asarray(lab) == 2).sum((1, 2))
    if a.max() == 0: a = (np.asarray(lab) >= 1).sum((1, 2))
    return int(a.argmax())

def zoom_box(m2d, size=96):
    m2d = np.asarray(m2d)
    ys, xs = np.nonzero(m2d == 2) if (m2d == 2).any() else np.nonzero(m2d >= 1)
    cy, cx = (int(ys.mean()), int(xs.mean())) if len(ys) else (m2d.shape[0] // 2, m2d.shape[1] // 2)
    y0 = int(np.clip(cy - size // 2, 0, max(0, m2d.shape[0] - size)))
    x0 = int(np.clip(cx - size // 2, 0, max(0, m2d.shape[1] - size)))
    return slice(y0, y0 + size), slice(x0, x0 + size)

def overlay(ax, img2d, lab2d=None, pred2d=None, title='', box=None, raw=False, cmap='gray', vmin=None, vmax=None,
            pred_color=None):
    im = np.asarray(img2d, np.float32) if raw else win(img2d)
    if box is not None:
        im = im[box]
        lab2d = None if lab2d is None else np.asarray(lab2d)[box]
        pred2d = None if pred2d is None else np.asarray(pred2d)[box]
    ax.imshow(im, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='bilinear')
    if lab2d is not None:
        if (lab2d >= 1).any(): ax.contour((lab2d >= 1).astype(float), [0.5], colors=[CONT['panc']], linewidths=0.9)
        if (lab2d == 2).any(): ax.contour((lab2d == 2).astype(float), [0.5], colors=[CONT['tumor']], linewidths=1.7)
    if pred2d is not None and np.asarray(pred2d).any():
        ax.contour((np.asarray(pred2d) > 0).astype(float), [0.5], colors=[pred_color or CONT['prop']], linewidths=1.7,
                   linestyles='--')
    ax.set_title(title, fontsize=9.5); ax.axis('off')

def cohen_d(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    s = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / max(1, len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / (s + 1e-8))

CONTOUR_LEGEND = [Patch(ec=CONT['panc'], fc='none', lw=2, label='pancreas (GT)'), Patch(ec=CONT['tumor'], fc='none', lw=2, label='tumor (GT)'),
                  Patch(ec=CONT['base'], fc='none', lw=2, ls='--', label='baseline'), Patch(ec=CONT['prop'], fc='none', lw=2, ls='--', label='proposed')]
print('helpers ready ✓')