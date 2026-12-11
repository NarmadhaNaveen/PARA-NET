# Patch/synthesis helpers (no texture bank is built or used).
BANK = []
def crop3(a, c, size, pad):
    c, size = np.asarray(c, int), np.asarray(size, int); out = np.full(tuple(size), pad, dtype=a.dtype)
    lo = c - size // 2; hi = lo + size
    s0, s1 = np.maximum(lo, 0), np.minimum(hi, a.shape); d0 = s0 - lo; d1 = d0 + (s1 - s0)
    out[tuple(slice(x, y) for x, y in zip(d0, d1))] = a[tuple(slice(x, y) for x, y in zip(s0, s1))]
    return out

def _fit(a, shape):
    out = np.zeros(shape, a.dtype); sl = tuple(slice(0, min(x, y)) for x, y in zip(a.shape, shape)); out[sl] = a[sl]; return out

def _texture_field(shape, rng):
    if BANK and rng.random() < 0.85:
        res, msk = BANK[rng.integers(len(BANK))]; res = res.astype(np.float32); vals = res[msk]
        fld = res.copy(); fld[~msk] = rng.choice(vals, size=int((~msk).sum()))
        fld = _fit(ndi.zoom(fld, [t / s for t, s in zip(shape, fld.shape)], order=1), shape)
        for ax in range(3):
            if rng.random() < .5: fld = np.flip(fld, ax)
        return fld * rng.uniform(0.8, 1.2)
    fld = ndi.gaussian_filter(rng.standard_normal(shape), 1.0)
    return (fld / (fld.std() + 1e-6) * 12.0).astype(np.float32)

def insert_synthetic(img, lab, dhu, rng):
    panc = lab == 1
    if panc.sum() < 200: return img, lab, False
    er = ndi.binary_erosion(panc, iterations=2); cand = np.argwhere(er if er.sum() > 50 else panc)
    c = cand[rng.integers(len(cand))]
    ax_ = rng.uniform(*C.syn_radius_mm) * rng.uniform(.7, 1.3, 3) / np.array(C.spacing)
    rad = np.ceil(ax_ * 1.5).astype(int) + 2
    lo, hi = np.maximum(c - rad, 0), np.minimum(c + rad + 1, img.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    g = np.meshgrid(*[np.arange(a, b) - cc for a, b, cc in zip(lo, hi, c)], indexing='ij')
    dist = np.sqrt(sum((gi / ai) ** 2 for gi, ai in zip(g, ax_)))
    nz = ndi.gaussian_filter(rng.standard_normal(dist.shape), 1.5); nz /= nz.std() + 1e-6
    m = ((dist + 0.2 * nz) < 1.0) & ndi.binary_dilation(panc[sl], iterations=2)
    cc, n = ndi.label(m)
    if n == 0: return img, lab, False
    m = cc == (np.bincount(cc.ravel())[1:].argmax() + 1)
    if m.sum() < 15: return img, lab, False
    full = np.zeros(lab.shape, np.uint8); full[sl][m] = 2; full[(full == 0) & panc] = 1
    _, ring = tumor_ring(full); pm = float(np.median(soft_ring_values(img, ring)))
    w = ndi.gaussian_filter(m.astype(np.float32), 0.8)
    out = img.copy(); out[sl] = out[sl] * (1 - w) + (pm + dhu + _texture_field(m.shape, rng)) * w
    lab = lab.copy(); lab[sl][m] = 2
    return out, lab, True

def reduce_contrast(img, lab, alpha):
    t = lab == 2
    if t.sum() < 10 or alpha <= 0: return img
    core, ring = tumor_ring(lab)
    if ring.sum() < 20: return img
    w = ndi.gaussian_filter(t.astype(np.float32), 0.8)
    return img + w * alpha * (np.median(soft_ring_values(img, ring)) - np.median(img[core]))

def curriculum(prog):
    p = min(1.0, prog / C.curriculum_frac); return -70 + 50 * p, -40 + 45 * p

def sample_dhu(prog, rng):
    if prog is None: return rng.uniform(-70, 5)
    lo, hi = curriculum(prog); return rng.uniform(-70, 5) if rng.random() < 0.25 else rng.uniform(lo, hi)

def sample_alpha(prog, rng):
    if prog is None: return rng.uniform(0, 1)
    return rng.uniform(0, 0.3 + 0.7 * min(1.0, prog / C.curriculum_frac))