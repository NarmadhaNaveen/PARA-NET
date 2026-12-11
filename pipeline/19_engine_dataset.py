# Real scans only. Contrast bins affect training sampling, never the model input.
class V3Dataset(torch.utils.data.Dataset):
    def __init__(self, df, n_items, seed):
        self.rows = list(df.itertuples()); self.n = n_items; self.seed = seed
        self.epoch = mp.Value('i', 0, lock=False)
        self.pos = [r for r in self.rows if bool(r.positive)]
        self.neg = [r for r in self.rows if not bool(r.positive)]
        counts = pd.Series([r.bin for r in self.pos]).value_counts()
        weights = np.array([1 / np.sqrt(counts[r.bin]) for r in self.pos], float)
        self.pos_weights = weights / weights.sum()
        if not self.pos: raise ValueError('Training set has no positive cases')

    def __len__(self): return self.n

    def __getitem__(self, index):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch.value, int(index)]))
        positive = not self.neg or rng.random() < V3['positive_probability']
        r = self.pos[rng.choice(len(self.pos), p=self.pos_weights)] if positive else self.neg[rng.integers(len(self.neg))]
        img, lab = load_case(r); tumor, pancreas = COORDS[(r.dataset, r.case_id)]
        pool = tumor if positive and len(tumor) and rng.random() < 0.85 else pancreas
        center = pool[rng.integers(len(pool))].astype(int)
        jitter = np.maximum(np.array(V3['patch']) // 8, 1)
        center += rng.integers(-jitter, jitter + 1)
        x = crop3(img, center, V3['patch'], -1024).astype(np.float32)
        y = crop3(lab, center, V3['patch'], 0).astype(np.uint8)
        if rng.random() < .30:
            angle = rng.uniform(-12, 12) * np.pi / 180
            ca, sa = np.cos(angle), np.sin(angle)
            matrix = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]]) / rng.uniform(.85, 1.15)
            mid = (np.array(x.shape) - 1) / 2; offset = mid - matrix @ mid
            x = ndi.affine_transform(x, matrix, offset=offset, order=1, mode='constant', cval=-1024, prefilter=False)
            y = ndi.affine_transform(y, matrix, offset=offset, order=0, mode='constant', cval=0, prefilter=False)
        for axis in (0, 1, 2):
            if rng.random() < .5: x = np.flip(x, axis); y = np.flip(y, axis)
        x = x * rng.uniform(.97, 1.03) + rng.uniform(-8, 8)
        if rng.random() < .2: x = x + rng.normal(0, rng.uniform(0, 4), x.shape)
        return torch.from_numpy(np.ascontiguousarray(x[None], dtype=np.float32)), torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64))

def v3_loader(dataset):
    workers = V3['workers']
    return torch.utils.data.DataLoader(dataset, batch_size=V3['batch_size'], shuffle=False,
        num_workers=workers, pin_memory=dev.type == 'cuda', drop_last=True,
        persistent_workers=workers > 0, multiprocessing_context='fork' if workers > 0 else None)