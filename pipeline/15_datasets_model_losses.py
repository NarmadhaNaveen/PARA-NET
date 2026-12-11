# ═════════════ STAGE 8 · DATASETS · MODEL · LOSSES · SANITY CHECK ═════════════
def augment(x, y, rng):
    for ax in (1, 2):
        if rng.random() < .5: x = np.flip(x, ax); y = np.flip(y, ax)
    x = x * rng.uniform(.95, 1.05) + rng.uniform(-15, 15)
    if rng.random() < .3: x = x + rng.normal(0, rng.uniform(2, 10), x.shape)
    return np.ascontiguousarray(x, dtype=np.float32), np.ascontiguousarray(y)

import multiprocessing as mp

def make_loader(ds, bs):
    w = C.workers
    return torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=w, pin_memory=True, drop_last=True,
                                       persistent_workers=w > 0, multiprocessing_context='fork' if w > 0 else None)

class TrainDS(torch.utils.data.Dataset):
    def __init__(s, df, n_items, synth=True, curr=True, p_syn=None, p_reduce=None):
        s.rows = list(df.itertuples()); s.pos = [r for r in s.rows if r.positive]; s.neg = [r for r in s.rows if not r.positive]
        s.n, s.synth, s.curr, s._prog = n_items, synth, curr, mp.Value('d', 0.0, lock=False)
        s.p_syn = C.p_syn if p_syn is None else p_syn; s.p_reduce = C.p_reduce if p_reduce is None else p_reduce

    @property
    def progress(s): return s._prog.value if s.curr else None

    @progress.setter
    def progress(s, v): s._prog.value = float(v)

    def __len__(s): return s.n

    def _patch(s, r, cls, rng):
        img, lab = load_case(r); t, p = COORDS[(r.dataset, r.case_id)]
        pool = t if (cls == 2 and len(t)) else p
        c = pool[rng.integers(len(pool))]
        return crop3(img, c, C.patch, -1024).astype(np.float32), crop3(lab, c, C.patch, 0).astype(np.uint8)

    def __getitem__(s, i):
        rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,)).item())); u = rng.random(); syn = True
        if s.synth and u < s.p_syn and s.neg:
            x, y = s._patch(s.neg[rng.integers(len(s.neg))], 1, rng)
            x, y, _ = insert_synthetic(x, y, sample_dhu(s.progress, rng), rng)
        elif s.synth and u < s.p_syn + s.p_reduce and s.pos:
            x, y = s._patch(s.pos[rng.integers(len(s.pos))], 2, rng)
            x = reduce_contrast(x, y, sample_alpha(s.progress, rng))
        elif s.pos and rng.random() < C.p_pos:
            x, y = s._patch(s.pos[rng.integers(len(s.pos))], 2, rng); syn = False
        else:
            x, y = s._patch(s.rows[rng.integers(len(s.rows))], 1, rng); syn = False
        x, y = augment(x, y, rng)
        return torch.from_numpy(x[None]), torch.from_numpy(y.astype(np.int64)), torch.tensor(syn)

class PretrainDS(torch.utils.data.Dataset):
    def __init__(s, df, n): s.rows, s.n = list(df.itertuples()), n
    def __len__(s): return s.n

    def _view(s, img, c, rng):
        x = crop3(img, np.asarray(c, int) + rng.integers(-4, 5, 3), C.pre_patch, -1024).astype(np.float32)
        for ax in (1, 2):
            if rng.random() < .5: x = np.flip(x, ax)
        x = x * rng.uniform(.9, 1.1) + rng.uniform(-40, 40)
        g = np.meshgrid(*[np.linspace(-1, 1, n) for n in x.shape], indexing='ij')
        x = x + sum(rng.uniform(-15, 15) * gi for gi in g) + rng.normal(0, rng.uniform(0, 8), x.shape)
        return np.ascontiguousarray(x, dtype=np.float32)

    def __getitem__(s, i):
        rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,)).item()))
        r = s.rows[rng.integers(len(s.rows))]; img, _ = load_case(r); _, p = COORDS[(r.dataset, r.case_id)]
        c = p[rng.integers(len(p))]
        return torch.from_numpy(s._view(img, c, rng)[None]), torch.from_numpy(s._view(img, c, rng)[None])

class ResBlock(nn.Module):
    def __init__(s, ci, co):
        super().__init__()
        s.c1, s.n1 = nn.Conv3d(ci, co, 3, padding=1, bias=False), nn.InstanceNorm3d(co, affine=True)
        s.c2, s.n2 = nn.Conv3d(co, co, 3, padding=1, bias=False), nn.InstanceNorm3d(co, affine=True)
        s.sk = nn.Identity() if ci == co else nn.Sequential(nn.Conv3d(ci, co, 1, bias=False), nn.InstanceNorm3d(co, affine=True))
        s.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(s, x):
        h = s.act(s.n1(s.c1(x))); return s.act(s.n2(s.c2(h)) + s.sk(x))

class Encoder(nn.Module):
    def __init__(s, cin, ch, strides):
        super().__init__()
        s.stem = ResBlock(cin, ch[0])
        s.down = nn.ModuleList([nn.Sequential(nn.Conv3d(ch[i], ch[i + 1], 3, stride=strides[i], padding=1, bias=False),
                                              nn.InstanceNorm3d(ch[i + 1], affine=True), nn.LeakyReLU(0.01, True),
                                              ResBlock(ch[i + 1], ch[i + 1])) for i in range(len(ch) - 1)])

    def forward(s, x):
        f = [s.stem(x)]
        for d in s.down: f.append(d(f[-1]))
        return f

class _GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, l): ctx.l = l; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.l * g, None
def grl(x, l=1.0): return _GRL.apply(x, l)

class HUDNet(nn.Module):
    def __init__(s, decouple=True, ach=None):
        super().__init__()
        ch, ach, st = C.ch, tuple(ach or C.ach), C.strides
        s.decouple, s.dec = decouple, HUDecouple()
        s.enc = Encoder(2 if decouple else 1, ch, st)
        if decouple:
            s.aenc = Encoder(1, ach, st)
            s.fuse = nn.ModuleList([nn.Sequential(nn.Conv3d(c + a, c, 1, bias=False), nn.InstanceNorm3d(c, affine=True),
                                                  nn.LeakyReLU(0.01, True)) for c, a in zip(ch, ach)])
        s.ups = nn.ModuleList([nn.ConvTranspose3d(ch[i], ch[i - 1], st[i - 1], stride=st[i - 1]) for i in range(len(ch) - 1, 0, -1)])
        s.dblk = nn.ModuleList([ResBlock(2 * ch[i - 1], ch[i - 1]) for i in range(len(ch) - 1, 0, -1)])
        s.head = nn.Conv3d(ch[0], 3, 1)
        s.proj = nn.Sequential(nn.Conv3d(ch[0], ch[0], 1), nn.LeakyReLU(0.01, True), nn.Conv3d(ch[0], C.emb_dim, 1))
        s.adv = nn.Sequential(nn.Linear(ch[-1], 64), nn.LeakyReLU(0.01, True), nn.Linear(64, 1))

    def forward(s, hu, aux=False):
        tex, att, wnd, mu = s.dec(hu)
        if s.decouple:
            ft, fa = s.enc(tex), s.aenc(att)
            feats = [f(torch.cat([a, b], 1)) for f, a, b in zip(s.fuse, ft, fa)]
        else:
            ft = feats = s.enc(wnd)
        x = feats[-1]
        for up, blk, skip in zip(s.ups, s.dblk, reversed(feats[:-1])): x = blk(torch.cat([up(x), skip], 1))
        logits = s.head(x)
        if not aux: return logits
        emb = F.normalize(s.proj(x).float(), dim=1)
        hu_pred = s.adv(grl(ft[-1].mean((2, 3, 4)))).squeeze(1)
        return logits, emb, hu_pred, att.mean((1, 2, 3, 4)), mu

class ExtNet(nn.Module):
    def __init__(s, kind):
        super().__init__(); s.kind, s.decouple, s.dec, s.ds_logits = kind, False, HUDecouple(), None
        if kind == 'nnunet':
            from monai.networks.nets import DynUNet
            st = [[1, 1, 1]] + [list(v) for v in C.strides]
            s.net = DynUNet(3, 1, 3, [[3, 3, 3]] * len(st), st, st[1:], norm_name='instance', deep_supervision=True,
                            deep_supr_num=2, res_block=True)
        else:
            from monai.networks.nets import SwinUNETR
            kw = dict(in_channels=1, out_channels=3, feature_size=24, spatial_dims=3, use_checkpoint=True)
            try: s.net = SwinUNETR(**kw)
            except TypeError: s.net = SwinUNETR(img_size=tuple(-(-n // 32) * 32 for n in C.patch), **kw)

    def forward(s, hu, aux=False):
        _, _, x, mu = s.dec(hu); shp = x.shape[2:]
        if s.kind == 'swinunetr':
            pad = [(-n) % 32 for n in shp]; x = F.pad(x, (0, pad[2], 0, pad[1], 0, pad[0]), value=-1.0)
        out = s.net(x)
        if s.kind == 'nnunet' and out.dim() == 6:
            s.ds_logits = [out[:, k] for k in range(1, out.shape[1])]; out = out[:, 0]
        else:
            s.ds_logits = None
        out = out[:, :, :shp[0], :shp[1], :shp[2]]
        return (out, None, None, None, mu) if aux else out

class DualNet(nn.Module):
    def __init__(s, gate='contrast', tex_ach=None):
        super().__init__()
        s.att, s.tex, s.gmode = HUDNet(False), HUDNet(True, tex_ach), gate
        s.decouple, s.dec, s.ds_logits, s.frozen = True, HUDecouple(), None, False
        s.last_gate, s.expert_logits, s.ctx_sig = None, None, [12.0 / v for v in C.spacing]
        cin = 6 + (2 if gate == 'contrast' else 0)
        s.gate = nn.Sequential(nn.Conv3d(cin, 16, 3, padding=1), nn.InstanceNorm3d(16, affine=True), nn.LeakyReLU(0.01, True),
                               nn.Conv3d(16, 16, 3, padding=1), nn.InstanceNorm3d(16, affine=True), nn.LeakyReLU(0.01, True),
                               nn.Conv3d(16, 1, 1))

    @property
    def enc(s): return s.tex.enc

    def freeze(s, flag):
        s.frozen = flag
        for m in (s.att, s.tex): m.requires_grad_(not flag)

    def param_groups(s, lr, expert_mult=0.1):
        return [{'params': s.gate.parameters(), 'lr': lr},
                {'params': list(s.att.parameters()) + list(s.tex.parameters()), 'lr': lr * expert_mult}]

    def forward(s, hu, aux=False):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not s.frozen):
            la = s.att(hu); lt, emb, hp, at, mu = s.tex(hu, aux=True)
        pa, pt = la.float().softmax(1), lt.float().softmax(1)
        if s.gmode == 'avg':
            g = torch.full_like(pa[:, :1], 0.5)
        else:
            z = [pa.detach(), pt.detach()]
            if s.gmode == 'contrast':
                with torch.autocast(device_type=hu.device.type, enabled=False):
                    z += [((mu - blur3d(mu, s.ctx_sig)) / 40).clamp(-3, 3), (mu.clamp(-100, 300) - 100) / 200]
            g = torch.sigmoid(s.gate(torch.cat(z, 1)).float())
        s.last_gate, s.expert_logits = g.detach(), (la, lt)
        logits = torch.log((g * pt + (1 - g) * pa).clamp_min(1e-6))
        return (logits, emb, hp, at, mu) if aux else logits

def build_model(cfg):
    a = cfg.get('arch', 'hud')
    if a == 'hud': return HUDNet(decouple=cfg['decouple'], ach=cfg.get('ach'))
    if a == 'dual': return DualNet(gate=cfg.get('gate', 'contrast'), tex_ach=cfg.get('ach'))
    return ExtNet(a)

def dice_ce(logits, y, ncls=3):
    ce = F.cross_entropy(logits, y); p = logits.softmax(1)
    oh = F.one_hot(y, ncls).permute(0, 4, 1, 2, 3).float(); dims = (0, 2, 3, 4)
    inter, den = (p * oh).sum(dims), p.sum(dims) + oh.sum(dims)
    return ce + 1 - ((2 * inter + 1e-5) / (den + 1e-5))[1:].mean()

def hu_matched_supcon(emb, y, mu, n=None, tau=None, sigma=None):
    n, tau, sigma = n or C.con_samples, tau or C.con_tau, sigma or C.con_sigma_hu
    E = emb.shape[1]; yy = y.reshape(-1); h = mu.reshape(-1)
    ti, pi = (yy == 2).nonzero().squeeze(1), (yy == 1).nonzero().squeeze(1)
    if len(ti) < 8 or len(pi) < 8: return emb.sum() * 0
    ti = ti[torch.randperm(len(ti), device=ti.device)[:n]]
    pr = pi[torch.randperm(len(pi), device=pi.device)[:4 * n]]
    order = (h[pr] - h[ti].mean()).abs().argsort()
    pi = torch.cat([pr[order[:n // 2]], pr[torch.randperm(len(pr), device=pr.device)[:n // 2]]])
    idx = torch.cat([ti, pi]); lab = torch.cat([torch.ones_like(ti), torch.zeros_like(pi)])
    f = emb.permute(0, 2, 3, 4, 1).reshape(-1, E)[idx].float(); hv = h[idx].float()
    sim = f @ f.t() / tau
    eye = torch.eye(len(idx), device=f.device, dtype=torch.bool)
    pos, neg = (lab[:, None] == lab[None, :]) & ~eye, lab[:, None] != lab[None, :]
    w = torch.where(neg, 1 + torch.exp(-(hv[:, None] - hv[None, :]) ** 2 / (2 * sigma ** 2)), torch.ones_like(sim))
    sim = sim - sim.max(1, keepdim=True)[0].detach()
    logp = sim - torch.log((torch.exp(sim) * w * (~eye)).sum(1, keepdim=True) + 1e-8)
    return (-(logp * pos).sum(1) / pos.sum(1).clamp_min(1)).mean()

def info_nce(a, b, tau):
    a, b = F.normalize(a, dim=1), F.normalize(b, dim=1); lg = a @ b.t() / tau; t = torch.arange(len(a), device=a.device)
    return 0.5 * (F.cross_entropy(lg, t) + F.cross_entropy(lg.t(), t))