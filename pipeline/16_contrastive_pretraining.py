# ═════════════ STAGE 9 · STAGE-A · HU-DECOUPLED CONTRASTIVE PRETRAINING ═════════════
def save_ckpt(path, **obj):
    tmp = Path(str(path) + '.tmp'); torch.save(obj, tmp); os.replace(tmp, path)

def rng_state():
    return dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)

def set_rng_state(s):
    random.setstate(s['py']); np.random.set_state(s['np']); torch.set_rng_state(s['torch'].cpu())
    if s.get('cuda') is not None: torch.cuda.set_rng_state_all([t.cpu() for t in s['cuda']])

class PreNet(nn.Module):
    def __init__(s):
        super().__init__(); s.dec = HUDecouple(); s.enc = Encoder(2, C.ch, C.strides)
        s.proj = nn.Sequential(nn.Linear(C.ch[-1], 512), nn.LeakyReLU(0.01, True), nn.Linear(512, 128))
        s.adv = nn.Sequential(nn.Linear(C.ch[-1], 64), nn.LeakyReLU(0.01, True), nn.Linear(64, 1))

    def forward(s, hu):
        tex, att, _, _ = s.dec(hu); h = s.enc(tex)[-1].mean((2, 3, 4))
        return s.proj(h), s.adv(grl(h)).squeeze(1), att.mean((1, 2, 3, 4))

def plot_pre(hist, final=False):
    h = pd.DataFrame(hist)
    if not final: clear_output(wait=True)
    fig, ax = plt.subplots(1, 3, figsize=(18, 4))
    for a, k, c, t in [(ax[0], 'nce', PAL['prop'], 'InfoNCE (texture stream)'), (ax[1], 'adv', PAL['acc'], 'HU adversary MSE (↑ = decoupled)'),
                       (ax[2], 'lr', PAL['pur'], 'learning rate')]:
        a.plot(h.epoch, h[k], color=c, lw=2.5); a.fill_between(h.epoch, h[k], h[k].min(), color=c, alpha=.15)
        a.set_title(t); a.set_xlabel('epoch')
    fig.suptitle(f'Stage A · pretraining  ·  epoch {int(h.epoch.max())}/{C.pre_epochs}', fontsize=15, fontweight='bold')
    if final: save(fig, '17_pretrain_curves')
    else: plt.show(); plt.close(fig)