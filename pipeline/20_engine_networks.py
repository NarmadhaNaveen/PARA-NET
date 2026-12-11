# Identity-initialized HU/texture adapters preserve the initial baseline prediction.
# A trainable decoder can correct boundaries beyond convex expert blending.
class HURefineV3(nn.Module):
    def __init__(self, texture=True):
        super().__init__(); base = HUDNet(False)
        self.dec, self.enc, self.ups, self.dblk, self.head = base.dec, base.enc, base.ups, base.dblk, base.head
        self.texture = texture
        channels = tuple(min(c, a) for c, a in zip(C.ch, (8, 16, 24, 32, 48)))
        if texture:
            self.adapter = Encoder(4, channels, C.strides)
            self.inject = nn.ModuleList([nn.Conv3d(a, c, 1) for a, c in zip(channels, C.ch)])
            for layer in self.inject: nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
            self.refiner = nn.Sequential(ResBlock(C.ch[0] + 6, 16), nn.Conv3d(16, 3, 1))
            nn.init.zeros_(self.refiner[-1].weight); nn.init.zeros_(self.refiner[-1].bias)
        self.ds_heads = nn.ModuleList([nn.Conv3d(C.ch[-2], 3, 1), nn.Conv3d(C.ch[-3], 3, 1)])

    def initialize(self, state):
        kept = {k: v for k, v in state.items() if k.split('.')[0] in {'enc', 'ups', 'dblk', 'head'}}
        result = self.load_state_dict(kept, strict=False)
        if result.unexpected_keys: raise ValueError(result.unexpected_keys)
        expected = {k for k in self.state_dict() if k.split('.')[0] in {'enc', 'ups', 'dblk', 'head'}}
        if expected != set(kept): raise ValueError('Baseline backbone is incompatible with V3 configuration')

    def parameter_groups(self):
        backbone, new = [], []
        for name, value in self.named_parameters():
            (backbone if name.split('.')[0] in {'enc', 'ups', 'dblk', 'head'} else new).append(value)
        return [dict(params=backbone, lr=V3['lr_backbone']), dict(params=new, lr=V3['lr_new'])]

    def forward(self, hu, aux=False):
        tex, att, wnd, _ = self.dec(hu)
        features = self.enc(wnd)
        if self.texture:
            adapted = self.adapter(torch.cat([wnd, att, tex], 1))
            features = [f + layer(a) for f, a, layer in zip(features, adapted, self.inject)]
        x = features[-1]; ds = []
        for i, (up, block, skip) in enumerate(zip(self.ups, self.dblk, reversed(features[:-1]))):
            x = up(x)
            if x.shape[2:] != skip.shape[2:]: x = F.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=False)
            x = block(torch.cat([x, skip], 1))
            if aux and i < 2: ds.append(self.ds_heads[i](x))
        logits = self.head(x)
        if self.texture:
            correction = self.refiner(torch.cat([x, wnd, tex, logits.float().softmax(1)], 1))
            logits = logits + correction
        return (logits, ds) if aux else logits

def v3_seg_loss(logits, target, boundary=True):
    logits = logits.float()
    ce = F.cross_entropy(logits, target, weight=logits.new_tensor([1., 1., 2.]), reduction='none')
    flat = ce.flatten(1); hard = flat.topk(max(1, flat.shape[1] // 5), dim=1).values.mean()
    ce_loss = .5 * ce.mean() + .5 * hard
    prob = logits.softmax(1)
    truth = F.one_hot(target, 3).movedim(-1, 1).float()
    dims = (2, 3, 4)
    dice = (2 * (prob * truth).sum(dims) + 1e-5) / (prob.sum(dims) + truth.sum(dims) + 1e-5)
    dice_loss = (1 - dice[:, 1]) * .25 + (1 - dice[:, 2]) * .75
    loss = ce_loss + dice_loss.mean()
    if boundary:
        # Local soft morphological boundaries; no per-volume CPU distance transforms.
        p, t = prob[:, 2:3], truth[:, 2:3]
        ep = F.max_pool3d(p, 3, 1, 1) + F.max_pool3d(-p, 3, 1, 1)
        et = F.max_pool3d(t, 3, 1, 1) + F.max_pool3d(-t, 3, 1, 1)
        edge_loss = 1 - (2 * (ep * et).sum(dims) + 1e-5) / (ep.sum(dims) + et.sum(dims) + 1e-5)
        loss = loss + .10 * edge_loss.mean()
    return loss

def v3_loss(logits, deep_logits, target):
    loss = v3_seg_loss(logits, target)
    for weight, output in zip((.25, .125), deep_logits):
        small = F.interpolate(target[:, None].float(), size=output.shape[2:], mode='nearest')[:, 0].long()
        loss = loss + weight * v3_seg_loss(output, small, boundary=False)
    return loss

@torch.no_grad()
def v3_ema_update(ema, model, updates):
    decay = min(V3['ema_decay'], (1 + updates) / (10 + updates))
    for e, m in zip(ema.parameters(), model.parameters()): e.lerp_(m, 1 - decay)
    for e, m in zip(ema.buffers(), model.buffers()): e.copy_(m)