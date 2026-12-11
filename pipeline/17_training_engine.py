# ═════════════ STAGE 10 · TRAINING ENGINE · SLIDING-WINDOW INFERENCE · METRICS ═════════════
RUNS = {
    'proposed':          dict(arch='hud',       decouple=True,  synth=True,  curr=True,  con=True,  adv=True,  pre=True),
    'baseline':          dict(arch='hud',       decouple=False, synth=False, curr=False, con=False, adv=False, pre=False),
    'nnunet':            dict(arch='nnunet',    decouple=False, synth=False, curr=False, con=False, adv=False, pre=False),
    'swinunetr':         dict(arch='swinunetr', decouple=False, synth=False, curr=False, con=False, adv=False, pre=False),
    'abl_no_synth':      dict(arch='hud',       decouple=True,  synth=False, curr=False, con=True,  adv=True,  pre=True),
    'abl_no_curriculum': dict(arch='hud',       decouple=True,  synth=True,  curr=False, con=True,  adv=True,  pre=True),
    'abl_no_con':        dict(arch='hud',       decouple=True,  synth=True,  curr=True,  con=False, adv=True,  pre=True),
    'abl_no_pre':        dict(arch='hud',       decouple=True,  synth=True,  curr=True,  con=True,  adv=True,  pre=False),
    'abl_no_decouple':   dict(arch='hud',       decouple=False, synth=True,  curr=True,  con=True,  adv=False, pre=False),
}
BASELINES = ['baseline', 'nnunet', 'swinunetr']
ABLATIONS = ['abl_no_synth', 'abl_no_curriculum', 'abl_no_con', 'abl_no_pre', 'abl_no_decouple']
V2 = dict(ach=(16, 32, 64, 128, 192), p_syn=0.15, p_reduce=0.10)
RUNS['proposed_v2'] = {**RUNS['proposed'], **V2}
V2_RULE = 'no contrast bin significantly worse than U-Net (paired Wilcoxon p<0.05 with ΔDice<0) AND iso Dice ≥ U-Net'
DUAL = dict(arch='dual', gate='contrast', init_att='baseline', init_tex='proposed_v2', freeze_frac=0.33, epochs=C.epochs // 2)
RUNS['proposed_dual'] = {**RUNS['proposed_v2'], **DUAL, 'pre': False}
RUNS['abl_dual_avg'] = {**RUNS['proposed_dual'], 'gate': 'avg'}
RUNS['abl_dual_nocontrast'] = {**RUNS['proposed_dual'], 'gate': 'plain'}
ABLATIONS_DUAL = ['abl_dual_avg', 'abl_dual_nocontrast', 'proposed_v2']
DUAL_RULE = ('no contrast bin significantly worse than U-Net (paired Wilcoxon p<0.05 with ΔDice<0) AND iso Dice ≥ U-Net '
             'AND overall Dice ≥ U-Net AND AUC ≥ U-Net')
PROPOSED = 'proposed'
MAIN_RUNS = [PROPOSED] + BASELINES

def adopt_proposed(gate):
    global PROPOSED, MAIN_RUNS, ABLATIONS
    PROPOSED = gate.get('final_model') or gate.get('proposed_run', 'proposed'); MAIN_RUNS = [PROPOSED] + BASELINES
    if PROPOSED == 'proposed_v2':
        for a in ABLATIONS: RUNS[a].update({k: v for k, v in V2.items() if RUNS[a]['decouple'] or k != 'ach'})
    if PROPOSED == 'proposed_dual': ABLATIONS = ABLATIONS_DUAL
    return PROPOSED

def paired_bins(dp, db):
    from scipy.stats import wilcoxon
    m = dp.merge(db, on='case_id', suffixes=('_p', '_b')); m = m[m.positive_p.astype(bool)]; rows = []
    for b in BINS:
        g = m[m.bin_p == b]
        if not len(g): continue
        d = g.dice_tumor_p.fillna(0) - g.dice_tumor_b.fillna(0)
        rows.append(dict(bin=b, n=len(g), dice_baseline=g.dice_tumor_b.mean(), dice_proposed=g.dice_tumor_p.mean(), delta=d.mean(),
                         wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                         wilcoxon_p=wilcoxon(d).pvalue if len(d) >= 5 and (d != 0).any() else np.nan))
    return pd.DataFrame(rows)
def run_base(run): return re.sub(r'_s\d+$', '', run)
def tob(s): return s.astype(str).map({'True': 1., 'False': 0., '1.0': 1., '0.0': 0., '1': 1., '0': 0.}).astype(float)

def _gauss_map(size, k=0.125):
    g = [np.exp(-((np.arange(s) - (s - 1) / 2) ** 2) / (2 * (s * k) ** 2)) for s in size]
    m = g[0][:, None, None] * g[1][None, :, None] * g[2][None, None, :]
    return torch.from_numpy(np.maximum(m / m.max(), 1e-3).astype(np.float32))
GMAP = _gauss_map(C.patch).to(dev)

FLIPS = [(), (3,), (4,), (3, 4)]

def _fwd(model, x, tta):
    if not tta: return model(x).float().softmax(1)
    p = 0
    for f in FLIPS:
        pi = model(x.flip(f) if f else x).float().softmax(1); p = p + (pi.flip(f) if f else pi)
    return p / len(FLIPS)

@torch.no_grad()
def predict_volume(model, img, overlap=0.5, bs=4, tta=False):
    vol = torch.from_numpy(np.asarray(img, np.float32)).to(dev); shp, ps = vol.shape, C.patch
    pads = [max(0, p - s) for p, s in zip(ps, shp)]
    if any(pads):
        vol = F.pad(vol, (pads[2] // 2, pads[2] - pads[2] // 2, pads[1] // 2, pads[1] - pads[1] // 2, pads[0] // 2,
                          pads[0] - pads[0] // 2), value=-1024)
    S = vol.shape
    starts = [sorted(set(list(range(0, S[i] - ps[i] + 1, max(1, int(ps[i] * (1 - overlap))))) + [S[i] - ps[i]])) for i in range(3)]
    coords = [(a, b, c) for a in starts[0] for b in starts[1] for c in starts[2]]
    out = torch.zeros((3,) + tuple(S), device=dev); cnt = torch.zeros(tuple(S), device=dev)
    for k in range(0, len(coords), bs):
        cs = coords[k:k + bs]
        x = torch.stack([vol[a:a + ps[0], b:b + ps[1], c:c + ps[2]] for a, b, c in cs])[:, None]
        with torch.autocast(**AMP): p = _fwd(model, x, tta)
        for (a, b, c), pi in zip(cs, p):
            out[:, a:a + ps[0], b:b + ps[1], c:c + ps[2]] += pi * GMAP; cnt[a:a + ps[0], b:b + ps[1], c:c + ps[2]] += GMAP
    out = out / cnt.clamp_min(1e-6)
    if any(pads):
        o = [p // 2 for p in pads]; out = out[:, o[0]:o[0] + shp[0], o[1]:o[1] + shp[1], o[2]:o[2] + shp[2]]
    return out

def case_metrics(prob, lab, pp=False):
    lt = torch.from_numpy(np.asarray(lab).astype(np.int64)).to(dev); pred = prob.argmax(0)
    score = float(F.avg_pool3d(prob[2][None, None], 3, 1, 1).max())
    def dice(a, b):
        s = (a.sum() + b.sum()).item(); return 2 * (a & b).sum().item() / s if s > 0 else float('nan')
    gt = (lt == 2); pm = (pred == 2).cpu().numpy(); g = gt.cpu().numpy()
    cc, n = ndi.label(pm); keep = np.zeros_like(pm)
    if n:
        sizes = np.bincount(cc.ravel()); big = np.where(sizes >= C.min_lesion_vox)[0]; big = big[big > 0]
        if pp:
            panc = ndi.binary_dilation((pred == 1).cpu().numpy(), iterations=C.pp_dilate_vox)
            big = np.intersect1d(big, np.unique(cc[panc]))
        keep = np.isin(cc, big); hit = set(np.unique(cc[g & keep]).tolist()) - {0}; n_fp = len(set(big.tolist()) - hit)
    else:
        n_fp = 0
    tum = torch.from_numpy(keep).to(dev) if pp else (pred == 2)
    return dict(score=score, dice_tumor=dice(tum, gt) if g.any() else float('nan'), dice_panc=dice(pred >= 1, lt >= 1),
                detected=bool((keep & g).any()) if g.any() else float('nan'), n_fp=int(n_fp), pred_vox=int(keep.sum())), keep

def summarize(d):
    d = d.copy(); d['positive'] = d.positive.astype(bool); det = tob(d.detected); pos = d.positive
    res = dict(dice=d.dice_tumor[pos].mean(), sens=det[pos].mean(),
               lowc_sens=det[pos & d.lowc.astype(bool)].mean() if (pos & d.lowc.astype(bool)).any() else float('nan'),
               auc=roc_auc_score(pos, d.score) if pos.nunique() == 2 else float('nan'))
    res['composite'] = float(np.nanmean([res['dice'], res['auc'], res['lowc_sens'] if not np.isnan(res['lowc_sens']) else res['sens']]))
    return res

def _val_subset(df, n):
    lc = df[df.positive & df.lowc]; po = df[df.positive & ~df.lowc]; ne = df[~df.positive]
    a = lc.sample(min(len(lc), n // 3), random_state=C.seed)
    b = po.sample(min(len(po), int(0.7 * n) - len(a)), random_state=C.seed)
    c = ne.sample(min(len(ne), n - len(a) - len(b)), random_state=C.seed)
    return pd.concat([a, b, c]).reset_index(drop=True)
VAL_SUB = _val_subset(val_df, C.val_cases)

def quick_val(model, vdf):
    model.eval(); rows = []
    for r in vdf.itertuples():
        img, lab = load_case(r, mmap=False); m, _ = case_metrics(predict_volume(model, img), lab)
        rows.append(dict(**m, positive=r.positive, lowc=r.lowc))
    model.train(); return summarize(pd.DataFrame(rows))

def plot_train(run, hist, final=False):
    h = pd.DataFrame(hist); col = RUN_COL.get(run_base(run), PAL['prop'])
    if not final: clear_output(wait=True)
    E = RUNS.get(run_base(run), {}).get('epochs', C.epochs)
    fig, ax = plt.subplots(1, 3, figsize=(19, 4.3))
    ax[0].plot(h.epoch, h.seg, color=col, lw=2.5, label='Dice + CE'); ax[0].fill_between(h.epoch, h.seg, h.seg.min(), color=col, alpha=.15)
    if h.adv.abs().sum() > 0: ax[0].plot(h.epoch, h.adv, color=PAL['pur'], lw=1.5, ls='--', label='HU adversary')
    ax[0].set_title('training losses'); hs, ls = ax[0].get_legend_handles_labels()
    if h.con.abs().sum() > 0:
        a2 = ax[0].twinx(); a2.grid(False)
        a2.plot(h.epoch, h.con, color=PAL['acc'], lw=2, label=f'SupCon, right axis (floor ≈ {math.log(C.con_samples):.2f})')
        a2.axhline(math.log(C.con_samples), color=PAL['acc'], ls=':', lw=1)
        h2, l2 = a2.get_legend_handles_labels(); hs, ls = hs + h2, ls + l2
    ax[0].legend(hs, ls, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8.5, frameon=False)
    if 'val_dice' in h:
        v = h.dropna(subset=['val_dice'])
        for k, c in [('val_dice', PAL['prop']), ('val_auc', PAL['ok']), ('val_lowc_sens', BIN_COL['iso']), ('val_composite', PAL['fg'])]:
            if k in v: ax[1].plot(v.epoch, v[k], 'o-', color=c, lw=2, label=k[4:])
        ax[1].legend(); ax[1].set_ylim(0, 1)
    ax[1].set_title('validation subset')
    if 'synth_lo' in h:
        ax[2].fill_between(h.epoch, h.synth_lo, h.synth_hi, color=PAL['prop'], alpha=.35)
        ax[2].axhspan(-C.iso_T, C.iso_T, color=BIN_COL['iso'], alpha=.15); ax[2].set_title('curriculum ΔHU window')
    else:
        ax[2].plot(h.epoch, h.lr, color=PAL['pur'], lw=2.5); ax[2].set_title('learning rate')
    for a in ax: a.set_xlabel('epoch')
    fig.suptitle(f'{run} · epoch {int(h.epoch.max())}/{E}', fontsize=15, fontweight='bold')
    if final: save(fig, f'train_{run}')
    else: plt.show(); plt.close(fig)

def train_table(run, hist):
    h = pd.DataFrame(hist)
    if 'val_dice' not in h: return
    v = h.dropna(subset=['val_dice'])[['epoch', 'seg', 'val_dice', 'val_auc', 'val_sens', 'val_lowc_sens', 'val_composite', 'sec']]
    v = v.assign(best=np.where(v.val_composite == v.val_composite.max(), '★', ''))
    show_table(v.rename(columns={'seg': 'train loss', 'val_dice': 'Dice', 'val_auc': 'AUC', 'val_sens': 'lesion sens',
                                 'val_lowc_sens': 'low-contrast sens', 'val_composite': 'composite', 'sec': 'sec / epoch'}),
               f'Training · {run} · validation subset (n={len(VAL_SUB)})', grad=['Dice', 'AUC', 'composite'])

def train_run(run, seed=None):
    seed = C.seed if seed is None else seed; cfg = RUNS[run_base(run)]; rd = RUN_CK / run; rd.mkdir(parents=True, exist_ok=True)
    if (rd / 'done.json').exists():
        hist = pd.read_csv(rd / 'history.csv').to_dict('records')
        print(f'{run} ✓ already trained'); plot_train(run, hist, final=True); train_table(run, hist); return
    seed_all(seed); E, dual = cfg.get('epochs', C.epochs), cfg.get('arch') == 'dual'
    model = build_model(cfg).to(dev)
    if cfg['pre']: model.enc.load_state_dict(torch.load(CKPT / 'pretrain' / 'encoder.pt', map_location=dev))
    if dual:
        for part, src in [(model.att, cfg['init_att']), (model.tex, cfg['init_tex'])]:
            part.load_state_dict(torch.load(RUN_CK / src / 'best.pt', map_location=dev, weights_only=False)['model'])
    opt = torch.optim.AdamW(model.param_groups(C.lr) if dual else model.parameters(), lr=C.lr, weight_decay=1e-4); warm = 5
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (e + 1) / warm if e < warm else
                                            0.5 * (1 + math.cos(math.pi * (e - warm) / max(1, E - warm))))
    scaler = torch.amp.GradScaler('cuda'); start, hist, best = 0, [], -1.0
    ck = torch.load(rd / 'last.pt', map_location=dev, weights_only=False) if (rd / 'last.pt').exists() else None
    if ck is not None and cfg['synth'] and ck.get('synth_v', 1) != C.synth_version:
        print(f'{run}: checkpoint used synthesis v{ck.get("synth_v", 1)} → restarting with v{C.synth_version}')
        for f in ['last.pt', 'best.pt']: (rd / f).unlink(missing_ok=True)
        ck = None
    if ck is not None:
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sch.load_state_dict(ck['sch'])
        scaler.load_state_dict(ck['scaler']); start, hist, best = ck['epoch'] + 1, ck['hist'], ck['best']; set_rng_state(ck['rng'])
        print(f'resumed {run} from epoch {start}')
    ds = TrainDS(train_df, C.iters * C.bs, synth=cfg['synth'], curr=cfg['curr'],
                 p_syn=cfg.get('p_syn', C.p_syn), p_reduce=cfg.get('p_reduce', C.p_reduce)); dl = make_loader(ds, C.bs)
    for ep in range(start, E):
        ds.progress = ep / E
        if dual: model.freeze(ep < int(cfg['freeze_frac'] * E))
        model.train(); agg = dict(seg=0., con=0., adv=0.); t0 = time.time()
        for x, y, syn in tqdm(dl, desc=f'{run} {ep + 1}/{E}', leave=False):
            x, y, syn = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True), syn.to(dev)
            with torch.autocast(**AMP):
                logits, emb, hu_pred, att_t, mu = model(x, aux=True)
                if dual:
                    la, lt = model.expert_logits; r = ~syn; seg = logits.new_zeros((), dtype=torch.float32)
                    if r.any(): seg = seg + dice_ce(logits[r].float(), y[r]) + 0.5 * (dice_ce(la[r].float(), y[r]) + dice_ce(lt[r].float(), y[r]))
                    if syn.any(): seg = seg + dice_ce(lt[syn].float(), y[syn])
                else:
                    seg = dice_ce(logits.float(), y)
                if getattr(model, 'ds_logits', None):
                    seg = seg + sum(0.5 ** (k + 1) * dice_ce(l.float(), y) for k, l in enumerate(model.ds_logits))
                con = hu_matched_supcon(emb, y, mu) if cfg['con'] else seg.new_zeros(())
                adv = F.mse_loss(hu_pred.float(), att_t) if cfg['adv'] else seg.new_zeros(())
                loss = seg + C.lam_con * con + C.lam_adv * adv
            if not loss.requires_grad: continue
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 12); scaler.step(opt); scaler.update()
            agg['seg'] += seg.item(); agg['con'] += con.item(); agg['adv'] += adv.item()
        sch.step()
        rec = dict(epoch=ep + 1, **{k: v / len(dl) for k, v in agg.items()}, lr=sch.get_last_lr()[0], sec=time.time() - t0)
        if cfg['synth']: rec['synth_lo'], rec['synth_hi'] = curriculum(ds.progress) if cfg['curr'] else (-70, 5)
        if (ep + 1) % C.val_every == 0 or ep + 1 == E:
            v = quick_val(model, VAL_SUB); rec.update({f'val_{k}': val for k, val in v.items()})
            if v['composite'] > best:
                best = v['composite']; save_ckpt(rd / 'best.pt', model=model.state_dict(), epoch=ep, val=v)
        hist.append(rec)
        save_ckpt(rd / 'last.pt', model=model.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(),
                  scaler=scaler.state_dict(), epoch=ep, hist=hist, best=best, rng=rng_state(), synth_v=C.synth_version)
        plot_train(run, hist)
    pd.DataFrame(hist).to_csv(rd / 'history.csv', index=False)
    (rd / 'done.json').write_text(json.dumps(dict(best=best, epochs=E, iters=C.iters)))
    plot_train(run, hist, final=True); train_table(run, hist); del model, opt, dl; gc.collect(); torch.cuda.empty_cache()

def load_run_model(run, ckpt='best.pt'):
    m = build_model(RUNS[run_base(run)]).to(dev); p = RUN_CK / run / ckpt
    p = p if p.exists() else RUN_CK / run / 'last.pt'
    m.load_state_dict(torch.load(p, map_location=dev, weights_only=False)['model']); m.eval(); return m

PP_SUF = '_pp' if C.tta_pp else ''

def evaluate(run, df, tag, save_pred=False, pp=False):
    rd = RUN_RES / run; (rd / 'preds').mkdir(parents=True, exist_ok=True); out = rd / f"{tag}{'_pp' if pp else ''}.csv"
    seen = set(pd.read_csv(out, dtype={'case_id': str}).case_id) if out.exists() else set()
    todo = df[~df.case_id.isin(seen)]
    if len(todo):
        model, buf = load_run_model(run), []
        def flush(b):
            if b: pd.DataFrame(b).to_csv(out, mode='a', header=not out.exists(), index=False)
        for r in tqdm(todo.itertuples(), total=len(todo), desc=f'{run} · {tag}'):
            img, lab = load_case(r, mmap=False); m, keep = case_metrics(predict_volume(model, img, tta=pp), lab, pp=pp)
            buf.append(dict(case_id=r.case_id, dataset=r.dataset, positive=r.positive, bin=r.bin, dHU=r.dHU, lowc=r.lowc,
                            tumor_ml=r.tumor_ml, **m))
            if save_pred and r.positive: np.savez_compressed(rd / 'preds' / f'{r.case_id}.npz', m=keep.astype(np.uint8))
            if len(buf) >= 10: flush(buf); buf = []
        flush(buf); del model; torch.cuda.empty_cache()
    return pd.read_csv(out, dtype={'case_id': str})

rm = pd.DataFrame([{'run': r, 'role': 'proposed' if r.startswith('proposed') else ('baseline' if r in BASELINES else 'ablation'),
                    'architecture': {'hud': 'HU-decoupled' if c['decouple'] else 'U-Net', 'nnunet': 'nnU-Net (DynUNet)',
                                     'swinunetr': 'Swin UNETR', 'dual': f"dual expert · gate={c.get('gate')}"}[c['arch']],
                    **{k: '✔' if c[k] else '—' for k in ['synth', 'curr', 'con', 'adv', 'pre']}} for r, c in RUNS.items()])
show_table(rm.rename(columns={'synth': 'synthesis', 'curr': 'curriculum', 'con': 'HU-matched SupCon', 'adv': 'HU adversary',
                              'pre': 'pretraining'}),
           f'Stage 10 · Run definitions · profile "{TAG}": {C.epochs} epochs × {C.iters} iterations · '
           f'dual-expert runs: {DUAL["epochs"]} fine-tuning epochs on top of the trained experts')