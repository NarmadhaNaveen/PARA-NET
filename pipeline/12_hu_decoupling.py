# ═════════════ STAGE 6 · HU-DECOUPLING OPERATOR (attenuation stream ⟂ texture stream) ═════════════
import plotly.express as px
import matplotlib.patheffects as pe
from matplotlib.patches import Patch
VIS_WIN = (-40, 200)
EDGE = [pe.Stroke(linewidth=4, foreground='black'), pe.Normal()]
CONT.update(panc='#FFE600', tumor='#FF1744', prop='#00E5FF', base='#FF9100')
def overlay(ax, img2d, lab2d=None, pred2d=None, title='', box=None, raw=False, cmap='gray', vmin=None, vmax=None, pred_color=None):
    im = np.asarray(img2d, np.float32)
    if not raw: vmin, vmax = VIS_WIN
    if box is not None:
        im = im[box]
        lab2d = None if lab2d is None else np.asarray(lab2d)[box]
        pred2d = None if pred2d is None else np.asarray(pred2d)[box]
    ax.imshow(im, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='lanczos')
    if lab2d is not None:
        lab2d = np.asarray(lab2d)
        if (lab2d >= 1).any(): ax.contour((lab2d >= 1).astype(float), [.5], colors=[CONT['panc']], linewidths=2.0).set(path_effects=EDGE)
        if (lab2d == 2).any(): ax.contour((lab2d == 2).astype(float), [.5], colors=[CONT['tumor']], linewidths=2.6).set(path_effects=EDGE)
    if pred2d is not None and np.asarray(pred2d).any():
        ax.contour((np.asarray(pred2d) > 0).astype(float), [.5], colors=[pred_color or CONT['prop']], linewidths=2.6, linestyles='--').set(path_effects=EDGE)
    ax.set_title(title, fontsize=9.5); ax.axis('off')
CONTOUR_LEGEND = [Patch(ec=CONT['panc'], fc='none', lw=2.5, label='pancreas (GT)'), Patch(ec=CONT['tumor'], fc='none', lw=2.5, label='tumour (GT)'),
                  Patch(ec=CONT['base'], fc='none', lw=2.5, ls='--', label='baseline'), Patch(ec=CONT['prop'], fc='none', lw=2.5, ls='--', label='proposed')]

def _gk(sigma, device):
    r = max(1, int(math.ceil(3 * sigma))); x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2)); return k / k.sum()

def blur3d(x, sig):
    for ax, s in enumerate(sig):
        k = _gk(s, x.device); r = (len(k) - 1) // 2
        shape = [1, 1, 1, 1, 1]; shape[2 + ax] = len(k)
        pad = [0] * 6; pad[2 * (2 - ax)] = r; pad[2 * (2 - ax) + 1] = r
        x = F.conv3d(F.pad(x, pad, mode='replicate'), k.view(shape))
    return x

class HUDecouple(nn.Module):
    def __init__(s, sigma_mm=None, spacing=None, w=None):
        super().__init__()
        s.sig = [(sigma_mm or C.decouple_sigma_mm) / v for v in (spacing or C.spacing)]; s.w = w or C.hu_window

    def forward(s, hu):
        with torch.autocast(device_type=hu.device.type, enabled=False):
            x = hu.float().clamp(-250, 450)
            mu = blur3d(x, s.sig); sd = (blur3d(x * x, s.sig) - mu * mu).clamp_min(0).sqrt()
            res = ((x - mu) / C.tex_scale).clamp(-6, 6)
            lsd = torch.log1p(sd) / math.log1p(100.) * 2 - 1
            lo, hi = s.w
            att = (mu.clamp(lo, hi) - lo) / (hi - lo) * 2 - 1
            wnd = (hu.float().clamp(lo, hi) - lo) / (hi - lo) * 2 - 1
        return torch.cat([res, lsd], 1), att, wnd, mu

DEC = HUDecouple().to(dev)
@torch.no_grad()
def decouple_np(img):
    x = torch.from_numpy(np.asarray(img, np.float32))[None, None].to(dev)
    tex, att, wnd, mu = DEC(x)
    return tex[0].cpu().numpy(), mu[0, 0].cpu().numpy()

tp = train_df[train_df.positive].assign(absd=lambda d: d.dHU.abs()).sort_values('absd')
r = tp.iloc[0]; img, lab = load_case(r, mmap=False)
tex, mu = decouple_np(img); tex_s, _ = decouple_np(img.astype(np.float32) + 40)
z = tumor_slice(lab); box = zoom_box(lab[z])
fig, ax = plt.subplots(1, 5, figsize=(21, 4.6))
overlay(ax[0], img[z], lab[z], title=f'CT  ·  ΔHU {r.dHU:+.1f}  ({r.bin})', box=box)
overlay(ax[1], mu[z], lab[z], title='Attenuation stream  μσ(x)', box=box)
overlay(ax[2], tex[0, z], lab[z], raw=True, cmap='magma', vmin=-3, vmax=3, title='Texture stream · residual', box=box)
sd_lo, sd_hi = np.percentile(tex[1, z][box], [2, 98])
overlay(ax[3], tex[1, z], lab[z], raw=True, cmap='viridis', vmin=sd_lo, vmax=sd_hi, title='Texture stream · local SD', box=box)
clipped = ndi.maximum_filter(((img < -210) | (img > 410)).astype(np.uint8), size=(13, 23, 23)).astype(bool)
d_inv = np.where(clipped[z], 0, np.abs(tex_s[0, z] - tex[0, z]))
overlay(ax[4], d_inv, raw=True, cmap='inferno', vmin=0, vmax=0.05, title=f'|Δtexture| under +40 HU shift\nsoft tissue · max {d_inv[box].max():.1e}', box=box)
for k_, lab_ in [(2, 'residual (σ units)'), (3, 'local SD (normalised)'), (4, '|Δ residual|')]:
    fig.colorbar(ax[k_].images[0], ax=ax[k_], fraction=.046, pad=.02).set_label(lab_, fontsize=8)
fig.legend(handles=CONTOUR_LEGEND[:2], loc='upper right', fontsize=10)
fig.suptitle('HU decoupling on the lowest-contrast training tumor', fontsize=16, fontweight='bold', y=1.04)
save(fig, '10_decoupling_demo')

core, ring = tumor_ring(lab); rs = np.random.default_rng(0)
maps = {'HU (raw)': img.astype(np.float32), 'local SD (texture)': tex[1], '|residual| (texture)': np.abs(tex[0])}
fig, ax = plt.subplots(1, 3, figsize=(19, 4.3))
for a, (k, v) in zip(ax, maps.items()):
    tv, rv = v[core], v[ring]
    tv, rv = rs.choice(tv, min(20000, len(tv)), replace=False), rs.choice(rv, min(20000, len(rv)), replace=False)
    sns.kdeplot(rv, fill=True, color=PAL['acc'], alpha=.35, ax=a, label='peritumoral parenchyma', warn_singular=False)
    sns.kdeplot(tv, fill=True, color=PAL['base'], alpha=.35, ax=a, label='tumor', warn_singular=False)
    a.set_title(f"{k}  ·  Cohen's d = {cohen_d(tv, rv):+.2f}"); a.legend(fontsize=9)
save(fig, '11_decoupling_distributions')

shifts = np.arange(-80, 81, 10); inv = []
for s_ in shifts:
    tx_, mu_ = decouple_np(img.astype(np.float32) + s_)
    soft = ~ndi.maximum_filter(((img < -250 + abs(s_)) | (img > 450 - abs(s_))).astype(np.uint8), size=(13, 23, 23)).astype(bool)
    inv.append(dict(shift=int(s_), residual=float(np.abs(tx_[0] - tex[0])[soft].max()), local_SD=float(np.abs(tx_[1] - tex[1])[soft].max()),
                    attenuation=float(np.abs(mu_ - mu)[soft].mean())))
inv = pd.DataFrame(inv)
fig, ax = plt.subplots(1, 2, figsize=(15, 4.3))
ax[0].plot(inv['shift'], inv.residual, 'o-', color=PAL['pur'], label='texture · residual')
ax[0].plot(inv['shift'], inv.local_SD, 's-', color=PAL['prop'], label='texture · local SD')
ax[0].axhline(0.05, ls='--', color=PAL['muted'], lw=1, label='display scale of panel 5')
ax[0].set(xlabel='global HU shift', ylabel='max |Δ| over soft tissue', title='Texture stream: invariant to HU shift'); ax[0].legend(fontsize=9)
ax[1].plot(inv['shift'], inv.attenuation, 'o-', color=PAL['acc'], label='attenuation stream μσ(x)')
ax[1].plot(inv['shift'], inv['shift'].abs(), '--', color=PAL['muted'], lw=1, label='|shift| (identity)')
ax[1].set(xlabel='global HU shift', ylabel='mean |Δ| (HU)', title='Attenuation stream: follows the shift'); ax[1].legend(fontsize=9)
fig.suptitle(f'Shift test on {r.case_id} · −80 to +80 HU', fontsize=15, fontweight='bold')
save(fig, '11b_shift_invariance')

tz = lab[z] == 2; cy = int(np.nonzero(tz)[0].mean()); xs = np.arange(box[1].start, min(box[1].stop, img.shape[2]))
xm = (xs - xs[0]) * C.spacing[2]
fig, a1 = plt.subplots(figsize=(13, 4.3)); a2 = a1.twinx()
a1.fill_between(xm, 0, 1, where=tz[cy, xs], transform=a1.get_xaxis_transform(), color=CONT['tumor'], alpha=.18, label='tumor')
a1.fill_between(xm, 0, 1, where=(lab[z][cy, xs] == 1), transform=a1.get_xaxis_transform(), color=CONT['panc'], alpha=.22, label='pancreas')
a1.plot(xm, img[z][cy, xs], color=PAL['fg'], lw=1.2, label='HU')
a1.plot(xm, mu[z][cy, xs], color=PAL['acc'], lw=2.5, label='attenuation μσ(x)')
a2.plot(xm, tex[0, z][cy, xs], color=PAL['pur'], lw=1.2, label='texture · residual')
a2.plot(xm, tex[1, z][cy, xs], color=PAL['prop'], lw=2, label='texture · local SD')
a1.set(xlabel='position along row (mm)', ylabel='HU'); a2.set_ylabel('texture (normalised)')
h1, l1 = a1.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels(); a1.legend(h1 + h2, l1 + l2, fontsize=9, ncol=3, loc='upper left')
a1.set_title(f'Line profile through the tumour centre · {r.case_id} · slice {z}, row {cy}', fontsize=13, fontweight='bold')
save(fig, '11c_line_profile')

gal = [train_df.loc[(gb.dHU - gb.dHU.median()).abs().idxmin()] for bn in BINS
       for gb in [train_df[train_df.positive & (train_df.bin == bn)]] if len(gb)]
if gal:
    gd = []
    for rg in gal:
        im_, lb_ = load_case(rg, mmap=False); tx_, mu_ = decouple_np(im_); zg = tumor_slice(lb_)
        gd.append((rg, im_[zg], lb_[zg], mu_[zg], tx_[0, zg], tx_[1, zg], zoom_box(lb_[zg])))
    sd_lo, sd_hi = np.percentile(np.concatenate([g_[5][g_[6]].ravel() for g_ in gd]), [2, 98])
    H = 3.8 * len(gd); fig, ax = plt.subplots(len(gd), 4, figsize=(16.5, H), squeeze=False)
    for i, (rg, ct_, lz_, mz_, rz_, sz_, bx) in enumerate(gd):
        overlay(ax[i, 0], ct_, lz_, title=f'CT · {rg.case_id} · ΔHU {rg.dHU:+.1f}', box=bx)
        overlay(ax[i, 1], mz_, lz_, title='Attenuation stream μσ(x)', box=bx)
        overlay(ax[i, 2], rz_, lz_, raw=True, cmap='magma', vmin=-3, vmax=3, title='Texture · residual', box=bx)
        overlay(ax[i, 3], sz_, lz_, raw=True, cmap='viridis', vmin=sd_lo, vmax=sd_hi, title='Texture · local SD', box=bx)
        ax[i, 0].text(-0.06, .5, rg.bin.upper(), transform=ax[i, 0].transAxes, rotation=90, va='center', ha='right',
                      color=BIN_COL[rg.bin], fontsize=12, fontweight='bold')
    fig.subplots_adjust(top=1 - 0.9 / H, hspace=0.18, wspace=0.08)
    fig.colorbar(ax[0, 2].images[0], ax=ax[:, 2].tolist(), fraction=.03, pad=.02).set_label('residual (σ units) · fixed −3 to 3')
    fig.colorbar(ax[0, 3].images[0], ax=ax[:, 3].tolist(), fraction=.03, pad=.02).set_label('local SD (normalised) · one range for all rows')
    fig.legend(handles=CONTOUR_LEGEND[:2], loc='upper right', fontsize=10, bbox_to_anchor=(1, 1 - 0.1 / H))
    fig.suptitle('Decoupled streams across the contrast spectrum · training case nearest each bin’s median ΔHU',
                 fontsize=15, fontweight='bold', y=1 - 0.3 / H)
    save(fig, '11d_decoupling_gallery')

mot_path = META / 'motivation_effect_sizes.csv'
if not mot_path.exists():
    rows = []
    for r in tqdm(train_df[train_df.positive].head(150).itertuples(), desc='effect sizes', leave=False):
        img, lab = load_case(r, mmap=False); core, ring = tumor_ring(lab)
        if core.sum() < 10 or ring.sum() < 20: continue
        tex, _ = decouple_np(img)
        rows.append(dict(case_id=r.case_id, dHU=r.dHU, HU=abs(cohen_d(img[core], img[ring])),
                         local_SD=abs(cohen_d(tex[1][core], tex[1][ring])),
                         residual=abs(cohen_d(np.abs(tex[0][core]), np.abs(tex[0][ring])))))
    pd.DataFrame(rows).to_csv(mot_path, index=False)
mot = pd.read_csv(mot_path).sort_values('dHU')
fig = go.Figure()
for k, c in [('HU', PAL['acc']), ('local_SD', PAL['prop']), ('residual', PAL['pur'])]:
    fig.add_trace(go.Scatter(x=mot.dHU, y=mot[k], mode='markers', name=f'|d| {k}', marker=dict(color=c, size=7, opacity=.55)))
    fig.add_trace(go.Scatter(x=mot.dHU, y=mot[k].rolling(15, center=True, min_periods=5).median(), mode='lines',
                             line=dict(color=c, width=4), showlegend=False))
fig.add_vrect(x0=-C.iso_T, x1=C.iso_T, fillcolor=BIN_COL['iso'], opacity=.12, line_width=0, annotation_text='iso zone')
fig.update_layout(title='Tumor–parenchyma separability: attenuation vs texture as contrast vanishes', xaxis_title='ΔHU',
                  yaxis_title="|Cohen's d|", height=470)
save(fig, '12_motivation')
mt = mot.assign(bin=mot.dHU.map(hu_bin)).groupby('bin').agg(n=('case_id', 'size'), HU_d=('HU', 'median'),
                                                            local_SD_d=('local_SD', 'median'), residual_d=('residual', 'median')).reindex(BINS).dropna(how='all').rename_axis('bin').reset_index()
show_table(mt.rename(columns={'HU_d': "|d| HU", 'local_SD_d': "|d| local SD", 'residual_d': "|d| residual"}),
           "Stage 6 · Tumor vs parenchyma separability (median |Cohen's d|)", digits=2, grad=["|d| HU", "|d| local SD", "|d| residual"])

mb = mot.assign(bin=mot.dHU.map(hu_bin)).melt(id_vars=['case_id', 'bin'], value_vars=['HU', 'local_SD', 'residual'],
                                              var_name='feature', value_name='|d|')
fig = px.box(mb, x='bin', y='|d|', color='feature', points='all', category_orders={'bin': BINS, 'feature': ['HU', 'local_SD', 'residual']},
             color_discrete_map={'HU': PAL['acc'], 'local_SD': PAL['prop'], 'residual': PAL['pur']})
fig.update_layout(title=f"Tumour–parenchyma separability per contrast bin · |Cohen's d| · {len(mot)} training tumours", height=460)
save(fig, '12b_motivation_bins')