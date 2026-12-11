# ═════════════ STAGE 4b · EXPLORATORY VISUALS ═════════════
import matplotlib.patheffects as pe
import plotly.express as px
EDGE = [pe.Stroke(linewidth=4, foreground='black'), pe.Normal()]
def outline(ax, lb):
    lb = np.asarray(lb)
    if (lb >= 1).any(): ax.contour((lb >= 1).astype(float), [.5], colors=['#FFE600'], linewidths=2.2).set(path_effects=EDGE)
    if (lb == 2).any(): ax.contour((lb == 2).astype(float), [.5], colors=['#FF1744'], linewidths=2.8).set(path_effects=EDGE)
GT_LEGEND = [Patch(ec='#FFE600', fc='none', lw=2.5, label='pancreas (GT)'), Patch(ec='#FF1744', fc='none', lw=2.5, label='tumour (GT)')]

pos_all = meta[meta.positive]
fig = make_subplots(1, 3, specs=[[{'type': 'domain'}] * 3], subplot_titles=['Cases by split', 'Tumor status', 'Tumor contrast bins'])
s = meta.split.value_counts()
fig.add_trace(go.Pie(labels=s.index, values=s.values, hole=.6, marker=dict(colors=[PAL['prop'], PAL['acc'], PAL['pur'], PAL['base']])), 1, 1)
s = meta.positive.map({True: 'tumor', False: 'no tumor'}).value_counts()
fig.add_trace(go.Pie(labels=s.index, values=s.values, hole=.6, marker=dict(colors=[PAL['base'], PAL['ok']])), 1, 2)
b = pos_all.bin.value_counts().reindex(BINS).fillna(0)
fig.add_trace(go.Pie(labels=b.index, values=b.values, hole=.6, sort=False, marker=dict(colors=[BIN_COL[k] for k in b.index])), 1, 3)
fig.update_layout(title='Dataset overview', height=420)
save(fig, '05_overview')

fig, axes = plt.subplots(1, 2, figsize=(17, 5))
for ax, (name, g) in zip(axes, pos_all.groupby('dataset')):
    for lo, hi, k in [(-200, -40, 'strong hypo'), (-40, -20, 'moderate hypo'), (-20, -C.iso_T, 'mild hypo'),
                      (-C.iso_T, C.iso_T, 'iso'), (C.iso_T, 200, 'hyper')]:
        ax.axvspan(lo, hi, color=BIN_COL[k], alpha=.13)
    sns.histplot(g.dHU.clip(-150, 80), bins=60, kde=True, ax=ax, color=PAL['prop'] if name == 'panorama' else PAL['acc'],
                 edgecolor=PAL['bg'], alpha=.85)
    ax.set_xlim(-150, 80); ax.set_xlabel('ΔHU = tumor − peritumoral parenchyma'); ax.set_title(f'{name.upper()} · n={len(g)}')
    n_iso = (g.bin == 'iso').sum()
    ax.text(.98, .92, f'iso-attenuating: {n_iso} ({100 * n_iso / max(1, len(g)):.1f}%)', transform=ax.transAxes, ha='right',
            color=BIN_COL['iso'], fontweight='bold', fontsize=12)
axes[1].legend(handles=[Patch(color=BIN_COL[k], alpha=.5, label=k) for k in BINS], loc='upper left', fontsize=9)
fig.suptitle('Tumor attenuation spectrum', fontsize=16, fontweight='bold')
save(fig, '06_dhu_spectrum')
bt = pos_all.groupby(['dataset', 'bin']).agg(n=('case_id', 'size'), dHU_median=('dHU', 'median'), cnr_median=('cnr', 'median'),
                                              tumor_mL_median=('tumor_ml', 'median')).reset_index()
bt['% of tumors'] = 100 * bt.n / bt.groupby('dataset').n.transform('sum')
bt['bin'] = pd.Categorical(bt['bin'], BINS); bt = bt.sort_values(['dataset', 'bin'])
show_table(bt[['dataset', 'bin', 'n', '% of tumors', 'dHU_median', 'cnr_median', 'tumor_mL_median']],
           'Stage 4b · Tumor attenuation bins (robust ΔHU)', digits=1, grad=['% of tumors'], cmap='Oranges')

fig = px.scatter(pos_all, x='dHU', y='tumor_ml', color='bin', symbol='dataset', size=pos_all.cnr.clip(0.2, 6),
                 log_y=True, color_discrete_map=BIN_COL, category_orders={'bin': BINS}, hover_data=['case_id', 'cnr'],
                 labels={'dHU': 'ΔHU', 'tumor_ml': 'tumor volume (mL, log)'})
fig.add_vrect(x0=-C.iso_T, x1=C.iso_T, fillcolor=BIN_COL['iso'], opacity=.12, line_width=0, annotation_text='iso zone')
fig.update_layout(title='Contrast vs size · marker size = CNR', height=520)
save(fig, '07_contrast_vs_size')

fig, axes = plt.subplots(len(BINS), 5, figsize=(17, 3.5 * len(BINS)))
for i, bn in enumerate(BINS):
    g = pos_all[pos_all.bin == bn]; ex = g.sample(min(5, len(g)), random_state=C.seed) if len(g) else g
    for j in range(5):
        ax = axes[i, j]; ax.axis('off')
        if j < len(ex):
            r = ex.iloc[j]; img, lab = load_npz(r); z = tumor_slice(lab); bx = zoom_box(lab[z])
            overlay(ax, img[z], None, title=f'{r.dataset} · ΔHU {r.dHU:+.0f} · {r.tumor_ml:.1f} mL', box=bx, raw=True, vmin=-40, vmax=200)
            outline(ax, lab[z][bx])
    axes[i, 0].text(-0.06, .5, bn.upper(), transform=axes[i, 0].transAxes, rotation=90, va='center', ha='right',
                    color=BIN_COL[bn], fontsize=13, fontweight='bold')
fig.legend(handles=GT_LEGEND, loc='upper right', fontsize=10)
fig.suptitle('Tumor gallery across the attenuation spectrum', fontsize=16, fontweight='bold', y=1.0)
save(fig, '08_gallery')