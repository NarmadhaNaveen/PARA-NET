# ═════════════ STAGE E · DEVELOPMENT VALIDATION ═════════════
VAL_EV = {(k, 'val', 'gt'): run_eval(k, 'val', 'gt', val_df) for f in FAMILIES for k in model_keys(f)}
stage_mark('val')
rows = []
for f in FAMILIES:
    s = [summarize(VAL_EV[(k, 'val', 'gt')]) for k in model_keys(f)]
    rows.append(dict(model=fname(f), seeds=len(s), dice=np.mean([x['dice'] for x in s]), dice_sd=np.std([x['dice'] for x in s], ddof=1) if len(s) > 1 else np.nan,
                     sens=np.mean([x['sens'] for x in s]), auc=np.mean([x['auc'] for x in s])))
ftable(pd.DataFrame(rows), 'Stage E · Development validation (used for checkpoint selection) · mean over seeds', 'val_summary', grad=['dice'])

fig, ax = plt.subplots(figsize=(11.5, .7 * len(FAMILIES) + 1.6))
order = sorted(FAMILIES, key=lambda f: np.mean([summarize(VAL_EV[(k, 'val', 'gt')])['dice'] for k in model_keys(f)]))
for i, f in enumerate(order):
    d = [summarize(VAL_EV[(k, 'val', 'gt')])['dice'] for k in model_keys(f)]
    if is_prop(f): ax.axhspan(i - .45, i + .45, color=fcol(f), alpha=.08)
    ax.scatter(d, [i] * len(d), s=70, color=fcol(f), alpha=.6, edgecolor='white')
    ax.scatter([np.mean(d)], [i], s=fsize(f, 160), marker=fmark(f), color=fcol(f), edgecolor='black', zorder=3)
    ax.text(np.mean(d) + .006, i + .22, f'{np.mean(d):.3f}', fontsize=10, fontweight=fw(f))
ax.set_yticks(range(len(order)), [fname(f) for f in order]); ax.grid(axis='y', visible=False)
for t, f in zip(ax.get_yticklabels(), order): t.set_fontweight(fw(f)); t.set_color(fcol(f) if is_prop(f) else PAL['fg'])
ax.set(xlabel='Tumor Dice (small: individual seeds · large: mean)', title='Stage E · Development validation · not an unbiased estimate')
fsave(fig, 'figE_validation')
show_stages()