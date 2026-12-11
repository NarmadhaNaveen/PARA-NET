# ═════════════ STAGE J · FIGURES (300 dpi PNG + vector PDF in the figures folder) ═════════════
_miss = [v for v in ("PRIMARY", "EV", "SUMM", "COMP", "DET", "BINS_T") if v not in globals()]
if _miss:
    raise RuntimeError(f"Missing {_miss}: run Stages G (protocol), H (evaluation) and I (statistics) first, or Runtime ▸ Run before on this cell.")
PRIM = (PRIMARY['cohort'], PRIMARY['source'])
CSHORT = {'val': 'Development val.', 'test': 'Internal test', 'external': 'External (MSD)', 'confirm': 'Confirmation', 'indep': 'Independent (CPTAC)'}
blocks = list(dict.fromkeys(zip(COMP.cohort, COMP.source)))
def short(f): return fname(f).replace(' (proposed)', '').replace(' (ablation)', '')
def style_ticks(ax, fams, axis='y'):
    for t, f in zip(ax.get_yticklabels() if axis == 'y' else ax.get_xticklabels(), fams):
        t.set_fontweight(fw(f)); t.set_color(fcol(f) if is_prop(f) else PAL['fg'])

# Figure 9 · headline: every model ranked in the primary analysis, with 95% CI and the test against the proposed model
s0 = SUMM[(SUMM.cohort == PRIM[0]) & (SUMM.source == PRIM[1])].sort_values('dice').reset_index(drop=True)
pc0 = COMP[COMP.primary].set_index('comparator')
fig, ax = plt.subplots(figsize=(13, .62 * len(s0) + 1.9))
for i, r in s0.iterrows():
    f = r.family
    if is_prop(f): ax.axhspan(i - .46, i + .46, color=fcol(f), alpha=.10)
    ax.barh(i, r.dice, color=fcol(f), alpha=.95 if is_prop(f) else .55, height=.62, edgecolor='black' if is_prop(f) else 'none')
    ax.errorbar(r.dice, i, xerr=[[r.dice - r.dice_lo], [r.dice_hi - r.dice]], fmt='none', ecolor='black', capsize=4, lw=1.3)
    tag = ''
    if f in pc0.index:
        q = pc0.loc[f]
        tag = f'   ▲ {PSHORT} better (P={fmt_p(q.p_holm)})' if q.significant else (f'   ▼ better than {PSHORT} (P={fmt_p(q.p_holm)})' if q.comparator_better else '   n.s.')
    ax.text(r.dice_hi + .008, i, f'{r.dice:.3f}{tag}', va='center', fontsize=10, fontweight=fw(f))
ax.set_yticks(range(len(s0)), [fname(f) for f in s0.family]); style_ticks(ax, s0.family)
ax.set_xlim(0, min(1, s0.dice_hi.max() + .24)); ax.grid(axis='y', visible=False)
ax.set(xlabel='mean tumor Dice on tumor-positive patients (bar) · 95% patient-bootstrap CI', title=f'{CLAB[PRIM[0]]} · {SLAB[PRIM[1]]} · primary analysis')
fig.suptitle('Figure 9 · Primary result: all models ranked (P = Holm-adjusted permutation test vs the proposed model)', fontsize=15, fontweight='bold', x=.02, ha='left')
fig.tight_layout(); fsave(fig, 'fig09_primary_ranking')

# Figure 4 · forest plot: proposed − comparator, every cohort and ROI source
fig, axes = plt.subplots(len(blocks), 1, figsize=(14, len(blocks) * (.62 * len(COMPARATORS) + 1.5)), squeeze=False)
lo_all = min(COMP.delta_CI_low.min(), 0) - .02; hi_all = max(COMP.delta_CI_high.max(), 0) + .02
for ax, (c, s) in zip(axes[:, 0], blocks):
    g = COMP[(COMP.cohort == c) & (COMP.source == s)].reset_index(drop=True); y = np.arange(len(g))[::-1]
    ax.set_xlim(lo_all, hi_all); ax.axvspan(lo_all, 0, color=PAL['base'], alpha=.05); ax.axvspan(0, hi_all, color=PAL['ok'], alpha=.06)
    for yi, r in zip(y, g.itertuples()):
        col_ = PAL['ok'] if r.significant else PAL['base'] if r.comparator_better else PAL['muted']
        ax.plot([r.delta_CI_low, r.delta_CI_high], [yi, yi], color=col_, lw=3.4, solid_capstyle='round')
        ax.scatter(r.mean_delta, yi, s=160, color=fcol(r.comparator), edgecolor='black', zorder=3)
        ax.text(1.02, yi, f'{r.mean_delta:+.4f} [{r.delta_CI_low:+.4f}, {r.delta_CI_high:+.4f}]   P(Holm) {fmt_p(r.p_holm)} · {verdict(r)}',
                transform=ax.get_yaxis_transform(), va='center', fontsize=9.5, color=col_, fontweight='bold' if r.significant else 'normal')
    for k in range(1, len(g)):
        if g.role.iloc[k] != g.role.iloc[k - 1]: ax.axhline(y[k] + .5, color=PAL['grid'], lw=1, ls='--')
    ax.axvline(0, color='black', lw=1); ax.set_yticks(y, [f'{fname(f)}\n({ROLE_LAB[ROLE[f]]})' for f in g.comparator], fontsize=8.5)
    ax.grid(axis='y', visible=False)
    tag = 'PRIMARY · ' if (c, s) == PRIM else ''
    ax.set_title(f'{tag}{CLAB[c]} · {SLAB[s]} · {int(g.n_cases.iloc[0])} tumor cases', fontsize=11.5)
axes[-1, 0].set_xlabel(f'Δ tumor Dice, {PSHORT} − comparator (95% patient-bootstrap CI) · green: {PSHORT} significantly better')
fig.suptitle(f'Figure 4 · {PSHORT} vs every comparator', fontsize=15, fontweight='bold', x=.02, ha='left')
fig.subplots_adjust(left=.24, right=.6, hspace=.55); fsave(fig, 'fig04_forest')

# Figure 5 · Dice of every model in every cohort and ROI source
fig, axes = plt.subplots(len(SOURCES), len(COHORTS), figsize=(6.6 * len(COHORTS), 4.6 * len(SOURCES)), squeeze=False, sharex=True)
for i, s in enumerate(SOURCES):
    for j, c in enumerate(COHORTS):
        ax = axes[i, j]
        if s not in cohort_sources(c):
            ax.axis('off'); ax.text(.5, .5, f'{CLAB[c]}\n{SLAB[s]}: not evaluated', ha='center', va='center', color=PAL['muted'], transform=ax.transAxes); continue
        for yi, f in enumerate(FAMILIES[::-1]):
            sd = SEEDS_T[(SEEDS_T.cohort == c) & (SEEDS_T.source == s) & (SEEDS_T.family == f)].dice
            r = SUMM[(SUMM.cohort == c) & (SUMM.source == s) & (SUMM.family == f)].iloc[0]
            if is_prop(f): ax.axhspan(yi - .45, yi + .45, color=fcol(f), alpha=.08)
            ax.hlines(yi, r.dice_lo, r.dice_hi, color=fcol(f), lw=5, alpha=.5)
            ax.scatter(sd, [yi] * len(sd), s=28, color=fcol(f), edgecolor='white', zorder=3)
            ax.scatter([r.dice], [yi], s=fsize(f, 120), marker=fmark(f), color=fcol(f), edgecolor='black', zorder=4)
            ax.text(r.dice_hi + .006, yi, f'{r.dice:.3f}', va='center', fontsize=9, fontweight=fw(f))
        ax.set_yticks(range(len(FAMILIES)), [fname(f) for f in FAMILIES[::-1]] if j == 0 else [])
        if j == 0: style_ticks(ax, FAMILIES[::-1])
        ax.grid(axis='y', visible=False); ax.set_title(f'{CLAB[c]}\n{SLAB[s]}', fontsize=10.5)
for ax in axes[-1]: ax.set_xlabel('tumor Dice · bar 95% CI · small dots seeds')
fig.suptitle('Figure 5 · Tumor Dice by model, cohort and ROI source', fontsize=15, fontweight='bold', x=.02, ha='left')
fig.tight_layout(); fsave(fig, 'fig05_dice_grid')

# Figure 10 · per-patient paired comparison in the primary analysis
FFp = {f: family_frame(f, *PRIM, EV) for f in FAMILIES}
P_ = FFp[PROPOSED][FFp[PROPOSED].positive.astype(bool)]
refs = [c for c in (ABLATION, "nnunet") if c in FAMILIES]
fig, axes = plt.subplots(1, len(refs), figsize=(5.6 * len(refs), 5.8), squeeze=False)
for ax, ref in zip(axes[0], refs):
    Q = FFp[ref][FFp[ref].positive.astype(bool)]
    m = P_.merge(Q, on=['dataset', 'case_id'], suffixes=('_p', '_r'))
    ax.fill_between([0, 1], [0, 1], [1, 1], color=fcol(PROPOSED), alpha=.05)
    for b in BINS:
        g = m[m.bin_p == b]; ax.scatter(g.dice_tumor_r, g.dice_tumor_p, s=44, color=BIN_COL[b], edgecolor='white', lw=.6, alpha=.9, label=b)
    ax.plot([0, 1], [0, 1], color='black', lw=1, ls='--'); ax.set(xlim=(-.02, 1.02), ylim=(-.02, 1.02)); ax.set_aspect('equal')
    dd = m.dice_tumor_p - m.dice_tumor_r
    ax.text(.03, .97, f'{PSHORT} better: {int((dd > .01).sum())}\n{short(ref)} better: {int((dd < -.01).sum())}\ntie (|Δ| ≤ 0.01): {int((dd.abs() <= .01).sum())}',
            transform=ax.transAxes, va='top', fontsize=9.5, bbox=dict(fc='white', ec=PAL['grid'], boxstyle='round'))
    ax.set(xlabel=f'{short(ref)} · tumor Dice', ylabel=f'{PSHORT} · tumor Dice', title=f'vs {fname(ref)}')
axes[0, 0].legend(title='attenuation bin', fontsize=8.5, loc='lower right')
fig.suptitle(f'Figure 10 · Per-patient tumor Dice, {PSHORT} vs key comparators ({CSHORT[PRIM[0]]}, {SLAB[PRIM[1]]}; above the diagonal = {PSHORT} better)',
             fontsize=14, fontweight='bold', x=.02, ha='left')
fig.tight_layout(); fsave(fig, 'fig10_paired_patients')

# Figure 11 · distribution of per-patient Dice (raincloud) in the primary analysis
order11 = sorted(FAMILIES, key=lambda f: FFp[f][FFp[f].positive.astype(bool)].dice_tumor.mean())
fig, ax = plt.subplots(figsize=(13, .7 * len(order11) + 1.8)); rng_ = np.random.default_rng(0)
for i, f in enumerate(order11):
    d = FFp[f][FFp[f].positive.astype(bool)].dice_tumor.dropna().to_numpy()
    v = ax.violinplot(d, positions=[i], vert=False, widths=.8, showextrema=False)
    for b in v['bodies']:
        b.set_facecolor(fcol(f)); b.set_alpha(.45 if is_prop(f) else .25); b.set_edgecolor(fcol(f))
        verts = b.get_paths()[0].vertices; verts[:, 1] = np.clip(verts[:, 1], i, None)     # half violin (cloud)
    ax.boxplot(d, positions=[i - .18], vert=False, widths=.14, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor='white', edgecolor=fcol(f), lw=1.5), medianprops=dict(color=fcol(f), lw=2.2),
               whiskerprops=dict(color=fcol(f)), capprops=dict(color=fcol(f)))
    ax.scatter(d, i - .34 + rng_.uniform(-.07, .07, len(d)), s=7, color=fcol(f), alpha=.55, lw=0)                  # rain
    ax.scatter([d.mean()], [i], s=fsize(f, 90), marker=fmark(f), color=fcol(f), edgecolor='black', zorder=4)
    ax.text(1.01, i, f'mean {d.mean():.3f} · median {np.median(d):.3f}', va='center', fontsize=9.5, fontweight=fw(f))
ax.set_yticks(range(len(order11)), [fname(f) for f in order11]); style_ticks(ax, order11)
ax.set_xlim(-.02, 1.28); ax.grid(axis='y', visible=False)
ax.set(xlabel='per-patient tumor Dice (tumor-positive patients)', title=f'{CLAB[PRIM[0]]} · {SLAB[PRIM[1]]}')
fig.suptitle('Figure 11 · Distribution of per-patient tumor Dice (cloud · box · individual patients)', fontsize=15, fontweight='bold', x=.02, ha='left')
fig.tight_layout(); fsave(fig, 'fig11_raincloud')

# Figure 12 · scoreboard: Dice and rank of every model in every cohort × ROI source
piv = SUMM.pivot_table(index='family', columns=['cohort', 'source'], values='dice')
cols12 = [b for b in blocks if b in piv.columns]; piv = piv[cols12].reindex(FAMILIES); rk = piv.rank(ascending=False, method='min')
fig, ax = plt.subplots(figsize=(2.3 * len(cols12) + 5.5, .6 * len(FAMILIES) + 2.2))
im = ax.imshow(piv.to_numpy(float), cmap='YlGnBu', aspect='auto')
for a in range(piv.shape[0]):
    for b in range(piv.shape[1]):
        v = piv.iat[a, b]
        if np.isfinite(v):
            ax.text(b, a, f'{v:.3f}\n#{int(rk.iat[a, b])}', ha='center', va='center', fontsize=9.5,
                    fontweight='bold' if rk.iat[a, b] == 1 or is_prop(FAMILIES[a]) else 'normal',
                    color='white' if v > np.nanpercentile(piv.to_numpy(float), 70) else 'black')
pi = FAMILIES.index(PROPOSED)
ax.add_patch(plt.Rectangle((-.5, pi - .5), len(cols12), 1, fill=False, ec=fcol(PROPOSED), lw=3))
ax.set_xticks(range(len(cols12)), [f"{CSHORT[c]}\n{SLAB[s]}" + ('\n(primary)' if (c, s) == PRIM else '') for c, s in cols12])
ax.set_yticks(range(len(FAMILIES)), [fname(f) for f in FAMILIES]); style_ticks(ax, FAMILIES); ax.grid(False)
fig.colorbar(im, ax=ax, shrink=.85, pad=.02, label='mean tumor Dice')
fig.suptitle('Figure 12 · Scoreboard: tumor Dice and rank (#1 = best) per cohort and ROI source', fontsize=15, fontweight='bold', x=.02, ha='left')
fig.tight_layout(); fsave(fig, 'fig12_scoreboard')

# Figure 13 · patient-level PDAC detection (ROC) in cohorts with tumor-free controls
roc_blocks = [(c, s) for c, s in blocks if (~COHORTS[c].positive.astype(bool)).any()]
if roc_blocks:
    fig, axes = plt.subplots(1, len(roc_blocks), figsize=(6.4 * len(roc_blocks), 6), squeeze=False)
    for ax, (c, s) in zip(axes[0], roc_blocks):
        for f in FAMILIES[::-1]:
            fr = family_frame(f, c, s, EV); yv = fr.positive.astype(bool).to_numpy()
            fpr, tpr, _ = roc_curve(yv, fr.score.to_numpy()); auc_ = roc_auc_score(yv, fr.score.to_numpy())
            ax.plot(fpr, tpr, color=fcol(f), lw=3.2 if is_prop(f) else 1.3, alpha=1 if is_prop(f) else .8, label=f'{short(f)} · AUC {auc_:.3f}', zorder=3 if is_prop(f) else 2)
        ax.plot([0, 1], [0, 1], color=PAL['muted'], ls=':', lw=1); ax.set_aspect('equal')
        ax.set(xlabel='1 − specificity', ylabel='sensitivity', title=f'{CSHORT[c]} · {SLAB[s]}')
        h, l = ax.get_legend_handles_labels(); ax.legend(h[::-1], l[::-1], fontsize=8, loc='lower right')
    fig.suptitle('Figure 13 · Patient-level PDAC detection (score = peak smoothed tumor probability; tests in Figure 14)', fontsize=15, fontweight='bold', x=.02, ha='left')
    fig.tight_layout(); fsave(fig, 'fig13_roc')

# Figure 14 · detection: AUROC of every model with DeLong 95% CI, and the paired test against the proposed model
if len(DET):
    fig, axes = plt.subplots(1, len(DET_BLOCKS), figsize=(8.2 * len(DET_BLOCKS), .58 * len(FAMILIES) + 2.2), squeeze=False)
    for ax, (c, s) in zip(axes[0], DET_BLOCKS):
        g = DET[(DET.cohort == c) & (DET.source == s)].sort_values('auc').reset_index(drop=True)
        t_ = DCOMP[(DCOMP.cohort == c) & (DCOMP.source == s)].set_index('comparator')
        for i, r in g.iterrows():
            f = r.family
            if is_prop(f): ax.axhspan(i - .45, i + .45, color=fcol(f), alpha=.10)
            ax.hlines(i, r.auc_lo, r.auc_hi, color=fcol(f), lw=4, alpha=.55)
            ax.scatter(r.auc, i, s=fsize(f, 110), marker=fmark(f), color=fcol(f), edgecolor='black', zorder=3)
            tag = ''
            if f in t_.index:
                q = t_.loc[f]; tag = (f'  ▲ P={fmt_p(q.p_holm)}' if q.significant else f'  ▼ P={fmt_p(q.p_holm)}' if q.comparator_better else '  n.s.')
            ax.text(1.005, i, f'{r.auc:.3f}{tag}', transform=ax.get_yaxis_transform(), va='center', fontsize=9.5, fontweight=fw(f))
        ax.set_yticks(range(len(g)), [fname(f) for f in g.family]); style_ticks(ax, g.family); ax.grid(axis='y', visible=False)
        ax.set_xlim(max(0, g.auc_lo.min() - .03), 1.0)
        ax.set(xlabel='AUROC · DeLong 95% CI', title=f"{CSHORT[c]} · {SLAB[s]} · {int(g.n_pdac.iloc[0])} PDAC / {int(g.n_control.iloc[0])} controls")
    fig.suptitle(f'Figure 14 · PDAC detection: AUROC per model (▲ {PSHORT} significantly better · ▼ comparator better · paired DeLong, Holm)',
                 fontsize=15, fontweight='bold', x=.02, ha='left')
    fig.tight_layout(); fig.subplots_adjust(wspace=.75); fsave(fig, 'fig14_detection')

# Figure 15 · independent cohort: tumor Dice and AUROC of every model, with the tests against the proposed model
if 'indep' in COHORTS:
    sD = SUMM[(SUMM.cohort == 'indep') & (SUMM.source == 'auto')].sort_values('dice').reset_index(drop=True)
    tD = COMP[(COMP.cohort == 'indep') & (COMP.source == 'auto')].set_index('comparator')
    sA = DET[(DET.cohort == 'indep') & (DET.source == 'auto')].sort_values('auc').reset_index(drop=True)
    tA = DCOMP[(DCOMP.cohort == 'indep') & (DCOMP.source == 'auto')].set_index('comparator')
    fig, axes = plt.subplots(1, 2, figsize=(19, .6 * len(FAMILIES) + 2.4))
    for ax, g, t_, val, lo, hi, xl in [(axes[0], sD, tD, 'dice', 'dice_lo', 'dice_hi', 'mean tumor Dice (PDAC patients) · 95% patient-bootstrap CI'),
                                        (axes[1], sA, tA, 'auc', 'auc_lo', 'auc_hi', 'AUROC, PDAC vs controls · DeLong 95% CI')]:
        for i, r in g.iterrows():
            f = r.family
            if is_prop(f): ax.axhspan(i - .45, i + .45, color=fcol(f), alpha=.10)
            ax.hlines(i, r[lo], r[hi], color=fcol(f), lw=4, alpha=.55)
            ax.scatter(r[val], i, s=fsize(f, 110), marker=fmark(f), color=fcol(f), edgecolor='black', zorder=3)
            tag = ''
            if f in t_.index:
                q = t_.loc[f]; tag = (f'  ▲ P={fmt_p(q.p_holm)}' if q.significant else f'  ▼ P={fmt_p(q.p_holm)}' if q.comparator_better else '  n.s.')
            ax.text(1.005, i, f'{r[val]:.3f}{tag}', transform=ax.get_yaxis_transform(), va='center', fontsize=9.5, fontweight=fw(f))
        ax.set_yticks(range(len(g)), [fname(f) for f in g.family]); style_ticks(ax, g.family); ax.grid(axis='y', visible=False); ax.set_xlabel(xl)
    axes[0].set_title(f"Segmentation · {int(sD.n_tumor.iloc[0])} PDAC patients · automatic ROI")
    axes[1].set_title(f"Detection · {int(sA.n_pdac.iloc[0])} PDAC / {int(sA.n_control.iloc[0])} controls")
    fig.suptitle(f'Figure 15 · Independent cohort (CPTAC, never used in development): ▲ {PSHORT} significantly better · ▼ comparator better (Holm)',
                 fontsize=15, fontweight='bold', x=.02, ha='left')
    fig.tight_layout(); fig.subplots_adjust(wspace=.9); fsave(fig, 'fig15_independent')

# Figure 6 · contrast bins: where the proposed model differs from each comparator
g = BINS_T[(BINS_T.cohort == PRIMARY['cohort'])]
fig, axes = plt.subplots(1, len(SOURCES), figsize=(9.8 * len(SOURCES), .75 * len(COMPARATORS) + 2.6), squeeze=False)
for ax, s in zip(axes[0], SOURCES):
    h = g[g.source == s]
    piv = h.pivot(index='comparator', columns='bin', values='delta').reindex(index=COMPARATORS, columns=BINS)
    cnt = h.pivot(index='comparator', columns='bin', values='n').reindex(index=COMPARATORS, columns=BINS)
    vals = piv.to_numpy(dtype=float); im = ax.imshow(vals, cmap='RdBu', norm=TwoSlopeNorm(0, -.3, .3), aspect='auto')
    for a in range(vals.shape[0]):
        for b in range(vals.shape[1]):
            if np.isfinite(vals[a, b]):
                ax.text(b, a, f'{vals[a, b]:+.3f}\nn={int(cnt.iloc[a, b])}', ha='center', va='center', fontsize=8.5, color='white' if abs(vals[a, b]) > .18 else 'black')
    ax.set_xticks(range(len(BINS)), BINS, rotation=20)
    ax.set_yticks(range(len(COMPARATORS)), [fname(f) for f in COMPARATORS] if ax is axes[0, 0] else [])
    ax.grid(False); ax.set_title(f"{CLAB[PRIMARY['cohort']]} · {SLAB[s]}")
fig.colorbar(im, ax=list(axes[0]), shrink=.85, pad=.02, label=f'Δ Dice, {PSHORT} − comparator (blue: {PSHORT} better)')
fig.suptitle(f'Figure 6 · Where {PSHORT} differs: tumor attenuation bins (descriptive)', fontsize=15, fontweight='bold', x=.02, ha='left')
fsave(fig, 'fig06_bins')

# Figure 7 · robustness to fully automatic localization
AUTO_COHORTS = [c for c in COHORTS if {'auto', 'gt'} <= set(cohort_sources(c))]   # cohorts with both ROI sources
if AUTO_COHORTS:
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.4), gridspec_kw=dict(width_ratios=[1.1, 1]))
    drops = []
    for f in FAMILIES:
        for j, c in enumerate(AUTO_COHORTS):
            a = SUMM[(SUMM.cohort == c) & (SUMM.source == 'gt') & (SUMM.family == f)].dice.iloc[0]
            b = SUMM[(SUMM.cohort == c) & (SUMM.source == 'auto') & (SUMM.family == f)].dice.iloc[0]
            axes[0].plot([j * 3, j * 3 + 1], [a, b], '-' + fmark(f), color=fcol(f), lw=3.2 if is_prop(f) else 1.5,
                         ms=16 if is_prop(f) else 6, label=fname(f) if j == 0 else None, zorder=3 if is_prop(f) else 2)
            drops.append(dict(family=f, cohort=c, ref=a, auto=b, retained=b / a if a else np.nan))
    axes[0].set_xticks([j * 3 + k for j in range(len(AUTO_COHORTS)) for k in (0, 1)],
                       [f'{CSHORT[c]}\nreference ROI' if k == 0 else f'{CSHORT[c]}\nautomatic ROI' for c in AUTO_COHORTS for k in (0, 1)])
    axes[0].set(ylabel='mean tumor Dice', title='Dice with the label-derived vs the automatic ROI'); axes[0].legend(fontsize=8.5, loc='lower left')
    dr = pd.DataFrame(drops).groupby('family').retained.mean().reindex(FAMILIES).sort_values()
    axes[1].barh(range(len(dr)), 100 * dr.values, color=[fcol(f) for f in dr.index], alpha=.85, edgecolor=['black' if is_prop(f) else 'none' for f in dr.index])
    for i, (f, v) in enumerate(dr.items()): axes[1].text(100 * v + .6, i, f'{100 * v:.1f}%', va='center', fontsize=10, fontweight=fw(f))
    axes[1].set_yticks(range(len(dr)), [fname(f) for f in dr.index]); style_ticks(axes[1], dr.index); axes[1].grid(axis='y', visible=False)
    axes[1].set(xlabel='Dice retained with automatic localization (% of reference-ROI Dice)', title='Robustness to automatic localization')
    fig.suptitle('Figure 7 · From the label-derived ROI to fully automatic localization', fontsize=15, fontweight='bold', x=.02, ha='left')
    fig.tight_layout(); fsave(fig, 'fig07_roi_effect')

# Figure 8 · what the relative-attenuation channel shows the network, on development-validation tumors (never on the evaluation cohorts).
#            Predictions come from exactly the evaluated pipeline (nnUNetv2_predict; two-pass for the RA models).
vprop = VAL_EV[(PROPOSED, 'val', 'gt')]; vabl = VAL_EV[(ABLATION, 'val', 'gt')].set_index('case_id').dice_tumor
picks = []
for b in BINS:
    h = vprop[vprop.positive.astype(bool) & (vprop.bin == b)]
    if len(h): picks.append(h.loc[(h.dice_tumor - h.dice_tumor.median()).abs().idxmin()])
ids8 = [str(p['case_id']) for p in picks]
rows8 = [r for r in val_df.itertuples() if str(r.case_id) in ids8]
RA_LAST.clear()
P8 = {key: {str(r.case_id): prob for r, prob, lab, _ in nnunet_stream(rows8, 'val', 'gt', key, keep_ra=key == PROPOSED)} for key in (ABLATION, PROPOSED)}
titles = ['CT · reference tumour\n+ parenchyma reference (pass 1)', 'relative attenuation (z), soft tissue\nblue = darker than own parenchyma',
          'tumour probability\nMedNeXt + anatomy (no RA)', f'tumour probability\n{PSHORT}',
          f'probability difference\n{PSHORT} − no RA', 'segmentations compared\n(tumour probability ≥ 0.5)']
F8 = dict(tumor='#39FF14', panc='#FFD60A', abl='#00E5FF', prop='#FF4FD8')
VD = 0.5

def _halo(ax, m, c, lw=1.4, ls='-'):
    m = np.asarray(m, float)
    if not (m > .5).any(): return
    ax.contour(m, [.5], colors=['black'], linewidths=lw + 1.6, linestyles=ls)
    ax.contour(m, [.5], colors=[c], linewidths=lw, linestyles=ls)

def _ov(ax, ct, over, cmap, vmin, vmax, hide, alpha):
    ax.imshow(win(ct), cmap='gray')
    return ax.imshow(np.ma.masked_where(hide, over), cmap=cmap, vmin=vmin, vmax=vmax, alpha=alpha)

rows_ = []
for row in picks:
    cid = str(row['case_id']); r = next(x for x in rows8 if str(x.case_id) == cid)
    img, lab = load_case(r, mmap=False); lab = np.asarray(lab); z = tumor_slice(lab); box = zoom_box(lab[z], 112)
    ra, ref, info = RA_LAST[cid]; pa, pb = P8[ABLATION][cid][2].numpy(), P8[PROPOSED][cid][2].numpy()
    rows_.append(dict(row=row, cid=cid, info=info, ct=img[z][box], tum=(lab[z] == 2)[box], ref=ref[z][box],
                      ra=ra[z][box], pa=pa[z][box], pb=pb[z][box]))
n8 = len(rows_); H8 = 3.25 * n8 + 2.8
fig, axes = plt.subplots(n8, 6, figsize=(20, H8), squeeze=False)
for i, q in enumerate(rows_):
    row, ax = q['row'], axes[i]
    da, db = float(vabl.get(q['cid'], np.nan)), float(row['dice_tumor'])
    ax[0].imshow(win(q['ct']), cmap='gray'); _halo(ax[0], q['ref'], F8['panc'], 1.2, '--'); _halo(ax[0], q['tum'], F8['tumor'], 1.7)
    ax[0].set_title(f"{q['cid']} · ΔHU {row['dHU']:+.0f}\nreference median {q['info']['ref_median_hu']:.0f} HU · SD {q['info']['ref_sd_hu']:.0f} HU", fontsize=8.5)
    h_, w_ = q['ct'].shape; px = 10 / C.spacing[2]
    ax[0].plot([w_ * .06, w_ * .06 + px], [h_ * .93] * 2, color='white', lw=3, solid_capstyle='butt')
    ax[0].text(w_ * .06 + px / 2, h_ * .9, '1 cm', color='white', ha='center', va='bottom', fontsize=8, fontweight='bold')
    im_ra = _ov(ax[1], q['ct'], q['ra'], 'RdBu_r', -4, 4, q['ct'] < -50, .8); _halo(ax[1], q['tum'], F8['tumor'], 1.4)
    for j, (p, d_, c_) in enumerate([(q['pa'], da, F8['abl']), (q['pb'], db, F8['prop'])]):
        im_p = _ov(ax[2 + j], q['ct'], p, 'inferno', 0, 1, p < .05, .6)
        _halo(ax[2 + j], q['tum'], F8['tumor'], 1.4); _halo(ax[2 + j], p >= .5, c_, 1.3, '--')
        ax[2 + j].set_title(f'case Dice {d_:.3f}', fontsize=9)
    dd = q['pb'] - q['pa']
    im_d = _ov(ax[4], q['ct'], dd, 'PuOr_r', -VD, VD, np.abs(dd) < .02, .9); _halo(ax[4], q['tum'], F8['tumor'], 1.4)
    ax[4].set_title(f"mean Δ in tumour {float(dd[q['tum']].mean()):+.3f}" if q['tum'].any() else '', fontsize=9)
    ax[5].imshow(win(q['ct']), cmap='gray'); _halo(ax[5], q['tum'], F8['tumor'], 1.8)
    _halo(ax[5], q['pa'] >= .5, F8['abl'], 1.3, '--'); _halo(ax[5], q['pb'] >= .5, F8['prop'], 1.5)
    dD = db - da
    ax[5].set_title(f'Dice {da:.3f} → {db:.3f} ({dD:+.3f})', fontsize=9, fontweight='bold',
                    color=PAL['ok'] if dD > .01 else PAL['base'] if dD < -.01 else PAL['fg'])
    for a_ in ax: a_.axis('off')
    ax[0].text(-.06, .5, str(row['bin']).upper(), transform=ax[0].transAxes, rotation=90, va='center', ha='right',
               color=BIN_COL[row['bin']], fontsize=12, fontweight='bold')
fig.subplots_adjust(left=.035, right=.985, top=1 - 1.95 / H8, bottom=1.0 / H8, hspace=.34, wspace=.05)
for j, t in enumerate(titles):
    axes[0, j].annotate(t, xy=(.5, 1), xycoords='axes fraction', xytext=(0, 30), textcoords='offset points',
                        ha='center', va='bottom', fontsize=10, fontweight='bold')
for cols, im_, lab_, ext in [((1, 1), im_ra, 'relative attenuation (z)', 'neither'), ((2, 3), im_p, 'tumour probability', 'neither'),
                             ((4, 4), im_d, f'Δ probability (orange: {PSHORT} higher)', 'both')]:
    p0, p1 = axes[-1, cols[0]].get_position(), axes[-1, cols[1]].get_position()
    cax = fig.add_axes([p0.x0 + .01, p0.y0 - .55 / H8, p1.x1 - p0.x0 - .02, .14 / H8])
    fig.colorbar(im_, cax=cax, orientation='horizontal', extend=ext).set_label(lab_, fontsize=9)
fig.legend(handles=[Line2D([0], [0], color=F8['tumor'], lw=2.4, label='reference tumour'),
                    Line2D([0], [0], color=F8['panc'], lw=2, ls='--', label='parenchyma reference (pass 1, predicted)'),
                    Line2D([0], [0], color=F8['abl'], lw=2, ls='--', label='MedNeXt + anatomy (no RA) · p ≥ 0.5'),
                    Line2D([0], [0], color=F8['prop'], lw=2, label=f'{PSHORT} · p ≥ 0.5')],
           loc='upper center', ncol=4, bbox_to_anchor=(.5, 1 - .55 / H8), fontsize=10, frameon=False)
fig.suptitle(f'Figure 8 · What the relative-attenuation channel shows {PSHORT} (development validation, one tumour per attenuation bin)',
             fontsize=15, fontweight='bold', y=1 - .18 / H8)
fsave(fig, 'fig08_ra_interpretability')
del P8; RA_LAST.clear(); gc.collect()
stage_mark('figures'); show_stages()