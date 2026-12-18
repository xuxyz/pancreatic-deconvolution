"""Reference variation and calibration diagnostics.

Run .venv/bin/python src/final_diagnostics.py from the project root.
The common panel is descriptive only. No post-interim outputs feed model fitting.
"""
import json
import numpy as np
import pandas as pd
from full_suite import ROOT, TYPES, dataset, reference, seed_for, laplace
import matplotlib.pyplot as plt

BASE = ROOT / 'results/full'
ATLAS = BASE / 'islet48_main'
OUT = BASE / 'final_diagnostics'


def donor_spread():
    """Compare observed across-donor SD to the Dirichlet-multinomial prediction."""
    donors = json.loads((ATLAS / 'config.json').read_text())['eligible_donors']
    scores = pd.read_csv(ATLAS / 'kappa_tuning.csv')
    k = scores.groupby(['outer_donor', 'kappa']).score.mean().unstack().idxmax(axis=1)
    assert set(k.index) == set(donors) and k.eq(10000).all()
    x, meta, genes = dataset('islet48')
    keep = np.flatnonzero(meta.donor.isin(donors) & meta.cell_type.isin(TYPES))
    # Use one common gene denominator to compare all 24 donors. Evaluation
    # instead uses a separate training-only panel for every held-out donor.
    _, panel = reference(x, meta, keep, 500)
    outputs = []
    for cell_type in ('alpha', 'beta'):
        counts = []
        for donor in donors:
            ids = np.flatnonzero(meta.donor.eq(donor) & meta.cell_type.eq(cell_type))
            counts.append(np.asarray(x[ids][:, panel].sum(axis=0)).ravel())
        counts = np.array(counts, dtype=float)
        sizes = counts.sum(axis=1, keepdims=True)
        freq = counts / sizes
        mean = freq.mean(axis=0)
        observed = freq.std(axis=0, ddof=1)
        # Var(Y_g / n) = mu*(1-mu)*(1+kappa/n)/(1+kappa).
        # Average the variance over the observed donor library sizes.
        expected = np.sqrt(mean * (1 - mean) * np.mean(1 + 10000 / sizes) / 10001)
        ratio = np.divide(observed, expected, out=np.full_like(mean, np.nan), where=expected>0)
        outputs.append(pd.DataFrame(dict(cell_type=cell_type, gene=genes[panel],
                                         mean_share=mean, observed_sd=observed,
                                         predicted_sd=expected, sd_ratio=ratio)))
    data = pd.concat(outputs, ignore_index=True)
    data.to_csv(OUT / 'donor_spread.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.35), sharey=True, sharex=True)
    for ax, (cell_type, group), marker in zip(axes, data.groupby('cell_type'), ['GCG','INS']):
        shown = group.loc[group.mean_share.gt(0) & group.observed_sd.gt(0)]
        ax.set(xscale='log', yscale='log', xlim=(1e-8, 1), ylim=(5e-8, .25))
        ax.set_axisbelow(True)
        ax.grid(which='major', color='#e6e9ed', linewidth=.55)
        ax.spines[['top','right']].set_visible(False)
        ax.scatter(shown.mean_share, shown.observed_sd, s=8, color='#226581', alpha=.65,
                   edgecolors='none', label='Observed across donors')
        curve = shown.sort_values('mean_share')
        ax.plot(curve.mean_share, curve.predicted_sd, color='#242331', lw=1.6, ls='--',
                label='Model at $\\kappa=10^4$')
        hit = shown.loc[shown.gene.eq(marker)].iloc[0]
        ax.scatter(hit.mean_share, hit.observed_sd, s=33, c='#b13e1b', zorder=3)
        ax.annotate(f'{marker}  {hit.sd_ratio:.1f}×', (hit.mean_share,hit.observed_sd),
                    xytext=(-9,0), textcoords='offset points', ha='right', va='center',
                    fontsize=9, weight='bold',color='#a33516')
        ax.set_title(f'{cell_type.capitalize()} cells', loc='left', weight='bold', fontsize=11)
        ax.set_xlabel('Mean share of panel counts', fontsize=10)
        ax.set_xticks([1e-8,1e-6,1e-4,1e-2,1])
        ax.tick_params(labelsize=9)
        print(cell_type, len(shown), 'genes plotted', hit.to_dict())
    axes[0].set_ylabel('Across-donor standard deviation', fontsize=10)
    axes[0].legend(loc='lower right', frameon=False, fontsize=8.5, handlelength=2.3)
    fig.tight_layout()
    for ext in ('svg','png'):
        fig.savefig(OUT / f'donor_spread.{ext}', dpi=200)
    plt.close(fig)


def paired_checks():
    predictions = pd.read_csv(ATLAS / 'predictions.csv')
    fixed = predictions[predictions.method.eq('fixed_Laplace')].copy()
    # Do errors recur across mixtures of the same donor and type? Remove the
    # average for each type and mixture index across donors before comparing.
    # Mixtures reuse donor cell pools, so this is a descriptive statistic.
    fixed['residual'] = fixed.estimate - fixed.truth
    persistence = []
    for (scenario, depth), group in fixed.groupby(['scenario','depth']):
        errors = group.pivot(index=['cell_type','donor'], columns='mixture', values='residual')
        assert errors.shape == (120,8) and not errors.isna().any().any()
        e = (errors - errors.groupby(level='cell_type').transform('mean')).to_numpy()
        others = (e.sum(axis=1, keepdims=True)-e)/(e.shape[1]-1)
        persistence.append(dict(scenario=scenario,depth=depth,
                                residual_correlation=np.corrcoef(e.ravel(),others.ravel())[0,1]))
    pd.DataFrame(persistence).to_csv(OUT/'error_persistence.csv',index=False)
    # Regenerate posterior draws for ALL held-out cases using original RNGs.
    # Choose [0, q90] uniformly, then stratify evaluation by known truth.
    # Zero inclusion is automatic. Tightness of the upper bound is informative.
    held = fixed[fixed.scenario.eq('held_out_donor')].copy()
    for cid, rows in held.groupby('case_id'):
        with np.load(ATLAS / 'cases' / f'{cid}.npz') as case:
            rng = np.random.default_rng(seed_for((cid, None)))
            draws, *_ = laplace(case['y'], case['phi'], rng)
        ordered = rows.set_index('cell_type').loc[TYPES]
        np.testing.assert_allclose(draws.mean(0), ordered.estimate, atol=1e-7)
        np.testing.assert_allclose(np.quantile(draws, [.05,.95], axis=0),
                                   ordered[['lower','upper']].values.T, atol=1e-7)
        limits = dict(zip(TYPES, np.quantile(draws, .9, axis=0)))
        held.loc[rows.index,'upper90'] = rows.cell_type.map(limits)
    assert len(held) == 384*5 and held.upper90.notna().all()
    held['upper_covers'] = held.truth <= held.upper90
    held[['case_id','donor','depth','mixture','cell_type','truth','upper90','upper_covers']].to_csv(
        OUT/'upper_limits.csv', index=False)
    rows = []
    for depth, p in held.groupby('depth'):
        for label, sub in [('all',p),('zero',p[p.truth.eq(0)]),('positive',p[p.truth.gt(0)])]:
            rows.append(dict(depth=depth, truth_group=label, components=len(sub), donors=sub.donor.nunique(),
                             coverage_upper=sub.upper_covers.mean(), median_limit=sub.upper90.median(),
                             p90_limit=sub.upper90.quantile(.9), coverage_central=sub.covered.mean()))
    # The zero/positive summaries pool components. The full panel is balanced.
    pd.DataFrame(rows).to_csv(OUT/'upper_summary.csv', index=False)
    idx = ['donor','depth','seed','mixture','cell_type']
    same = fixed[fixed.scenario.eq('same_donor')]
    paired = held.merge(same, on=idx, suffixes=('_held','_same'), validate='one_to_one')
    assert len(paired) == len(held) and np.allclose(paired.truth_held,paired.truth_same)
    rng = np.random.default_rng(4762)
    changes = []
    for depth, p in paired.groupby('depth'):
        assert p.donor.nunique()==24
        draws = rng.integers(0,24,(10000,24))
        for field in ['covered','absolute_error','width']:
            diff = p[field+'_same'].astype(float) - p[field+'_held'].astype(float)
            by_donor = diff.groupby(p.donor).mean().to_numpy()
            lo, hi = np.quantile(by_donor[draws].mean(axis=1), [.025,.975])
            changes.append(dict(depth=depth, metric=field, same_minus_held=by_donor.mean(),
                                lower=lo, upper=hi))
    pd.DataFrame(changes).to_csv(OUT/'reference_contrast.csv', index=False)


def table():
    """Separate matching populations. Never substitute Baron MAE for atlas MAE."""
    atlas = pd.read_csv(ATLAS/'metrics_macro.csv').query("scenario == 'held_out_donor'").copy()
    atlas['panel'] = 'A. Atlas (24 donors, 192 mixtures per depth)'
    bp = pd.read_csv(BASE/'r_comparisons/predictions.csv').query("scenario == 'held_out_donor'")
    baron = pd.read_csv(BASE/'baron_main/predictions.csv')
    joined = baron[baron.case_id.isin(bp.case_id) & baron.method.eq('fixed_Laplace')]
    assert joined.case_id.nunique()==24 and len(joined)==120
    for _, g in bp.groupby('method'):
        keys = ['case_id','cell_type']
        pd.testing.assert_series_equal(joined.set_index(keys).truth.sort_index(),g.set_index(keys).truth.sort_index())
    matched = pd.concat([joined,bp]).groupby(['method','depth','donor']).absolute_error.mean()
    b = matched.groupby(['method','depth']).mean().rename('mae').reset_index()
    b['panel'] = 'B. Matched Baron (4 donors, 12 mixtures per depth, point error only)'
    cols = ['panel','method','depth','mae','coverage','width']
    pd.concat([atlas,b])[cols].sort_values(['panel','method','depth']).to_csv(OUT/'table1.csv',index=False)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    table()
    donor_spread()
    paired_checks()
