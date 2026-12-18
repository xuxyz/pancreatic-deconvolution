"""Count loading, reference construction and baseline inference.

Run from any directory: .venv/bin/python src/run_interim.py
All random streams derive from the recorded seed. Feature selection is repeated
inside each reference split. No test expression informs fitting or gene selection.
"""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse
import gzip
import json
import tarfile
import time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models import constrained_ls, laplace, variational, metropolis
from fetch_data import main as provenance

TYPES = ['alpha', 'beta', 'delta', 'gamma', 'ductal']
COLORS = plt.get_cmap('tab20').colors
FIG = ROOT / 'results/figures'
TABLE = ROOT / 'results/tables'


def load_counts():
    cache = ROOT / 'data/processed'
    cache.mkdir(parents=True, exist_ok=True)
    if (cache / 'counts.npz').exists():
        return sparse.load_npz(cache / 'counts.npz'), pd.read_csv(cache / 'cells.csv'), np.load(cache / 'genes.npy', allow_pickle=False)
    matrices, metas = [], []
    genes = None
    with tarfile.open(ROOT / 'data/raw/GSE84133_RAW.tar') as archive:
        for member in archive.getmembers():
            if '_human' not in member.name:
                continue
            donor = member.name.split('_')[1]
            print('Loading', donor, flush=True)
            with gzip.open(archive.extractfile(member), 'rt') as stream:
                header = stream.readline().rstrip('\n').split(',')
            these_genes = np.array(header[3:])
            if genes is not None:
                assert np.array_equal(genes, these_genes), 'Gene order differs between donors'
            genes = these_genes
            dtype = {name: np.int32 for name in these_genes}
            with gzip.open(archive.extractfile(member), 'rt') as stream:
                for chunk in pd.read_csv(stream, chunksize=200, dtype=dtype):
                    vals = chunk.iloc[:, 3:].to_numpy(dtype=np.int32)
                    assert vals.min() >= 0
                    matrices.append(sparse.csr_matrix(vals))
                    metas.append(pd.DataFrame({'cell_id': chunk.iloc[:, 0], 
                                               'cell_type': chunk.assigned_cluster, 'donor': donor}))
    counts = sparse.vstack(matrices, format='csr')
    meta = pd.concat(metas, ignore_index=True)
    assert not meta.cell_id.duplicated().any()
    assert len(set(genes)) == len(genes)
    sparse.save_npz(cache / 'counts.npz', counts)
    meta.to_csv(cache / 'cells.csv', index=False)
    np.save(cache / 'genes.npy', genes)
    return counts, meta, genes


def savefig(name):
    plt.savefig(FIG / (name + '.png'), dpi=180, bbox_inches='tight')
    plt.savefig(FIG / (name + '.svg'), bbox_inches='tight')
    plt.close()


def eda(counts, meta, genes, seed):
    meta = meta.copy()
    meta['total_umis'] = np.asarray(counts.sum(axis=1)).ravel()
    meta['detected_genes'] = counts.getnnz(axis=1)
    assert (meta.total_umis > 0).all()
    meta.to_csv(TABLE / 'cell_qc.csv', index=False)
    ct = pd.crosstab(meta.cell_type, meta.donor)
    ct.to_csv(TABLE / 'cell_types_by_donor.csv')
    plt.figure(figsize=(7, 4))
    bottom = np.zeros(ct.shape[1])
    for j, (name, row) in enumerate(ct.iterrows()):
        plt.bar(ct.columns, row, bottom=bottom, label=name, color=COLORS[j % len(COLORS)])
        bottom += row.to_numpy()
    plt.ylabel('Annotated cells')
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    plt.title('Cell composition varies across four donors')
    plt.tight_layout()
    savefig('cell_composition')
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    for donor, sub in meta.groupby('donor'):
        ax[0].hist(np.log10(sub.total_umis), bins=35, alpha=.4, label=donor)
        ax[1].hist(sub.detected_genes, bins=35, alpha=.4)
    ax[0].set(xlabel='log10 total UMIs per cell', ylabel='Cells')
    ax[1].set(xlabel='Detected genes per cell', ylabel='Cells')
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    savefig('cell_qc')
    normed = sparse.diags(1e4 / meta.total_umis.to_numpy()) @ counts.astype(np.float32)
    normed.data = np.log1p(normed.data)
    mean = np.asarray(normed.mean(axis=0)).ravel()
    var = np.asarray(normed.power(2).mean(axis=0)).ravel() - mean**2
    features = np.argsort(var)[-2000:]
    pca = PCA(n_components=2, svd_solver='randomized', random_state=seed)
    scores = pca.fit_transform(normed[:, features].toarray())
    out = meta[['cell_id', 'donor', 'cell_type']].copy()
    out['PC1'], out['PC2'] = scores[:, 0], scores[:, 1]
    out.to_csv(TABLE / 'pca_scores.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col in zip(axes, ['cell_type', 'donor']):
        for j, (name, sub) in enumerate(out.groupby(col)):
            ax.scatter(sub.PC1, sub.PC2, s=3, alpha=.5, label=name, rasterized=True, color=COLORS[j % len(COLORS)])
        ax.set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',
               ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', title='Colored by ' + col.replace('_', ' '))
        ax.legend(fontsize=6, markerscale=2, loc='best')
    fig.tight_layout()
    savefig('pca')
    markers = [g for g in ['GCG', 'INS', 'SST', 'PPY', 'PRSS1', 'KRT19', 'COL1A1', 'PECAM1'] if g in genes]
    labels = sorted(meta.cell_type.unique())
    heat = np.stack([np.asarray(normed[meta.cell_type.eq(t).to_numpy()][:, np.isin(genes, markers)].mean(axis=0)).ravel() for t in labels])
    plt.figure(figsize=(7, 5))
    plt.imshow(heat, aspect='auto', cmap='viridis')
    plt.yticks(range(len(labels)), labels)
    plt.xticks(range(len(markers)), genes[np.isin(genes, markers)], rotation=45, ha='right')
    plt.colorbar(label='Mean log(1 + counts per 10,000)')
    plt.title('Marker expression supports supplied cell annotations')
    plt.tight_layout()
    savefig('marker_expression')
    summary = {'n_cells': len(meta), 'n_genes': len(genes), 'n_donors': meta.donor.nunique(),
               'n_cell_types': meta.cell_type.nunique(), 'zero_fraction': 1 - counts.nnz / np.prod(counts.shape),
               'median_umis': float(meta.total_umis.median()), 'median_detected_genes': float(meta.detected_genes.median()),
               'pca_variance_explained': pca.explained_variance_ratio_.tolist(),
               'analysis_types': TYPES, 'cells_in_analysis_types': int(meta.cell_type.isin(TYPES).sum()),
               'qc_policy': 'Use published filtered cells and annotations; no new cell QC thresholds. Exclude all other types from mixtures and references.',
               'eda_policy': 'EDA PCA uses all cells; it is not used for feature selection or fitting.'}
    (ROOT / 'results/data_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def reference(counts, meta, ids, n_genes, fixed_features=None):
    """Equal-donor profiles, reference-only marker-like feature selection."""
    per_donor = []
    for donor in sorted(meta.iloc[ids].donor.unique()):
        columns = []
        for t in TYPES:
            selected = ids[(meta.iloc[ids].donor.to_numpy() == donor) & (meta.iloc[ids].cell_type.to_numpy() == t)]
            if not len(selected):
                raise ValueError(f'Reference donor {donor} lacks {t}')
            summed = np.asarray(counts[selected].sum(axis=0)).ravel().astype(float)
            columns.append(summed)
        per_donor.append(np.stack(columns, axis=1))
    # Average whole-transcriptome probabilities equally across donors.
    prob = np.mean([a / a.sum(axis=0) for a in per_donor], axis=0)
    score = prob / (prob.mean(axis=1, keepdims=True) + 1e-10) * np.sqrt(prob)
    picks = set()
    for k in range(len(TYPES)):
        picks.update(np.argsort(-score[:, k])[:n_genes // len(TYPES)])
    for g in np.argsort(-score.max(axis=1)):
        if len(picks) >= n_genes:
            break
        picks.add(g)
    selected_genes = np.array(sorted(picks)) if fixed_features is None else np.asarray(fixed_features)
    profiles = []
    for a in per_donor:
        smoothed = a[selected_genes] + .5
        profiles.append(smoothed / smoothed.sum(axis=0))
    phi = np.mean(profiles, axis=0)
    assert np.allclose(phi.sum(axis=0), 1)
    return phi, selected_genes


def mixture(counts, meta, pool, features, rng, n_cells=100):
    cell_counts = rng.multinomial(n_cells, rng.dirichlet(np.ones(len(TYPES))))
    parts, source_ids = [], []
    for t, n in zip(TYPES, cell_counts):
        ids = pool[meta.iloc[pool].cell_type.to_numpy() == t]
        if not len(ids):
            raise ValueError('Mixture pool lacks ' + t)
        chosen = rng.choice(ids, size=n, replace=True)
        source_ids.extend(meta.iloc[chosen].cell_id.tolist())
        parts.append(np.asarray(counts[chosen][:, features].sum(axis=0)).ravel())
    parts = np.array(parts, dtype=float)
    total = parts.sum()
    assert total > 0
    return parts.sum(axis=0) / total, parts.sum(axis=1) / total, cell_counts / n_cells, source_ids


def records(draws, truth, common, method):
    means = draws.mean(axis=0)
    lo, hi = np.quantile(draws, [.05, .95], axis=0)
    return [dict(common, method=method, cell_type=t, truth=float(truth[k]), estimate=float(means[k]),
                 lower=float(lo[k]), upper=float(hi[k]), covered=bool(lo[k] <= truth[k] <= hi[k]),
                 width=float(hi[k] - lo[k])) for k, t in enumerate(TYPES)]


def run(args):
    start = time.time()
    for p in [FIG, TABLE, ROOT / 'data/processed']:
        p.mkdir(parents=True, exist_ok=True)
    if not (ROOT / "data/processed/counts.npz").exists():
        provenance()
    rng = np.random.default_rng(args.seed)
    counts, meta, genes = load_counts()
    print('Loaded', counts.shape, flush=True)
    summary = eda(counts, meta, genes, args.seed)
    all_ids = np.flatnonzero(meta.cell_type.isin(TYPES))
    output, diagnostic, truth_rows = [], [], []
    fold_manifest = []
    for donor_index, donor in enumerate(sorted(meta.donor.unique())):
        print('Evaluating donor', donor, flush=True)
        test = all_ids[meta.iloc[all_ids].donor.to_numpy() == donor]
        cross_ref = all_ids[meta.iloc[all_ids].donor.to_numpy() != donor]
        same_ref, same_pool = [], []
        for t in TYPES:
            ids = rng.permutation(test[meta.iloc[test].cell_type.to_numpy() == t])
            assert len(ids) >= 4
            same_ref.extend(ids[:len(ids) // 2]); same_pool.extend(ids[len(ids) // 2:])
        same_ref, same_pool = np.array(same_ref), np.array(same_pool)
        assert not set(same_ref) & set(same_pool)
        for scenario in ['held_out_donor', 'same_donor', 'model_matched']:
            reference_ids = same_ref if scenario == 'same_donor' else cross_ref
            # Pair empirical scenarios on identical mixture cells, genes, compositions,
            # and multinomial observations. Only reference profiles differ.
            mixture_ids = same_pool
            assert not set(reference_ids) & set(mixture_ids)
            phi, features = reference(counts, meta, reference_ids, args.genes,
                                      fixed_features=outer_features if scenario == 'same_donor' else None)
            if scenario == 'held_out_donor':
                outer_features = features
            mixture_rng = np.random.default_rng(args.seed + 10000 + donor_index)
            pd.DataFrame(phi, index=genes[features], columns=TYPES).to_csv(TABLE / f'reference_{donor}_{scenario}.csv')
            fold_manifest.append({'donor': donor, 'scenario': scenario, 'n_reference_cells': len(reference_ids),
                                  'n_mixture_pool_cells': 0 if scenario == 'model_matched' else len(mixture_ids), 'n_genes': len(features),
                                  'reference_cell_ids': meta.iloc[reference_ids].cell_id.tolist(),
                                  'mixture_pool_cell_ids': [] if scenario == 'model_matched' else meta.iloc[mixture_ids].cell_id.tolist(),
                                  'gene_names': genes[features].tolist()})
            for mix in range(args.mixtures):
                if scenario == 'model_matched':
                    # Prior-predictive calibration control: no pseudo-cells or test expression.
                    truth = mixture_rng.dirichlet(np.ones(len(TYPES)))
                    prob = phi @ truth
                    cell_fraction = np.full(len(TYPES), np.nan)
                    source_ids = []
                else:
                    prob, truth, cell_fraction, source_ids = mixture(counts, meta, mixture_ids, features, mixture_rng)
                for depth in args.depths:
                    y = mixture_rng.multinomial(depth, prob)
                    common = {'donor': donor, 'scenario': scenario, 'mixture': mix, 'depth': depth}
                    for k, t in enumerate(TYPES):
                        truth_rows.append(dict(common, cell_type=t, cell_fraction=cell_fraction[k], rna_fraction=truth[k]))
                    ls = constrained_ls(y, phi)
                    for k, t in enumerate(TYPES):
                        output.append(dict(common, method='simplex_LS', cell_type=t, truth=truth[k], estimate=ls[k]))
                    samples, mode, cov, grad = laplace(y, phi, rng)
                    output.extend(records(samples, truth, common, 'fixed_Laplace'))
                    # One prespecified mixture and depth per scenario/donor: a diagnostic subset, not broad VI evaluation.
                    if mix == 0 and depth == args.depths[0] and not args.skip_mcmc:
                        print('  Inference check:', scenario, flush=True)
                        np.savez_compressed(ROOT / f'data/processed/check_{donor}_{scenario}.npz',
                                            y=y, phi=phi, truth=truth, genes=genes[features], source_cell_ids=np.array(source_ids))
                        for full, name in [(False, 'fixed_meanfield_VI'), (True, 'fixed_fullcov_VI')]:
                            draws, info = variational(y, phi, mode, cov, rng, full=full)
                            repeat, repeat_info = variational(y, phi, mode, cov, rng, full=full)
                            info['repeat_max_mean_difference'] = float(np.max(np.abs(draws.mean(axis=0) - repeat.mean(axis=0))))
                            info['repeat_success'] = repeat_info['success']
                            diagnostic.append(dict(common, method=name, **info))
                            output.extend(records(draws, truth, common, name))
                        chains, info = metropolis(y, phi, mode, cov, rng)
                        diagnostic.append(dict(common, method='fixed_MCMC', **info))
                        output.extend(records(chains.reshape(-1, len(TYPES)), truth, common, 'fixed_MCMC'))
                        np.savez_compressed(ROOT / f'data/processed/chains_{donor}_{scenario}.npz', chains=chains)
                        if donor == 'human1':
                            fig, axes = plt.subplots(2, 1, figsize=(8, 4), sharex=True)
                            for chain in chains:
                                axes[0].plot(chain[:, 1], alpha=.5, lw=.5)
                                axes[1].plot(chain[:, 0], alpha=.5, lw=.5)
                            axes[0].set(ylabel='Beta RNA fraction', title='Four independent MCMC chains: ' + scenario)
                            axes[1].set(ylabel='Alpha RNA fraction', xlabel='Retained iteration')
                            fig.tight_layout()
                            savefig('mcmc_trace_' + scenario)
    pred = pd.DataFrame(output)
    pred['absolute_error'] = np.abs(pred.estimate - pred.truth)
    pred['squared_error'] = (pred.estimate - pred.truth)**2
    pred.to_csv(TABLE / 'predictions.csv', index=False)
    pd.DataFrame(truth_rows).to_csv(TABLE / 'mixture_truth.csv', index=False)
    pd.DataFrame(diagnostic).to_csv(TABLE / 'inference_diagnostics.csv', index=False)
    (ROOT / 'results/folds.json').write_text(json.dumps(fold_manifest, indent=2) + '\n')
    # Per-donor summaries are primary: synthetic mixtures are not independent donors.
    summaries = pred.groupby(['scenario', 'method', 'donor', 'depth']).agg(
        mae=('absolute_error', 'mean'), mse=('squared_error', 'mean'),
        coverage_90=('covered', 'mean'), mean_width=('width', 'mean'), n_type_estimates=('truth', 'size')).reset_index()
    summaries['rmse'] = np.sqrt(summaries.pop('mse'))
    summaries.to_csv(TABLE / 'metrics_by_donor.csv', index=False)
    pred['contribution_bin'] = pd.cut(pred.truth, [-1e-12, 0, .05, .2, 1.],
                                      labels=['exactly_zero', '(0, 0.05]', '(0.05, 0.2]', '(0.2, 1]'])
    pred.groupby(['scenario', 'method', 'donor', 'depth', 'contribution_bin'], observed=True).agg(
        mae=('absolute_error', 'mean'), coverage_90=('covered', 'mean'), mean_width=('width', 'mean'),
        n_type_estimates=('truth', 'size')).to_csv(TABLE / 'metrics_by_contribution.csv')
    pred.groupby(['scenario', 'method', 'donor', 'depth', 'cell_type']).agg(
        mae=('absolute_error', 'mean'), coverage_90=('covered', 'mean'), mean_width=('width', 'mean'),
        n_type_estimates=('truth', 'size')).to_csv(TABLE / 'metrics_by_cell_type.csv')
    overall = summaries.groupby(['scenario', 'method', 'depth']).agg(
        mae=('mae', 'mean'), rmse=('rmse', 'mean'), coverage_90=('coverage_90', 'mean'),
        mean_width=('mean_width', 'mean'), n_donors=('donor', 'nunique')).reset_index()
    overall.to_csv(TABLE / 'metrics_macro.csv', index=False)
    diagnostic_keys = pred.loc[pred.method.eq('fixed_MCMC'), ['donor', 'scenario', 'mixture', 'depth']].drop_duplicates()
    if len(diagnostic_keys):
        paired = pred.merge(diagnostic_keys, on=['donor', 'scenario', 'mixture', 'depth'])
        paired.groupby(['scenario', 'method', 'depth']).agg(
            mae=('absolute_error', 'mean'), coverage_90=('covered', 'mean'), mean_width=('width', 'mean'),
            n_type_estimates=('truth', 'size')).to_csv(TABLE / 'inference_subset_metrics.csv')
        ref = paired[paired.method.eq('fixed_MCMC')][['donor', 'scenario', 'mixture', 'depth', 'cell_type', 'estimate', 'width']]
        comparison = paired.merge(ref, on=['donor', 'scenario', 'mixture', 'depth', 'cell_type'], suffixes=('', '_mcmc'))
        comparison['width_ratio_to_mcmc'] = comparison.width / comparison.width_mcmc
        comparison['mean_difference_from_mcmc'] = comparison.estimate - comparison.estimate_mcmc
        comparison.to_csv(TABLE / 'inference_comparison.csv', index=False)
    plot_results(pred, overall)
    config = vars(args).copy()
    config.update({'elapsed_seconds': time.time() - start, 'cell_types': TYPES,
                   'primary_models': ['simplex_LS', 'fixed_Laplace'], 'prior': 'Dirichlet(1,1,1,1,1)',
                   'depth_definition': 'UMIs sampled over the selected genes, not whole-transcriptome read depth',
                   'sampling': 'Empirical mixtures: 100 cells with replacement within cell type; composition drawn Dirichlet(1) then multinomial. Model-matched controls: continuous Dirichlet(1) RNA fractions, then Multinomial(L, Phi theta), no sampled cells.',
                   'reference': 'Per-donor type pseudobulk with 0.5 count smoothing per selected gene, averaged equally across reference donors',
                   'inference_subset': 'mixture index 0 at first listed depth, for each donor and scenario',
                   'paired_controls': 'Empirical held-out and same-donor scenarios use identical genes selected on outer reference donors, identical mixture-pool cells, composition and observed y. Half the target donor cells form the mixture pool; the other half are used only for the same-donor reference.',
                   'status': 'This run contains fixed-reference baselines and inference diagnostics. A separate uncertain-reference pilot is recorded in reference_pilot_config.json. BayesPrism, larger-donor and external simulator runs are not completed.'})
    (ROOT / 'results/run_config.json').write_text(json.dumps(config, indent=2) + '\n')
    print(overall.to_string(index=False), flush=True)
    print('Elapsed seconds:', round(time.time() - start), flush=True)


def plot_results(pred, overall):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for scenario, color in zip(['model_matched', 'same_donor', 'held_out_donor'], ['#228833', '#4477aa', '#cc6677']):
        sub = overall[(overall.scenario == scenario) & (overall.method == 'fixed_Laplace')]
        label = scenario.replace('_', ' ')
        axes[0].plot(sub.depth, sub.mae, 'o-', color=color, label=label)
        axes[1].plot(sub.depth, sub.coverage_90, 'o-', color=color)
        axes[2].plot(sub.depth, sub.mean_width, 'o-', color=color)
    for ax in axes:
        ax.set_xscale('log'); ax.set_xlabel('UMIs over selected genes')
    axes[0].set_ylabel('Mean absolute RNA-fraction error')
    axes[0].legend(fontsize=7)
    axes[1].set_ylabel('Empirical coverage of 90% intervals')
    axes[1].axhline(.9, color='k', ls='--', lw=1); axes[1].set_ylim(0, 1.02)
    axes[2].set_ylabel('Mean 90% interval width')
    fig.suptitle('Fixed-reference Laplace baseline; four-donor macro averages', fontsize=11)
    fig.tight_layout()
    savefig('calibration_by_depth')
    sub = pred[pred.method.eq('simplex_LS') & pred.scenario.eq('held_out_donor')]
    fig, ax = plt.subplots(figsize=(4.5, 4))
    for t, rows in sub.groupby('cell_type'):
        ax.scatter(rows.truth, rows.estimate, s=8, alpha=.5, label=t)
    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.set(xlabel='True selected-gene RNA fraction', ylabel='Simplex least-squares estimate')
    ax.legend(fontsize=7); fig.tight_layout()
    savefig('baseline_predictions')
    sub = pred[pred.method.eq('fixed_MCMC')]
    if len(sub):
        checks = pred.merge(sub[['donor', 'scenario', 'mixture', 'depth', 'cell_type']],
                            on=['donor', 'scenario', 'mixture', 'depth', 'cell_type'])
        means = checks.groupby(['scenario', 'method']).width.mean().unstack()
        means.plot.bar(figsize=(8, 3.5))
        plt.ylabel('Mean 90% interval width'); plt.xlabel('Prespecified diagnostic subset')
        plt.xticks(rotation=0); plt.legend(fontsize=7); plt.tight_layout()
        savefig('inference_interval_widths')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=4762)
    parser.add_argument('--genes', type=int, default=500)
    parser.add_argument('--mixtures', type=int, default=20)
    parser.add_argument('--depths', nargs='+', type=int, default=[2000, 20000])
    parser.add_argument('--skip-mcmc', action='store_true')
    run(parser.parse_args())
