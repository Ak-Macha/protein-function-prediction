"""Generate and validate the full factorial accuracy/efficiency figures."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from experiment_design import (
    CLASSIFIERS, REPRESENTATIONS, experiment_name, experiments, display_name,
)


def load_results(metrics_path, thresholds_path):
    metrics = pd.read_csv(metrics_path).set_index('method', verify_integrity=True)
    thresholds = pd.read_csv(thresholds_path)
    expected = {experiment.name for experiment in experiments()}
    if set(metrics.index) != expected or set(thresholds.method) != expected:
        raise ValueError('Expected all 17 completed methods; finish the benchmark first')
    if metrics.batch_size.nunique() != 1 or metrics.batch_size.iloc[0] < 1:
        raise ValueError('Methods must use the same validation batch size')
    for name, rows in thresholds.groupby('method'):
        rows = rows.sort_values('threshold')
        if len(rows) != 101 or not np.allclose(rows.threshold, np.linspace(0, 1, 101)):
            raise ValueError(f'Invalid threshold grid: {name}')
        best = rows.loc[rows.fscore.idxmax()]
        recorded = metrics.loc[name, ['restricted_mf_fmax', 'fmax_threshold',
                                      'fmax_precision', 'fmax_recall']].astype(float)
        if not np.allclose(best[['fscore', 'threshold', 'precision', 'recall']].astype(float),
                           recorded, rtol=0, atol=1e-12):
            raise ValueError(f'F-max or its operating point does not match: {name}')
    if not np.isfinite(metrics[['restricted_mf_fmax', 'micro_ap', 'fit_seconds',
                                'inference_seconds']].to_numpy()).all():
        raise ValueError('Nonfinite metrics')
    return metrics, thresholds


def save(figure, path):
    figure.savefig(path, dpi=220, bbox_inches='tight')
    plt.close(figure)


def heatmap(metrics, metric, title, output, timing=False):
    """Classifier rows by representation columns; exclude the shared baseline."""
    matrix = np.array([[metrics.loc[experiment_name(rep, clf), metric]
                        for rep in REPRESENTATIONS] for clf in CLASSIFIERS])
    fig, ax = plt.subplots(figsize=(9, 5), layout='constrained')
    if timing:
        positive = matrix[matrix > 0]
        norm = LogNorm(vmin=positive.min(), vmax=max(positive.max(), positive.min() * 1.0001)) if positive.size else None
        image = ax.imshow(matrix, cmap='viridis', norm=norm)
    else:
        image = ax.imshow(matrix, cmap='viridis', vmin=0, vmax=1)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            rgba = image.cmap(image.norm(value))
            brightness = .299 * rgba[0] + .587 * rgba[1] + .114 * rgba[2]
            ax.text(j, i, f'{value:.3g}' if timing else f'{value:.4f}',
                    ha='center', va='center', color='black' if brightness > .55 else 'white')
    ax.set_xticks(range(len(REPRESENTATIONS)), list(REPRESENTATIONS.values()), rotation=15, ha='right')
    ax.set_yticks(range(len(CLASSIFIERS)), list(CLASSIFIERS.values()))
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label='Seconds (log color scale)' if timing else 'Score')
    if not timing:
        ax.set_xlabel(f'Naive baseline: {metrics.loc["training_frequency", metric]:.4f}')
    save(fig, output)


def precision_recall(thresholds, representation, output):
    fig, ax = plt.subplots(figsize=(7.5, 5.2), layout='constrained')
    names = [('training_frequency', 'Naive baseline')] + [
        (experiment_name(representation, clf), label) for clf, label in CLASSIFIERS.items()]
    for name, label in names:
        rows = thresholds[thresholds.method == name].sort_values('threshold', ascending=False)
        ax.plot(rows.recall, rows.precision, label=label)
    ax.set(xlabel='Protein-averaged recall', ylabel='Protein-averaged precision',
           xlim=(0, 1.02), ylim=(0, 1.02), title=REPRESENTATIONS[representation])
    ax.legend()
    save(fig, output)


def pareto_frontier(metrics):
    """Return nondominated methods (minimize time, maximize F-max)."""
    times = metrics.inference_seconds.to_numpy()
    scores = metrics.restricted_mf_fmax.to_numpy()
    keep = []
    for i in range(len(metrics)):
        dominated = ((times <= times[i]) & (scores >= scores[i]) &
                     ((times < times[i]) | (scores > scores[i])))
        if not dominated.any():
            keep.append(i)
    return metrics.iloc[keep].sort_values('inference_seconds').index.tolist()


def efficiency(metrics, output):
    if (metrics.inference_seconds <= 0).any():
        raise ValueError('Log-scale inference times must be positive')
    fig, ax = plt.subplots(figsize=(10, 3.5), layout='constrained')
    frontier = pareto_frontier(metrics)
    ax.plot(metrics.loc[frontier, 'inference_seconds'], metrics.loc[frontier, 'restricted_mf_fmax'],
            '--', color='gray', label='Pareto frontier')
    markers = dict(zip(CLASSIFIERS, ('o', 's', '^', 'D')))
    for rep, color in zip(REPRESENTATIONS, plt.rcParams['axes.prop_cycle'].by_key()['color']):
        subset = [e for e in experiments() if e.representation == rep]
        for i, e in enumerate(subset):
            row = metrics.loc[e.name]
            ax.scatter(row.inference_seconds, row.restricted_mf_fmax, marker=markers[e.classifier],
                       color=color, label=REPRESENTATIONS[rep] if i == 0 else None)
            ax.annotate({'logistic_regression': 'LR', 'random_forest': 'RF',
                         'xgboost': 'XGB', 'mlp': 'MLP'}[e.classifier],
                        (row.inference_seconds, row.restricted_mf_fmax), xytext=(4, 4),
                        textcoords='offset points', fontsize=8)
    baseline = metrics.loc['training_frequency']
    ax.scatter(baseline.inference_seconds, baseline.restricted_mf_fmax, marker='x',
               color='black', label='Naive baseline')
    ax.set(xscale='log', xlabel='Batch inference time (seconds)', ylabel='Restricted MF F-max')
    ax.legend(fontsize=8, loc='upper left', ncol=2)
    save(fig, output)
    return frontier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('outputs/matched_factorial'))
    parser.add_argument('--metrics', type=Path, help='Override the metrics CSV')
    parser.add_argument('--thresholds', type=Path, help='Override the threshold CSV')
    parser.add_argument('--out', type=Path, help='Defaults to RESULTS/graphs')
    args = parser.parse_args()
    output = args.out or args.results / 'graphs'
    metrics, thresholds = load_results(args.metrics or args.results / 'metrics.csv',
                                       args.thresholds or args.results / 'threshold_metrics.csv')
    output.mkdir(parents=True, exist_ok=True)
    heatmap(metrics, 'restricted_mf_fmax', 'Restricted MF F-max', output / '01_fmax.png')
    heatmap(metrics, 'micro_ap', 'Micro average precision', output / '02_micro_ap.png')
    heatmap(metrics, 'fit_seconds', 'Training time including features', output / '03_training_time.png', True)
    heatmap(metrics, 'inference_seconds', 'Inference time including features', output / '04_inference_time.png', True)
    for rep in REPRESENTATIONS:
        precision_recall(thresholds, rep, output / f'pr_{rep}.png')
    frontier = efficiency(metrics, output / '09_pareto_frontier.png')
    print('Verified all 17 methods. Pareto frontier:', ', '.join(frontier))
    print('Figures:', output.resolve())


if __name__ == '__main__':
    main()
