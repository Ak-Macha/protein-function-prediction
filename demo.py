"""Inspect saved pilot or matched benchmark results without training again."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_rows(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def print_metrics(rows):
    print(f"\n{'Method':34} {'Micro AP':>9} {'MF F-max':>9} {'Fit (s)':>12} {'Inference (s)':>14}")
    for row in rows:
        print(f"{row['method']:34} {float(row['micro_ap']):9.4f} "
              f"{float(row['restricted_mf_fmax']):9.4f} "
              f"{float(row['fit_seconds']):12.3f} {float(row['inference_seconds']):14.4f}")


def select_protein(accessions, targets, requested):
    matches = np.flatnonzero(accessions == requested) if requested else np.flatnonzero(targets.any(axis=1))
    if not len(matches):
        raise ValueError('Requested accession is not in validation, or no labeled example exists')
    return int(matches[0])


def print_predictions(accessions, terms, targets, scores, names, requested):
    index = select_protein(accessions, targets, requested)
    print(f'\nExample validation protein: {accessions[index]}')
    for column in np.argsort(-scores[index], kind='stable')[:10]:
        label = 'annotated' if targets[index, column] else 'unannotated'
        print(f'{terms[column]}  {scores[index, column]:.4f}  {label:11}  {names.get(terms[column], "")}')


def show_pilot(folder, protein, method):
    summary = json.loads((folder / 'data_summary.json').read_text())
    print(summary['mode'], summary['split_type'], sep='\n')
    print(f"{summary['train_proteins']:,} training / {summary['validation_proteins']:,} validation; "
          f"{summary['retained_terms']} terms")
    print_metrics(read_rows(folder / 'metrics.csv'))
    names = {row['go_id']: row.get('name', '') for row in read_rows(folder / 'term_support.csv')}
    with np.load(folder / 'validation_predictions.npz', allow_pickle=False) as saved:
        method = method or 'logistic_regression'
        if method not in ('training_frequency', 'logistic_regression'):
            raise ValueError('Pilot has only training_frequency and logistic_regression')
        print_predictions(saved['accessions'], saved['go_ids'], saved['targets'], saved[method], names, protein)


def show_benchmark(folder, protein, method):
    summary = json.loads((folder / 'summary.json').read_text())
    print('Restricted-MF internal benchmark')
    print(f"{summary['train']:,} training / {summary['validation']:,} validation; "
          f"{summary['retained_terms']} terms")
    print(f"Completed: {len(summary['completed_methods'])}/{len(summary['expected_methods'])}")
    if summary.get('synthetic'):
        print('SYNTHETIC TEST — not biological evidence')
    print_metrics(read_rows(folder / 'metrics.csv'))
    print('Best F-max:', summary['best_fmax'])
    print('Meets both efficiency criteria:', ', '.join(summary['within_005_and_half_time']) or 'none')
    if not (folder / 'targets.npz').is_file():
        print('Example predictions unavailable until all methods finish.')
        return
    method = method or summary['best_fmax']
    if method not in summary['completed_methods']:
        raise ValueError(f'Unknown or incomplete method: {method}')
    with np.load(folder / 'targets.npz', allow_pickle=False) as truth:
        with np.load(folder / 'checkpoints' / f'{method}.npz', allow_pickle=False) as saved:
            print(f'Predictions from {method}:')
            print_predictions(truth['accessions'], truth['go_ids'], truth['targets'], saved['scores'], {}, protein)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('outputs/real_pilot'))
    parser.add_argument('--protein', help='Optional validation accession')
    parser.add_argument('--method', help='Method to inspect; default is LR (pilot) or best F-max (benchmark)')
    args = parser.parse_args()
    try:
        if (args.results / 'data_summary.json').is_file():
            show_pilot(args.results, args.protein, args.method)
        else:
            show_benchmark(args.results, args.protein, args.method)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f'Cannot display saved results: {error}\n')
    print('\nUnannotated does not mean biologically absent.')


if __name__ == '__main__':
    main()
