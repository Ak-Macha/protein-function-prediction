"""Network-free tests of all 17 conditions using synthetic feature matrices."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

import pilot
from experiment_design import experiments, FEATURE_DIMENSIONS
from run_matched_project import run_factorial, load_manifest, matched_features
from make_graphs import load_results, pareto_frontier


class FactorialChecks(unittest.TestCase):
    def test_design_has_17_unique_conditions(self):
        design = experiments()
        self.assertEqual(len(design), 17)
        self.assertEqual(len({experiment.name for experiment in design}), 17)
        self.assertEqual(sum(e.representation is None for e in design), 1)
        self.assertEqual(len({(e.classifier, e.representation) for e in design[1:]}), 16)

    def test_manifest(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'matches.csv'
            path.write_text('accession,split,entry_id,exact_sequence_match\n'
                            'P1,train,AF-P1-F1,true\nP2,validation,AF-P2-F1,false\n')
            self.assertEqual(load_manifest(path, {'P1': 'train', 'P2': 'validation'}), {'P1': 'AF-P1-F1'})
            with self.assertRaises(ValueError):
                load_manifest(path, {'P1': 'validation', 'P2': 'validation'})

    def test_matched_features_keep_order(self):
        candidates = {'train': ['A', 'B', 'C'], 'validation': ['D', 'E']}
        records = {p: (p, 'available' if p != 'B' else 'not_found',
                        json.dumps([i] * 15), 0., .1, 'digest', f'AF-{p}-F1')
                   for i, p in enumerate('ABCDE')}
        cached = {}
        for part, ids in candidates.items():
            for rep in ('composition', 'esm'):
                cached[rep, part] = (np.repeat(np.arange(len(ids))[:, None], FEATURE_DIMENSIONS[rep], axis=1),
                                     np.ones(len(ids)))
        ids, data, times = matched_features(candidates, records, cached)
        self.assertEqual(ids['train'], ['A', 'C'])
        np.testing.assert_array_equal(data['composition', 'train'][:, 0], [0, 2])
        self.assertEqual(data['combined', 'train'].shape, (2, 436))
        self.assertAlmostEqual(times['combined', 'train'], 2.2)

    def test_all_methods_and_saved_results(self):
        rng = np.random.default_rng(42)
        n_train, n_val = 64, 16
        matrices = {}
        for part, count in [('train', n_train), ('validation', n_val)]:
            for rep in ('composition', 'esm', 'structure'):
                matrices[rep, part] = rng.normal(size=(count, FEATURE_DIMENSIONS[rep])).astype(np.float32)
            matrices['combined', part] = np.column_stack([matrices['composition', part], matrices['structure', part]])
        # Two varying labels plus always positive/negative training labels.
        yt = rng.integers(0, 2, (n_train, 4), dtype=np.uint8)
        yt[:, 2], yt[:, 3] = 1, 0
        yv = rng.integers(0, 2, (n_val, 4), dtype=np.uint8)
        train = [f'T{i}' for i in range(n_train)]
        validation = [f'V{i}' for i in range(n_val)]
        terms = [f'GO:TEST{i}' for i in range(4)]
        args = SimpleNamespace(seed=42, threads=1, repeats=1)
        with TemporaryDirectory() as directory:
            out = Path(directory)
            run_factorial(out, matrices, {}, train, validation, terms, yt, yv,
                          [[], [], [], []], args, {'synthetic': True})
            metrics, curves = load_results(out / 'metrics.csv', out / 'threshold_metrics.csv')
            self.assertEqual(len(metrics), 17)
            self.assertEqual(len(curves), 17 * 101)
            self.assertTrue(pareto_frontier(metrics))
            for experiment in experiments():
                with np.load(out / 'checkpoints' / f'{experiment.name}.npz', allow_pickle=False) as z:
                    self.assertEqual(z['scores'].shape, (n_val, 4))
                    self.assertTrue(np.isfinite(z['scores']).all())
                    computed, _ = pilot.evaluate(yv, z['scores'], np.linspace(0, 1, 101))
                    self.assertAlmostEqual(computed['micro_ap'], metrics.loc[experiment.name, 'micro_ap'])
            summary = json.loads((out / 'summary.json').read_text())
            self.assertEqual(len(summary['completed_methods']), 17)
            self.assertTrue((out / 'targets.npz').is_file())
            from make_graphs import heatmap, precision_recall, efficiency
            heatmap(metrics, 'restricted_mf_fmax', 'Synthetic F-max', out / 'heatmap.png')
            precision_recall(curves, 'esm', out / 'pr.png')
            efficiency(metrics, out / 'pareto.png')
            for name in ('heatmap.png', 'pr.png', 'pareto.png'):
                self.assertTrue((out / name).is_file())


if __name__ == '__main__':
    unittest.main()
