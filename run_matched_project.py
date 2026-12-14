"""Run all 17 matched CAFA5 conditions using cached sequence/ESM and AFDB v4.
Preserves the original split and label universe; writes a separate benchmark.
"""
import argparse
import hashlib
import io
import json
import re
import sqlite3
import subprocess
import threading
import time
import shutil
import platform
import importlib.metadata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import requests
from Bio.PDB import FastMMCIFParser
from Bio.SeqUtils import seq1
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
import pilot
import run_full_project as full
from experiment_design import experiments, FEATURE_DIMENSIONS

BUCKET = 'https://storage.googleapis.com/public-datasets-deepmind-alphafold-v4/'

class NoMatchingChain(ValueError):
    pass

def structure_vector(raw, sequence):
    model = next(FastMMCIFParser(QUIET=True).get_structure('protein', io.StringIO(raw.decode('utf-8'))).get_models())
    for chain in model:
        residues = [r for r in chain if r.id[0] == ' ']
        if ''.join(seq1(r.resname, undef_code='X') for r in residues) != sequence:
            continue
        if len(residues) < 2 or not all('CA' in r for r in residues):
            continue
        ca = np.array([r['CA'].coord for r in residues], dtype=float)
        conf = np.array([r['CA'].bfactor for r in residues], dtype=float)
        if not np.isfinite(ca).all() or not np.isfinite(conf).all() or np.any((conf < 0) | (conf > 100)):
            continue
        radius = np.sqrt(np.mean(np.sum((ca-ca.mean(axis=0))**2, axis=1)))
        extents = np.linalg.eigvalsh(np.cov(ca.T, bias=True)).clip(0)**.5
        pairs = cKDTree(ca).query_pairs(8., output_type='ndarray')
        pairs = pairs[np.abs(pairs[:, 0]-pairs[:, 1]) > 2]
        degree = np.bincount(pairs.ravel(), minlength=len(ca))
        possible = max(1, (len(ca)-2)*(len(ca)-3)/2)
        v = np.array([
            radius,
            *extents,
            len(pairs)/possible,
            degree.mean(),
            degree.std(),
            (degree == 0).mean(),
            *np.quantile(degree, [.25, .5, .75]),
            conf.mean(),
            conf.std(),
            (conf >= 70).mean(),
            (conf >= 90).mean()
        ], dtype=np.float32)
        if v.shape == (15,) and np.isfinite(v).all():
            return v.tolist()
    raise NoMatchingChain('No complete matching chain with valid CA coordinates/confidence')

class Fetcher:
    def __init__(self):
        self.local = threading.local()
        self.lock = threading.Lock()
        self.token = None
        self.expires = 0
        self.stop = threading.Event()
    def auth(self, stale=None):
        with self.lock:
            if self.token is None or time.monotonic() >= self.expires or (stale is not None and stale == self.token):
                exe = Path.home()/'google-cloud-sdk/bin/gcloud'
                result = subprocess.run(
                    [
                        str(exe) if exe.exists() else 'gcloud',
                        'auth',
                        'application-default',
                        'print-access-token'
                    ],
                    capture_output=True,
                    text=True,
                    check=True
                )
                self.token = result.stdout.strip()
                self.expires = time.monotonic()+2400
                if not self.token:
                    raise RuntimeError('Empty Google Cloud token')
            return self.token
    def get(self, pid, entry, sequence):
        if not hasattr(self.local, 'session'):
            self.local.session = requests.Session()
        s = self.local.session
        url = BUCKET+entry+'-model_v4.cif'
        start = time.perf_counter()
        for n in range(5):
            if self.stop.is_set():
                raise RuntimeError('Download stopped; resume with same command')
            token = self.auth()
            try:
                with s.get(
                    url,
                    headers={'Authorization':'Bearer '+token, 'Accept-Encoding':'gzip'},
                    timeout=(15, 120),
                    allow_redirects=False
                ) as r:
                    status = r.status_code
                    if status == 200:
                        raw = r.content
                        break
                    if status == 404:
                        return (pid, 'not_found', None, time.perf_counter()-start, 0., None, entry)
                    if status == 401 and n < 4:
                        self.auth(stale=token)
                        continue
                    if status in (429, 503):
                        self.stop.set()
                        raise RuntimeError(f'HTTP {status} for {pid}; server requested cooldown (Retry-After: {r.headers.get("Retry-After", "not specified")}). Stop and resume later.')
                    if status not in (500, 502, 504):
                        raise RuntimeError(f'HTTP {status} for {pid}; not treated as missing.')
            except (requests.ConnectionError, requests.Timeout):
                if n == 4:
                    raise RuntimeError(f'Connection failed for {pid}; resume later') from None
            if n == 4:
                raise RuntimeError(f'Transient server error for {pid}; resume later')
            time.sleep(2**n)
        else:
            raise RuntimeError('Download did not complete')
        acquisition = time.perf_counter()-start
        t = time.perf_counter()
        try:
            v = structure_vector(raw, sequence)
            status = 'available'
        except NoMatchingChain:
            v = None
            status = 'no_complete_matching_chain'
        # Unexpected parse failures stop rather than silently excluding proteins.
        return (
            pid,
            status,
            json.dumps(v) if v is not None else None,
            acquisition,
            time.perf_counter()-t,
            hashlib.sha256(raw).hexdigest(),
            entry
        )

def load_cached(folder, name, ids):
    paths = sorted((folder/'feature_cache'/name).glob('*.npz'))
    wanted = set(ids)
    data = {}
    times = {}
    if not paths:
        raise RuntimeError(f'No existing cache for {name}: {folder}/feature_cache/{name}. No embeddings will be recomputed.')
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            keys = z['ids'].tolist()
            x = z['x']
            elapsed = float(z['seconds'])
            if len(keys) != len(x) or not keys:
                raise RuntimeError(f'Invalid feature cache {path}')
            for i, p in enumerate(keys):
                if p in wanted:
                    if p in data:
                        raise RuntimeError(f'Duplicate cached accession {p}')
                    data[p] = x[i].copy()
                    times[p] = elapsed/len(keys)
    missing = wanted-data.keys()
    if missing:
        raise RuntimeError(f'{len(missing)} missing cached rows for {name}; finish original feature extraction first. Example: {next(iter(missing))}')
    return np.stack([data[p] for p in ids]), np.array([times[p] for p in ids])


# ---------------------------------------------------------------------------
# Input validation and reuse of existing experiment artifacts
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matches', type=Path, default=Path('alphafold_matches.csv'))
    parser.add_argument('--full-output', type=Path, default=Path('outputs/full_project'))
    parser.add_argument('--output', type=Path, default=Path('outputs/matched_factorial'))
    parser.add_argument('--data-dir', type=Path, default=Path('data/cafa5'))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--reuse-matched', type=Path,
                        help='Previous matched run; reuse its verified structure database')
    parser.add_argument('--reuse-checkpoints', action='store_true',
                        help='Also import compatible saved predictions and timings from the old run')
    args = parser.parse_args()
    if min(args.workers, args.threads, args.repeats) < 1 or args.workers > 16:
        parser.error('Positive settings required; workers <= 16')
    if args.reuse_checkpoints and args.reuse_matched is None:
        parser.error('--reuse-checkpoints requires --reuse-matched')
    protected = [args.full_output]
    if args.reuse_matched is not None:
        protected.append(args.reuse_matched)
    if any(args.output.resolve() == path.resolve() for path in protected):
        parser.error('Use a new, separate matched output directory')
    return args


def load_original_experiment(args):
    """Keep the original split, label ordering, seed and exact input files."""
    source = args.full_output
    config = json.loads((source / 'configuration.json').read_text())
    summary = json.loads((source / 'summary.json').read_text())
    if config.get('synthetic'):
        raise ValueError('A real CAFA5 dataset is required')
    args.seed = config['seed']
    for filename, digest in config['inputs'].items():
        if pilot.sha256(args.data_dir / filename) != digest:
            raise ValueError(f'Input differs from original run: {filename}')
    split_rows = full.read_rows(source / 'split.csv')
    split = {row['accession']: row['split'] for row in split_rows}
    if len(split) != len(split_rows) or set(split.values()) != {'train', 'validation'}:
        raise ValueError('Invalid original train/validation split')
    return config, summary, split_rows, split


def load_manifest(path, split):
    """Only accept canonical AlphaFold F1 entries marked as exact matches."""
    rows = full.read_rows(path)
    if len({row['accession'] for row in rows}) != len(rows):
        raise ValueError('Duplicate accessions in AlphaFold manifest')
    entries = {}
    for row in rows:
        protein = row['accession']
        entry = row['entry_id']
        exact = row['exact_sequence_match'].lower()
        if protein not in split or split[protein] != row['split'] or exact not in ('true', 'false'):
            raise ValueError(f'Manifest mismatch: {protein}')
        if entry != f'AF-{protein}-F1' or not re.fullmatch(r'AF-[A-Za-z0-9]+-F1', entry):
            raise ValueError(f'Unexpected AlphaFold entry: {entry}')
        if exact == 'true':
            entries[protein] = entry
    if not entries:
        raise ValueError('No exact sequence matches in manifest')
    return entries


def fingerprint_feature_caches(source):
    """Hash the existing cache blocks in deterministic order for safe resumption."""
    digest = hashlib.sha256()
    for name in ('composition_train', 'composition_validation', 'esm_train', 'esm_validation'):
        paths = sorted((source / 'feature_cache' / name).glob('*.npz'))
        if not paths:
            raise FileNotFoundError(f'Missing feature cache: {name}')
        for path in paths:
            digest.update(f'{name}/{path.name}:{pilot.sha256(path)}\n'.encode())
    return digest.hexdigest()


def build_configuration(args, source_config, terms):
    """Record the exact inputs and software used for resumable runs."""
    return {
        'source_configuration': source_config,
        'source_split_sha256': pilot.sha256(args.full_output / 'split.csv'),
        'matches_sha256': pilot.sha256(args.matches),
        'go_ids': terms,
        'threads': args.threads,
        'repeats': args.repeats,
        'structure_version': 'AFDB v4',
        'script_sha256': pilot.sha256(Path(__file__)),
        'runner_sha256': pilot.sha256(Path(full.__file__)),
        'pilot_sha256': pilot.sha256(Path(pilot.__file__)),
        'design_sha256': pilot.sha256(Path(__file__).with_name('experiment_design.py')),
        'feature_cache_sha256': fingerprint_feature_caches(args.full_output),
        'hardware': platform.platform(),
        'versions': {name: importlib.metadata.version(name) for name in
                     ('numpy', 'scipy', 'scikit-learn', 'xgboost', 'biopython')},
        'reuse_matched': str(args.reuse_matched.resolve()) if args.reuse_matched else None,
        'reuse_checkpoints': args.reuse_checkpoints,
        'expected_methods': [experiment.name for experiment in experiments()],
    }


def configure_output(output, config):
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'configuration.json'
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError('Configuration changed; use a new output folder')
    if not path.exists() and any(output.iterdir()):
        raise ValueError('Refusing to use a nonempty output without configuration')
    full.atomic_json(path, config)


def reuse_structure_database(previous, output, config):
    """Copy only a compatible database, never edit the earlier experiment."""
    old_config = json.loads((previous / 'configuration.json').read_text())
    for key in ('source_configuration', 'source_split_sha256', 'matches_sha256',
                'go_ids', 'structure_version'):
        if old_config.get(key) != config[key]:
            raise ValueError(f'Previous matched run differs in {key}')
    source = previous / 'structure_features.sqlite'
    destination = output / source.name
    if not source.is_file():
        raise FileNotFoundError(source)
    if not destination.exists():
        temporary = destination.with_suffix('.tmp')
        temporary.unlink(missing_ok=True)
        with sqlite3.connect(source.resolve().as_uri() + '?mode=ro', uri=True) as old_db:
            with sqlite3.connect(temporary) as new_db:
                old_db.backup(new_db)
        temporary.replace(destination)
        print(f'Reused verified structure database: {source}', flush=True)
    return old_config


# ---------------------------------------------------------------------------
# Structural feature acquisition and matched feature matrices
# ---------------------------------------------------------------------------

def acquire_matched_structures(output, entries, sequences, workers):
    """Checkpoint each retrieved structure; keep only validated descriptors."""
    with sqlite3.connect(output / 'structure_features.sqlite') as db:
        db.execute('''CREATE TABLE IF NOT EXISTS features (
            pid TEXT PRIMARY KEY, status TEXT, vector TEXT, acquisition REAL,
            parse REAL, digest TEXT, entry TEXT)''')
        done = {pid: entry for pid, entry in db.execute('SELECT pid, entry FROM features')}
        if any(entries.get(pid) != entry for pid, entry in done.items()):
            raise ValueError('Structure cache contains an unexpected accession or entry')
        pending = [protein for protein in entries if protein not in done]
        print(f'AlphaFold v4: {len(done):,} checkpointed, {len(pending):,} to retrieve', flush=True)
        if pending:
            fetcher = Fetcher()
            fetcher.auth()
            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for offset in range(0, len(pending), 128):
                    batch = pending[offset:offset + 128]
                    futures = [pool.submit(fetcher.get, protein, entries[protein], sequences[protein])
                               for protein in batch]
                    errors = []
                    for future in as_completed(futures):
                        try:
                            db.execute('INSERT INTO features VALUES (?,?,?,?,?,?,?)', future.result())
                            db.commit()
                        except Exception as exc:
                            errors.append(str(exc))
                            fetcher.stop.set()
                    if errors:
                        raise RuntimeError(f'Download interrupted: {errors[0]}. Rerun to resume.')
                    completed = len(done) + min(offset + len(batch), len(pending))
                    print(f'AlphaFold checked {completed:,}/{len(entries):,} '
                          f'({time.perf_counter() - start:.0f}s this run)', flush=True)
        records = {row[0]: row for row in db.execute('SELECT * FROM features')}
    if set(records) != set(entries):
        raise ValueError('Incomplete structure acquisition')
    for protein, row in records.items():
        if row[1] not in ('available', 'not_found', 'no_complete_matching_chain'):
            raise ValueError(f'Unknown cached structure status: {protein}')
        if not np.isfinite([row[3], row[4]]).all() or min(row[3], row[4]) < 0:
            raise ValueError(f'Invalid structure timings: {protein}')
        if row[1] == 'available' and not row[5]:
            raise ValueError(f'Missing structure checksum: {protein}')
    return records


def write_structure_availability(output, records, split):
    fields = ['accession', 'split', 'status', 'entry_id', 'acquisition_seconds',
              'parse_seconds', 'sha256']
    rows = [dict(accession=protein, split=split[protein], status=row[1],
                 entry_id=row[6], acquisition_seconds=row[3], parse_seconds=row[4],
                 sha256=row[5]) for protein, row in sorted(records.items())]
    pilot.write_csv(output / 'structure_availability.csv', fields, rows)


def read_feature_caches(source, candidates):
    """Load cached composition and ESM features before making network requests."""
    cached = {}
    for partition, proteins in candidates.items():
        if not proteins:
            raise ValueError(f'No candidates in {partition}')
        for representation in ('composition', 'esm'):
            matrix, times = load_cached(source, f'{representation}_{partition}', proteins)
            expected_shape = (len(proteins), FEATURE_DIMENSIONS[representation])
            if matrix.shape != expected_shape or not np.isfinite(matrix).all():
                raise ValueError(f'Invalid cached {representation} matrix: {matrix.shape}')
            if not np.isfinite(times).all() or np.any(times < 0):
                raise ValueError('Invalid cached feature timings')
            cached[representation, partition] = matrix, times
        print(f'Existing {partition} composition and ESM features verified', flush=True)
    return cached


def matched_features(candidates, records, cached):
    """Filter all representations to the same ordered, structure-available proteins."""
    ids, matrices, timings = {}, {}, {}
    for partition, proteins in candidates.items():
        indices = [i for i, protein in enumerate(proteins) if records[protein][1] == 'available']
        ids[partition] = [proteins[i] for i in indices]
        if not indices:
            raise ValueError(f'No usable structures in {partition}')
        for representation in ('composition', 'esm'):
            matrix, seconds = cached[representation, partition]
            matrices[representation, partition] = matrix[indices]
            timings[representation, partition] = float(seconds[indices].sum())
        matrices['structure', partition] = np.array(
            [json.loads(records[protein][2]) for protein in ids[partition]], dtype=np.float32)
        timings['structure', partition] = sum(records[p][4] for p in ids[partition])
        matrices['combined', partition] = np.column_stack(
            [matrices['composition', partition], matrices['structure', partition]])
        timings['combined', partition] = (timings['composition', partition] +
                                          timings['structure', partition])
        for representation, dimension in FEATURE_DIMENSIONS.items():
            matrix = matrices[representation, partition]
            if matrix.shape != (len(indices), dimension) or not np.isfinite(matrix).all():
                raise ValueError(f'Invalid {representation} features in {partition}')
    return ids, matrices, timings


# ---------------------------------------------------------------------------
# Optional import of completed eight-condition results
# ---------------------------------------------------------------------------

def import_old_checkpoints(args, old_config, train, validation, terms, targets,
                           train_targets, columns, timings):
    """Validate the old predictions and split before importing historical timings.

    Explicit opt-in: predictions are auditable but historical timings cannot be
    certified as hardware-matched. Default is to refit all 17 conditions.
    """
    previous = args.reuse_matched
    # These hashes identify the original supplied eight-condition implementation.
    legacy_hashes = {
        'script_sha256': '32c91a7d637e820a8d9afe641b748a8c8020b553d2a6655899aafe40ba816c2b',
        'runner_sha256': '515d28f5511c2cbabde4dda4e7fb17c5456c9cd5e5a839c1b59ca458daf4d451',
    }
    if any(old_config.get(key) != value for key, value in legacy_hashes.items()):
        raise ValueError('Old model code differs from supplied version; reuse structures only and refit')
    if old_config['threads'] != args.threads or old_config['repeats'] != args.repeats:
        raise ValueError('Old checkpoint thread/repeat settings differ')
    old_split = full.read_rows(previous / 'split.csv')
    expected = [(protein, part) for part, ids in [('train', train), ('validation', validation)]
                for protein in ids]
    if [(r['accession'], r['split']) for r in old_split] != expected:
        raise ValueError('Old matched split differs in content or ordering')
    with np.load(previous / 'targets.npz', allow_pickle=False) as old:
        if (old['accessions'].tolist() != validation or old['go_ids'].tolist() != terms
                or not np.array_equal(old['targets'], targets)):
            raise ValueError('Old target matrix or label ordering differs')
    old_support = full.read_rows(previous / 'term_support.csv')
    if [(r['go_id'], int(r['train_positive'])) for r in old_support] != list(zip(terms, train_targets.sum(axis=0))):
        raise ValueError('Old training support differs')
    destination = args.output / 'checkpoints'
    destination.mkdir(exist_ok=True)
    imported = []
    for experiment in experiments():
        source = previous / 'checkpoints' / f'{experiment.name}.npz'
        if not source.is_file():
            continue
        with np.load(source, allow_pickle=False) as saved:
            row = json.loads(str(saved['row']))
            scores = saved['scores']
            curve = json.loads(str(saved['curve']))
            if row['method'] != experiment.name or row['batch_size'] != len(validation):
                raise ValueError(f'Invalid old checkpoint: {source}')
            if scores.shape != targets.shape or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
                raise ValueError(f'Invalid old scores: {source}')
            metrics, computed_curve = pilot.evaluate(targets, scores, np.linspace(0, 1, 101))
            if any(not np.isclose(row[k], v, rtol=0, atol=1e-10) for k, v in metrics.items()):
                raise ValueError(f'Old metrics do not reproduce: {source}')
            if len(curve) != 101 or any(not np.isclose(a[k], b[k], rtol=0, atol=1e-10)
                    for a, b in zip(curve, computed_curve) for k in b):
                raise ValueError(f'Old threshold curve does not reproduce: {source}')
            for part, key in [('train', 'training_feature_seconds'), ('validation', 'inference_feature_seconds')]:
                if not np.isclose(row[key], timings.get((experiment.representation, part), 0), rtol=1e-8, atol=1e-8):
                    raise ValueError(f'Old feature timing differs: {source}')
        target = destination / source.name
        if not target.exists():
            temporary = target.with_suffix('.tmp')
            shutil.copyfile(source, temporary)
            temporary.replace(target)
        imported.append(experiment.name)
    full.atomic_json(args.output / 'imported_checkpoints.json', {
        'source': str(previous.resolve()), 'methods': imported,
        'note': 'Historical predictions and metrics verified; hardware/timing comparability not certified.'})
    return imported


# ---------------------------------------------------------------------------
# All 17 matched experiments
# ---------------------------------------------------------------------------

def verify_matched_inputs(output, matrices, timings, train, validation, terms, yt, yv):
    """Prevent existing checkpoints from being used after matched inputs change."""
    digest = hashlib.sha256()
    digest.update(json.dumps([train, validation, terms], separators=(',', ':')).encode())
    for key, matrix in sorted(matrices.items()):
        digest.update(str((key, matrix.shape, str(matrix.dtype))).encode())
        digest.update(np.ascontiguousarray(matrix).tobytes())
        digest.update(repr(timings[key]).encode())
    for target in (yt, yv):
        digest.update(str(target.shape).encode())
        digest.update(np.ascontiguousarray(target).tobytes())
    fingerprint = {'sha256': digest.hexdigest(), 'train': len(train), 'validation': len(validation),
                   'retained_terms': len(terms)}
    path = output / 'matched_inputs.json'
    if path.exists() and json.loads(path.read_text()) != fingerprint:
        raise ValueError('Matched input matrices or timing changed; use a new output directory')
    if not path.exists() and any((output / 'checkpoints').glob('*.npz')):
        raise ValueError('Checkpoints exist without matched-input fingerprint')
    full.atomic_json(path, fingerprint)


def run_factorial(output, matrices, timings, train, validation, terms, yt, yv,
                  columns, args, metadata):
    design = experiments()
    names = [experiment.name for experiment in design]
    with threadpool_limits(limits=args.threads):
        for number, experiment in enumerate(design, start=1):
            name, classifier, rep = experiment.name, experiment.classifier, experiment.representation
            print(f'[{number}/{len(design)}] {name}', flush=True)
            full.evaluate_method(
                output, name, classifier,
                matrices.get((rep, 'train')), matrices.get((rep, 'validation')),
                yt, yv, columns, timings.get((rep, 'train'), 0.0),
                timings.get((rep, 'validation'), 0.0), args)
            full.publish(output, names, train, validation, terms, yt, yv, metadata,
                         plot=number == len(design))


def main():
    args = parse_args()
    source_config, original, original_rows, split = load_original_experiment(args)
    terms = original['go_ids']
    entries = load_manifest(args.matches, split)
    config = build_configuration(args, source_config, terms)
    configure_output(args.output, config)
    old_config = None
    if args.reuse_matched:
        old_config = reuse_structure_database(args.reuse_matched, args.output, config)

    ontology = pilot.load_ontology(args.data_dir / 'go-basic.obo')
    _, _, ancestors, _ = ontology
    sequences, labels, _ = full.read_data(args.data_dir, ontology)
    candidates = {part: [row['accession'] for row in original_rows
                         if row['split'] == part and row['accession'] in entries]
                  for part in ('train', 'validation')}
    print(f'Exact metadata matches: {len(entries):,}; {len(candidates["train"]):,} train / '
          f'{len(candidates["validation"]):,} validation; {len(terms)} original labels', flush=True)
    cached = read_feature_caches(args.full_output, candidates)
    records = acquire_matched_structures(args.output, entries, sequences, args.workers)
    write_structure_availability(args.output, records, split)
    ids, matrices, timings = matched_features(candidates, records, cached)
    del cached
    train, validation = ids['train'], ids['validation']
    groups = {row['accession']: row['group_id'] for row in original_rows}
    pilot.assert_split(train, validation, groups, sequences)
    columns = pilot.ancestor_columns(terms, ancestors)
    yt = pilot.target_matrix(train, labels, terms)
    yv = pilot.target_matrix(validation, labels, terms)
    verify_matched_inputs(args.output, matrices, timings, train, validation, terms, yt, yv)
    imported = []
    if args.reuse_checkpoints:
        imported = import_old_checkpoints(args, old_config, train, validation, terms,
                                          yv, yt, columns, timings)
    metadata = {
        'eligible': len(split), 'metadata_matches': len(entries),
        'structure_status_counts': dict(Counter(row[1] for row in records.values())),
        'structure_version': 'AFDB v4',
        'structure_acquisition_seconds': sum(row[3] for row in records.values()),
        'structure_acquisition_note': 'Sum of concurrent per-object times, not wall time',
        'split_type': original['split_type'], 'configuration': config,
        'external_validation': 'not performed',
        'label_universe': 'Original full-training GO terms held fixed',
        'feature_timing_note': 'Cached sequence/ESM batch timings apportioned per protein; '
                               'structure parsing excludes retrieval and AlphaFold prediction',
        'imported_methods': imported,
        'historical_timing_warning': bool(imported),
    }
    print(f'MATCHED BENCHMARK: {len(train):,} train / {len(validation):,} validation / '
          f'{len(terms)} labels', flush=True)
    run_factorial(args.output, matrices, timings, train, validation, terms, yt, yv,
                  columns, args, metadata)
    print('Finished:', args.output.resolve(), flush=True)


if __name__ == '__main__':
    main()
