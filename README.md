# CAFA5 protein molecular function prediction — full factorial benchmark

The goal is to compare predictive performance and computational cost across **four classifiers and four protein representations**, using identical training and validation proteins and GO labels. The feature-independent frequency baseline is evaluated once: 16 learned models + 1 baseline = **17 conditions**. The original eight-condition experiment is retained by name; nine conditions are new.

| Representation | Logistic regression | Random forest | XGBoost | Shallow MLP |
| --- | --- | --- | --- | --- |
| Sequence composition (421) | original | original | original | original |
| ESM-2 (320) | original | new | new | new |
| AlphaFold (15) | original | new | new | new |
| Sequence + AlphaFold (436) | original | new | new | new |

## 1. Setup

Use the existing Conda environment if it has Python 3.12 or newer. From the repository root:

```sh
conda activate protein_prediction
python -m pip install -r requirements.txt
python -m unittest -v
```

The original NumPy, SciPy, scikit-learn and KaggleHub pins are preserved. The additional dependencies are version ranges, not a reconstruction of the original benchmark environment. For exact reproduction, obtain the original environment's package list and hardware information. On macOS XGBoost may require OpenMP (`brew install libomp` if the XGBoost import reports a missing OpenMP library). MMseqs2 is optional; Google Cloud CLI/credentials are required only if missing v4 structures must be downloaded.

## 2. Recommended: use the existing full and matched experiment artifacts

Keep your existing `data/` and `outputs/` folders when replacing the Python files. The archive includes the original BigQuery manifest renamed `alphafold_matches.csv`. It has 74,605 distinct accessions, of which 74,041 are metadata exact matches (59,245 train and 14,796 validation). Actual usable structures are checked separately. The GO label list comes from the original full-run summary, not a hardcoded 452.

Required old outputs:

```text
outputs/full_project/
  configuration.json
  summary.json
  split.csv                       # accession, group_id, split
  feature_cache/
    composition_train/*.npz
    composition_validation/*.npz
    esm_train/*.npz
    esm_validation/*.npz
outputs/matched_project/
  configuration.json
  structure_features.sqlite       # AFDB v4 descriptors and retrieval status
```

With both sets of cached features available, the recommended command is:

```sh
python run_matched_project.py \
  --matches alphafold_matches.csv \
  --full-output outputs/full_project \
  --reuse-matched outputs/matched_project \
  --output outputs/matched_factorial
```

This copies the compatible old SQLite database, reuses all cached sequence and ESM features, and **refits all 17 models** so classifier timings are measured under the same current settings. It does not modify the historical output folders. The structure cache may be incomplete; only remaining candidates are fetched. Rerun the identical command to resume after interruption. Each finished model has an atomic prediction checkpoint.

### Optional: train only the nine new combinations

If the original eight-condition run is complete and its source files match the supplied original implementation, add `--reuse-checkpoints` to the command above **on a fresh output directory** (for example, `--output outputs/matched_factorial_reuse`). This imports existing model checkpoints after checking the original script hashes, thread/repeat settings, ordered split, validation truth, training label support, score matrices, recalculated metrics, threshold curves, and feature times. Old results must include `split.csv`, `targets.npz`, `term_support.csv`, and `checkpoints/*.npz`. Incompatible old checkpoints cause an explicit error, rather than silently mixing results. Missing individual checkpoints are trained normally. Use the recommended refit command if the source hashes do not match or the historical artifacts are unavailable.

Historical classifier timing may come from different hardware/software and cannot be certified as directly comparable. The optional reuse run records this limitation. Use the full refit for the primary accuracy–efficiency comparison.

## 3. If you do not have the original feature caches

Download CAFA5 only if you do not already have the verified training inputs:

```sh
python download_data.py --source auto
```

The downloader tries official Kaggle first and falls back to the checksum-verified third-party Zenodo mirror. Byte equivalence with the official Kaggle files is not independently verified.

Generate the original uncapped training split, retained labels and feature caches, without fitting unnecessary intermediate classifiers:

```sh
python run_full_project.py --data-dir data/cafa5 \
  --output outputs/full_project --stages esm --features-only --device cpu
```

Use `--device mps` on a compatible Apple Silicon setup or `--device cuda` on a supported GPU, if appropriate. GPU/CPU timings are not interchangeable. Defaults are seed 42, two CPU threads and three prediction repeats. ESM-2 uses `facebook/esm2_t6_8M_UR50D`, 512-residue chunks and batches of four. Feature-only mode still writes the original split, configuration and GO label list. This can require substantial compute; it is much better to copy the original feature caches if available.

**Important:** the supplied manifest must correspond to the exact split used. If your original experiment used `--mmseqs` or another configuration, replicate that setup and use the corresponding manifest. The script refuses split mismatches. The default split groups exact duplicates only. If preparing a different split, you must generate a new compatible AlphaFold metadata-match manifest (BigQuery query not supplied). Do not relabel or randomly shuffle the supplied manifest.

If no old AlphaFold v4 database is available, omit `--reuse-matched` and authenticate with Google Cloud before running:

```sh
gcloud auth application-default login
python run_matched_project.py --matches alphafold_matches.csv \
  --full-output outputs/full_project --output outputs/matched_factorial
```

The matched runner checks every exact metadata candidate against an actual downloaded AFDB v4 mmCIF chain. It keeps only 15 numerical features, not all raw structures. Access and quotas for the v4 bucket are external requirements; downloads stop on server cooldown responses and can resume later. The independent legacy `structure` stage in `run_full_project.py` uses AFDB v6; **do not substitute that stage for the v4 matched experiment**.

## 4. Analyze results

```sh
python demo.py --results outputs/matched_factorial
python make_graphs.py --results outputs/matched_factorial
```

The plotting script requires all 17 methods and verifies the 101-threshold grid and maximizing F-score operating points. It creates four annotated heatmaps (F-max, micro AP, training time, inference time), four protein-averaged precision–recall figures, and the 17-condition Pareto frontier. Timing heatmaps use log color scaling. The baseline is shown once and repeated only as a reference line on each PR graph.

### Saved outputs

| File | Purpose |
| --- | --- |
| `RESULTS.md` | Human-readable performance and timing report |
| `metrics.csv` | One row per completed method |
| `threshold_metrics.csv` | 101 threshold points per method (1,717 rows when complete) |
| `summary.json` | Dataset size, GO IDs, completed methods, best model and success criteria |
| `configuration.json`, `matched_inputs.json` | Input and code provenance, configuration and matched data fingerprints |
| `split.csv`, `term_support.csv` | Matched split and label support |
| `structure_availability.csv`, `structure_features.sqlite` | Structure checks and cached feature vectors |
| `checkpoints/<method>.npz` | Validation scores, metrics and curve for one condition |
| `targets.npz` | Ordered validation accessions, GO labels, target matrix |
| `graphs/` | Expanded analysis plots |

The original checkpoint format stores predictions, not trained models. The serialized classifier size is measured but classifier objects are not saved. Do not use validation predictions as a deployable model.

## 5. Code organization

- `experiment_design.py`: one shared definition of the 17 conditions and their names.
- `run_matched_project.py`: input checks, structure retrieval, feature alignment, optional reuse, and full factorial orchestration.
- `run_full_project.py`: full-dataset feature extraction, all classifier implementations, training/evaluation, checkpoints, result publication, and optional MMseqs2/v6 legacy stages.
- `pilot.py`: shared FASTA/GO parsing, sequence composition, duplicate-safe splitting, score propagation and evaluation; retains the original 12,000-protein pilot CLI.
- `make_graphs.py`: final result validation and factorial plots.
- `download_data.py`: dataset acquisition and provenance.
- `demo.py`: display saved pilot or benchmark results.
- `test_pilot.py`, `test_factorial.py`: original scientific unit tests and new network-free 17-condition integration tests.
- `CHECKIN_RESULTS.md`, `TA_DEMO.md`: historical November pilot documents, not results of this expanded benchmark.

## 6. Scientific comparability and limitations

All methods use the same matched proteins, same original GO label universe, and hierarchy propagation. The original classifier hyperparameters and feature definitions are preserved. LR and XGBoost fit binary models per term; RF and MLP use multi-output predictions. LR/MLP scaling is fit on training data only. Retained labels were selected using the original full-training support threshold (100); their support can decrease on the matched subset. Constant labels are handled.

Metrics are restricted Molecular Function internal validation, not official CAFA temporal scores. Missing annotations are unobserved, not confirmed negatives. F-max is evaluated over thresholds 0–1 in 0.01 increments using protein-averaged precision and recall, and the maximizing threshold is descriptive on the holdout. Similar proteins may cross the split unless appropriately grouped; even optional MMseqs2 clustering is heuristic.

Training time includes feature extraction and fitting. Inference time includes feature generation plus median repeated scoring, scaling and hierarchy propagation. Original sequence/ESM batch extraction time is apportioned per protein; AFDB structure parsing time excludes network retrieval and AlphaFold structure prediction. Model loading is excluded. Thus this is not an end-to-end cold-start benchmark, and cached feature-generation costs may have been measured on another machine. The two success criteria remain F-max within 0.05 of the best and inference time at most half that of the best-F-max model.

No full real-data experiment was rerun in producing this refactor; the new tests use synthetic data solely to verify orchestration and saved metrics. Do not treat synthetic results as biological evidence.
