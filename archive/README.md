# Support archive

The active results come from the local checkpoints under `runs/`. Git includes the original team tables in `results/teammate/` and the comparison utility used by the tests. Other archived materials are optional local files. The [complete Part C export](../runs/project_v1/predictions_test_h1_h24_h96.csv.gz) lives with the active run.

| Directory | Contents |
|---|---|
| `figures/previous/` | Earlier presentation figures using the supplied result tables |
| `figures/project_v1/`, `figures/anchor_v1/`, `figures/etth2_v1/` | Supplementary figures exported during local training |
| `figures/previews/` | Earlier review images |
| `codes/` | Comparison utility, diagnostic replay, previous macOS lock file and development caches |
| `results/teammate/` | Original supplied tables and provenance. The identical ETTh2 stability table is stored once in [the local run](../runs/etth2_v1/stability_by_dataset.csv) and verified by its original checksum. |
| `results/previous/` | Superseded reports and comparison table. Their paths and descriptions refer to the earlier layout. |
| `results/project_v1/`, `results/anchor_v1/`, `results/etth2_v1/` | Supplementary local forecasts, tables and training summaries. The three original Gaussian control predictions needed for anchor replay remain under `runs/project_v1/predictions/`. |
| `results/validation_replay.csv` | Width, miss penalty, coverage and bias for each of the 52 independently replayed relative-anchor epochs |
| `results/shared_outputs.json` | Historical record of the pre-reorganization deduplication |

## Optional diagnostics

From the repository root, run `.\.venv\Scripts\python.exe -B -m unittest discover -q` for the tests. Run `.\.venv\Scripts\python.exe -B archive/codes/compare_reproduction.py` for a read-only comparison with the original team tables. The optional local script `codes/diagnose_anchor.py` retrains six temporary fits and refreshes `results/validation_replay.csv` only after checking every score and restored prediction.

The diagnostic confirmed all six selected checkpoints. For ETTh2 seed 0, epoch 6 had mean interval width 29.63, penalty 5.73 and coverage 89.4%. At epoch 7 the width fell to 19.78, the penalty rose to 48.04 and coverage fell to 50.3%. The decrease in width was too small to offset the increase in missed observations. The score rose from 35.36 to 67.82. For ETTh1 seed 0, width fell from 11.76 to 7.75 between epochs 1 and 7 while coverage fell from 92.7% to 77.6%.

Some prediction arrays share storage via hard links with the corresponding original control. Treat them as read-only. The active workflow never reads model inputs from this archive.
