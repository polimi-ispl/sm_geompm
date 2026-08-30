# Chamfer and Percentile Hausdorff Distances for Polyphonic Music Pattern Matching

Accompanying code for the paper **"Chamfer and Percentile Hausdorff Distances for Polyphonic Music Pattern Matching"** by Antonio Rizzitiello, Riccardo Giampiccolo, Achille Frigeri, Augusto Sarti, and Alberto Bernardini (submitted to Pattern Recognition Letters).

The complete experimental results are available at <https://doi.org/10.5281/zenodo.22181155>, while the BaShoF dataset, used in this work, is available at <https://doi.org/10.5281/zenodo.22035056>.

## Contents

| Script | Purpose |
|---|---|
| `build_kdtrees_windows.py` | Creates one k-d tree for every anchored overlapping window of a score MIDI file. |
| `compute_chamfer.py` | Computes classical or trimmed directed Chamfer distances between a MIDI query and every stored score window. |
| `compute_hausdorff.py` | Computes classical or percentile directed Hausdorff distances between a MIDI query and every stored score window. |
| `eval_AP.py` | Computes non-interpolated Average Precision from one distance CSV and one ground-truth CSV. |
| `eval_mAP.py` | Computes the arithmetic mean of AP values contained in a directory of individual AP CSV files. |
| `plot_matches_colored.py` | Produces a piano-roll visualization of the top-ranked windows, overlaying the aligned query. |

## Dependencies

numpy, scipy, pretty_midi, scikit-learn, matplotlib

## Typical workflow

The following example uses a window length of eight beats and `sigma = 1`.

### 1. Build score-window k-d trees

```bash
python build_kdtrees_windows.py bach1.mid 8 \
  --scale-time 1 \
  --out bach1_windows_kdtrees_1.pkl
```

The window length should be at least as long as the query. A separate k-d tree file must be built for each value of `sigma`.

### 2. Compute distances

Directed Chamfer:

```bash
python compute_chamfer.py querybach1.mid bach1_windows_kdtrees_1.pkl \
  --scale-time 1 \
  --approx 0 \
  --out distances_chamfer_1.csv
```

Trimmed directed Chamfer (retaining the lowest 90% of query-to-window nearest-neighbor distances):

```bash
python compute_chamfer.py querybach1.mid bach1_windows_kdtrees_1.pkl \
  --scale-time 1 \
  --trim 90 \
  --approx 0 \
  --out distances_chamfer90_1.csv
```

Directed Hausdorff:

```bash
python compute_hausdorff.py querybach1.mid bach1_windows_kdtrees_1.pkl \
  --scale-time 1 \
  --approx 0 \
  --out distances_hausdorff_1.csv
```

90th-percentile directed Hausdorff:

```bash
python compute_hausdorff.py querybach1.mid bach1_windows_kdtrees_1.pkl \
  --scale-time 1 \
  --percentile 90 \
  --approx 0 \
  --out distances_hausdorff90_1.csv
```

The paper experiments use exact nearest-neighbor searches, corresponding to `--approx 0`.

### 3. Compute Average Precision

```bash
python eval_AP.py \
  --gt gt_bach1.csv \
  --distance distances_chamfer_1.csv \
  --ap-out AP_chamfer_1.csv
```

`eval_AP.py` infers the method, level, and `sigma` metadata from filenames following these conventions:

```text
distances_chamfer_<sigma>.csv
distances_chamfer<level>_<sigma>.csv
distances_hausdorff_<sigma>.csv
distances_hausdorff<level>_<sigma>.csv
```

### 4. Compute mean Average Precision

Place the individual AP CSV files to be averaged in one directory, then run:

```bash
python eval_mAP.py path/to/ap_csv_directory
```

### 5. Plot the top-ranked windows

```bash
python plot_matches_colored.py bach1.mid distances_chamfer_1.csv 8 \
  --scale-time 1 \
  --query-midi querybach1.mid \
  --gt gt_bach1.csv \
  --top 25 \
  --row-beats 36 \
  --out top25_chamfer_1.png
```

Score notes are drawn in gray. Query overlays are blue for ground-truth windows and red for non-relevant windows.

## Notes

- Use the same `--scale-time` value when building the k-d trees and computing distances.
- Rebuild the k-d trees whenever the score MIDI, window length, or `sigma` changes.
- Keep the standard distance filename conventions when using `eval_AP.py`, because metadata are inferred from the filename.
- Use `--approx 0` to reproduce the exact-nearest-neighbor experiments reported in the paper.

## Citation

Until the journal article receives its final bibliographic information, you can cite the accompanying manuscript as:

```bibtex
@unpublished{rizzitiello2026chamfer,
  title  = {Chamfer and Percentile Hausdorff Distances for Polyphonic Music Pattern Matching},
  author = {Rizzitiello, Antonio and Giampiccolo, Riccardo and Frigeri, Achille and Sarti, Augusto and Bernardini, Alberto},
  year   = {2026},
  note   = {Manuscript submitted to Pattern Recognition Letters}
}
```

