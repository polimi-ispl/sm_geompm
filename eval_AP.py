"""
Name:        eval_AP.py
Author:      Antonio Rizzitiello
Date:        18 January 2026
Description: Computes non-interpolated Average Precision (AP) from one distance 
CSV file and a GT window index CSV file, and saves the AP value in a CSV file.
"""


import argparse
import csv
import math
import pathlib
import numpy as np
from sklearn.metrics import average_precision_score




def read_distances(path: str):
    """
    Read a distance CSV file with header:
        idx,distance

    Returns:
        idxs: int ndarray
        vals: float ndarray
    """
    idxs = []
    vals = []
    with open(path, "rt", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError(str(path) + ": empty CSV file")


        cleaned_header = []
        for part in header:
            cleaned_part = part.strip()
            cleaned_header.append(cleaned_part)
        header = cleaned_header
        
        if header != ["idx", "distance"]:
            raise ValueError(str(path) + ": expected CSV header ['idx', 'distance'], got " + repr(header))

        for lineno, row in enumerate(reader, start=2):
            
            if not row:
                continue

            row_is_empty = True
            
            for cell in row:
                if cell.strip():
                    row_is_empty = False
                    break
                
            if row_is_empty:
                continue
            
            if len(row) != 2:
                raise ValueError(f"{path}:{lineno}: expected 2 CSV columns, got: " + repr(row))
            try:
                idx = int(row[0].strip())
                distance = float(row[1].strip())
            except ValueError:
                raise ValueError(f"{path}:{lineno}: invalid numeric values: " + repr(row))

            if not math.isfinite(distance):
                raise ValueError(f"{path}:{lineno}: non-finite distance: " + repr(distance))

            idxs.append(idx)
            vals.append(distance)


    if not idxs:
        raise ValueError(str(path) + ": no valid distance rows found")

    return np.asarray(idxs, dtype=int), np.asarray(vals, dtype=float)



def read_gt_indices(path: str):
    gt = set()
    with open(path, "rt", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError(str(path) + ": empty CSV file")

        header = [part.strip() for part in header]
        if header != ["idx"]:
            raise ValueError(str(path) + ": expected CSV header ['idx'], got " + repr(header))

        for lineno, row in enumerate(reader, start=2):
            if not row or all(not cell.strip() for cell in row):
                continue
            if len(row) != 1:
                raise ValueError(str(path) + ":" + str(lineno) + ": expected 1 CSV column, got: " + repr(row))
            try:
                gt.add(int(row[0].strip()))
            except ValueError:
                raise ValueError(str(path) + ":" + str(lineno) + ": invalid GT index: " + repr(row))

    if not gt:
        raise ValueError("GT file has no indices, can't compute AP")

    return gt


def validate_window_indices(path: str, idxs: np.ndarray, gt_set: set):

  
    seen = set()
    duplicates = set()

    for idx in idxs:
        idx_int = int(idx)
        if idx_int in seen:
            duplicates.add(idx_int)
        else:
            seen.add(idx_int)

    if duplicates:
        sorted_duplicates = sorted(duplicates)
        first_duplicates = sorted_duplicates[:10]
        preview_values = []
        for value in first_duplicates:
            preview_values.append(str(value))
        preview = ", ".join(preview_values)

        if len(duplicates) > 10:
            preview += ", ..."
        raise ValueError(str(path) + ": duplicate window indices found: " + str(preview))

    missing_gt = sorted(gt_set - seen)
    if missing_gt:
        preview = ", ".join(str(value) for value in missing_gt[:10])
        if len(missing_gt) > 10:
            preview += ", ..."
        raise ValueError(str(path) + ": GT indices missing from distance file: " + str(preview))




def csv_number(value: float, ndigits: int):
    value = round(float(value), ndigits)
    if value == 0:
        value = 0.0
    return str(value)


def infer_distance_metadata(path: str):
    name = pathlib.Path(path).name

    specs = [
        ("distances_chamfer90_", "CD90", "cd90_ap", "cd90_ap_percent", "90"),
        ("distances_chamfer80_", "CD80", "cd80_ap", "cd80_ap_percent", "80"),
        ("distances_chamfer70_", "CD70", "cd70_ap", "cd70_ap_percent", "70"),
        ("distances_chamfer60_", "CD60", "cd60_ap", "cd60_ap_percent", "60"),
        ("distances_chamfer50_", "CD50", "cd50_ap", "cd50_ap_percent", "50"),
        ("distances_chamfer_", "Chamfer", "chamfer_ap", "chamfer_ap_percent", ""),
        ("distances_hausdorff90_", "HD90", "hd90_ap", "hd90_ap_percent", "90"),
        ("distances_hausdorff80_", "HD80", "hd80_ap", "hd80_ap_percent", "80"),
        ("distances_hausdorff70_", "HD70", "hd70_ap", "hd70_ap_percent", "70"),
        ("distances_hausdorff60_", "HD60", "hd60_ap", "hd60_ap_percent", "60"),
        ("distances_hausdorff50_", "HD50", "hd50_ap", "hd50_ap_percent", "50"),
        ("distances_hausdorff_", "Hausdorff", "hausdorff_ap", "hausdorff_ap_percent", ""),
    ]

    for prefix, table_label, ap_field, ap_percent_field, level in specs:
        if name.startswith(prefix) and name.endswith(".csv"):
            sigma = name[len(prefix):-4]
            return table_label, sigma, ap_field, ap_percent_field, level

    stem = pathlib.Path(path).stem
    sigma = ""
    if "_" in stem:
        sigma = stem.rsplit("_", 1)[-1]

    return "Distance", sigma, "ap", "ap_percent", ""





def average_precision_sklearn(idxs: np.ndarray, distances: np.ndarray, gt_set: set):


    labels = []
    for idx in idxs:
        idx = int(idx)
        if idx in gt_set:
            labels.append(1)
        else:
            labels.append(0)

    y_true = np.asarray(labels, dtype=int)
    y_score = -np.asarray(distances, dtype=float)

    return float(average_precision_score(y_true, y_score))


def write_ap_csv(out_path: str, sigma: str, ap_field: str, ap_percent_field: str, level: str, ap_value: float):
    with open(out_path, "wt", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\r\n")
        writer.writerow([ap_field, ap_percent_field, "level", "sigma"])
        writer.writerow([
            csv_number(ap_value, 6),
            csv_number(ap_value * 100.0, 2),
            level,
            sigma,
        ])

if __name__ == "__main__":

    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--distance", "--dist", dest="distance", required=True)
    ap.add_argument("--ap-out", default="AP.csv")
    args = ap.parse_args()

    gt_set = read_gt_indices(args.gt)
    idx, dist = read_distances(args.distance)
    validate_window_indices(args.distance, idx, gt_set)

    table_label, sigma, ap_field, ap_percent_field, level = infer_distance_metadata(args.distance)

    AP = average_precision_sklearn(idx, dist, gt_set)
    print("{} AP: {:.6f} ({:.2f}%)\n".format(table_label, AP, AP * 100.0))

    write_ap_csv(args.ap_out, sigma, ap_field, ap_percent_field, level, AP)
    print("saved AP table to " + str(args.ap_out))
