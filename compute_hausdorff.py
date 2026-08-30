"""
Name:        compute_hausdorff.py
Author:      Antonio Rizzitiello
Date:        18 January 2026
Description: Computes the classical directed Hausdorff distance or its percentile 
variant between a query fragment and every k-d tree window in <windows_pkl>.
"""



import argparse
import csv
import pathlib
import pickle
import sys
import numpy as np
import pretty_midi
from scipy.spatial import cKDTree  


VALID_PERCENTILES = {90, 80, 70, 60, 50}


def scale_time_token(scale_time: float):
    scale = float(scale_time)
    if scale.is_integer():
        return str(int(scale))
    return str(scale)


def csv_distance(value: float):
    value = round(float(value), 6)
    if value == 0:
        value = 0.0
    return str(value)



def output_filename(percentile, scale_time: float):
    sigma = scale_time_token(scale_time)
    if percentile is None:
        return pathlib.Path("distances_hausdorff_" + str(sigma) + ".csv")
    return pathlib.Path("distances_hausdorff" + str(percentile) + "_" + str(sigma) + ".csv")



def load_and_normalise_query(midi_path: pathlib.Path, scale_time: float):
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    ppq = pm.resolution

    rows = []
    for inst in pm.instruments:
        for n in inst.notes:
            # quantise times to integer ticks for stability
            start_tick = int(round(pm.time_to_tick(n.start)))
            end_tick = int(round(pm.time_to_tick(n.end)))

            dur_ticks = end_tick - start_tick
            if dur_ticks <= 0:
                continue

            onset_beats = start_tick / ppq
            dur_beats = dur_ticks / ppq

        
            onset_units = onset_beats * scale_time
            dur_coord = np.log2(dur_beats / 4.0)

            rows.append((n.pitch, onset_units, dur_coord, start_tick))

    if not rows:
        raise ValueError("no notes found in " + str(midi_path))

    rows.sort(key=lambda x: x[1])

    first_tick = float("inf")
    for note in rows:
        if note[3] < first_tick:
            first_tick = note[3]

    # among notes at the earliest tick, select the one with the lowest pitch (anchor)
    anchor_note = None
    lowest_pitch = float("inf")
    for pitch, onset, dur, tick in rows:
        if tick == first_tick and pitch < lowest_pitch:
            lowest_pitch = pitch
            anchor_note = (pitch, onset, dur, tick)

    anchor_pitch = anchor_note[0]
    anchor_onset = anchor_note[1]

    normalized_points = []
    for pitch, onset, dur, tick in rows:
        normalized_points.append((pitch - anchor_pitch, onset - anchor_onset, dur))

    return np.asarray(normalized_points, dtype=float)



def hausdorff_nn_distance(query_pts: np.ndarray, window_tree, eps: float = 0.0, percentile=None):
    eps = max(0.0, float(eps))
    dists = window_tree.query(query_pts, k=1, eps=eps, workers=-1)[0]

    # classical Hausdorff: maximum nearest-neighbor distance
    if percentile is None:
        return float(np.max(dists))

    # percentile Hausdorff: percentile% order statistic of nearest-neighbor distances
    q = int(dists.shape[0])
    if q <= 0:
        raise ValueError("cannot compute percentile Hausdorff: empty distance array")

    k = int(np.floor((percentile / 100.0) * q))
    k = max(1, min(q, k))

    return float(np.partition(dists, k - 1)[k - 1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("query_midi", type=pathlib.Path)
    parser.add_argument("windows_pkl", type=pathlib.Path)
    parser.add_argument("--scale-time", type=float, required=True)
    parser.add_argument("-o", "--output", "--out", type=pathlib.Path)
    parser.add_argument("--approx", type=float, default=0.0)
    parser.add_argument("--percentile", type=int, choices=sorted(VALID_PERCENTILES, reverse=True))
    args = parser.parse_args()

    if not np.isfinite(args.scale_time) or args.scale_time <= 0:
        parser.error("--scale-time must be a positive finite number")

    if args.output:
        out_path = args.output
    else:
        out_path = output_filename(args.percentile, args.scale_time)

    query_pts = load_and_normalise_query(args.query_midi, args.scale_time)

    with open(args.windows_pkl, "rb") as fh:
        windows_trees = pickle.load(fh)

    if not isinstance(windows_trees, (list, tuple)) or not windows_trees:
        sys.exit("pickle does not contain a valid list of kd-trees")


    with out_path.open("w", encoding="utf-8", newline="") as out_stream:
        writer = csv.writer(out_stream)
        writer.writerow(["idx", "distance"])

        for idx, tree in enumerate(windows_trees):
            dist = hausdorff_nn_distance(query_pts, tree, eps=args.approx, percentile=args.percentile)
            writer.writerow([idx, csv_distance(dist)])
