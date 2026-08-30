"""
Name:        plot_matches_colored.py
Author:      Antonio Rizzitiello
Date:        18 January 2026
Description: Plots the top-N matching windows by overlaying the query MIDI onto the score.
"""


import argparse
import csv
import math
import pathlib

import numpy as np
import pretty_midi
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Rectangle




def load_and_scale_notes(midi_path, scale_time):

    pm = pretty_midi.PrettyMIDI(str(midi_path))
    ppq = pm.resolution
    notes = []


    for inst in pm.instruments:
        for n in inst.notes:
            # quantise to integer ticks for stability
            start_tick = int(round(pm.time_to_tick(n.start)))
            end_tick = int(round(pm.time_to_tick(n.end)))

            onset_beats = start_tick / ppq
            dur_beats = (end_tick - start_tick) / ppq
            if dur_beats <= 0:
                continue

            onset_units = onset_beats * scale_time
            dur_coord = np.log2(dur_beats / 4.0)

            notes.append((n.pitch, onset_units, dur_coord, onset_beats, onset_beats + dur_beats))
    notes.sort(key=lambda x: (x[1], x[0], x[2]))
    return notes, ppq, pm


def group_by_onset(notes, eps):
    # group notes whose onset units differ by less than epsilon
    groups = []
    current = []
    onset_ref = None

    for note in notes:
        if onset_ref is None or abs(note[1] - onset_ref) < eps:
            current.append(note)
            if onset_ref is None:
                onset_ref = note[1]
        else:
            groups.append(current)
            current = [note]
            onset_ref = note[1]
    if current:
        groups.append(current)
    return groups


def build_windows(groups, w_units, eps_border):


    windows_meta = []
    n_groups = len(groups)
    start_idx = 0

    while start_idx < n_groups:

        start_group = groups[start_idx]
        anchor_onset_units = start_group[0][1]
        anchor_onset_beats = start_group[0][3]
        end_time_units = anchor_onset_units + w_units - eps_border

        idx = start_idx
        last_end_beats = anchor_onset_beats
        while idx < n_groups and groups[idx][0][1] <= end_time_units:
            last_end_beats = max(last_end_beats, max(n[4] for n in groups[idx]))
            idx += 1

        # one window per lead note
        for lead in start_group:
            windows_meta.append((anchor_onset_beats, last_end_beats, lead[0]))  # anchor pitch

        start_idx += 1

    return windows_meta


def compute_downbeats_beats(pm: pretty_midi.PrettyMIDI):
    # downbeat positions for placing bar number ticks on x axis

    downbeats_sec = pm.get_downbeats()
    ppq = pm.resolution

    downbeats_beats = []


    for t_sec in downbeats_sec:
        tick = pm.time_to_tick(t_sec)
        beat = tick / ppq
        downbeats_beats.append(beat)

    return downbeats_beats



def load_query_fragment(midi_path):

    pm = pretty_midi.PrettyMIDI(str(midi_path))
    ppq = pm.resolution
    qnotes = []
    for inst in pm.instruments:
        for n in inst.notes:
            start_tick = int(round(pm.time_to_tick(n.start)))
            end_tick = int(round(pm.time_to_tick(n.end)))

            onset_beats = start_tick / ppq
            dur_beats = (end_tick - start_tick) / ppq
            if dur_beats <= 0:
                continue

            qnotes.append((n.pitch, onset_beats, onset_beats + dur_beats))

    if not qnotes:
        raise RuntimeError("the query midi doesn't contain any note")

    qnotes.sort(key=lambda x: (x[1], x[0], x[2]))

    anchor_time = qnotes[0][1]

    shifted_qnotes = []

    for p, s, e in qnotes:
        shifted_start = s - anchor_time
        shifted_end = e - anchor_time
        shifted_qnotes.append((p, shifted_start, shifted_end))

    qnotes = shifted_qnotes

    return qnotes, ppq


def pitch_shift_for_window_anchor(w_anchor_pitch, query_notes, onset_eps_beats):
    # choose a query anchor pitch from the first onset group and return the pitch shift to align it to the window's anchor pitch
    if not query_notes:
        return 0.0

    first_onset = float("inf")
    for pitch, start, end in query_notes:
        if start < first_onset:
            first_onset = start


    candidates = []
    for pitch, start, end in query_notes:
        if abs(start - first_onset) < onset_eps_beats:
            candidates.append(pitch)

    if not candidates:
        candidates = [query_notes[0][0]]

    # use the same anchor rule as the matcher, lowest pitch at the first onset
    q_anchor = min(candidates)
    return w_anchor_pitch - q_anchor




def read_gt_indices(path):
    gt = set()
    with open(path, "rt", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or "idx" not in reader.fieldnames:
            raise RuntimeError(f"ground-truth CSV '{path}' must contain header 'idx'")
        for row in reader:
            s = (row.get("idx") or "").strip()
            if not s:
                continue
            try:
                gt.add(int(s))
            except ValueError:
                continue
    return gt



def read_distance_pairs(path: pathlib.Path):
    #read a distance CSV file with columns: idx,distance

    idxs = []
    dists = []

    with open(path, "rt", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or "idx" not in reader.fieldnames or "distance" not in reader.fieldnames:
            raise RuntimeError(f"distance CSV '{path}' must contain headers 'idx,distance'")

        for row in reader:
            s_idx = (row.get("idx") or "").strip()
            s_dist = (row.get("distance") or "").strip()
            if not s_idx or not s_dist:
                continue
            try:
                idxs.append(int(s_idx))
                dists.append(float(s_dist))
            except ValueError:
                continue


    if idxs:
        return idxs, dists

    raise RuntimeError("no 'idx,distance' rows found in distance CSV")


# PLOTTING

@mpl.rc_context(
    {"text.usetex": False, "font.family": "DejaVu Sans", "font.size": 22, "lines.linewidth": 2}
)
def plot_panels(
    notes,
    windows_meta,
    best_idxs,
    best_dists,
    query_notes,
    onset_eps_beats,
    downbeats_beats,
    beats_per_row,
    out_path,
    gt_set,
):

    
    if notes:
        max_beat = 0.0
        for n in notes:
            if n[4] > max_beat:
                max_beat = n[4]
    else:
        max_beat = 0.0

    
    rows = max(1, math.ceil(max_beat / beats_per_row))
    fig_h = 2.2 * rows
    fig, axes = plt.subplots(rows, 1, figsize=(12, fig_h), sharex=False)

    if rows == 1:
        axes = [axes]

    
    if notes:
        min_pitch = float("inf")
        max_pitch = float("-inf")
        for n in notes:
            if n[0] < min_pitch:
                min_pitch = n[0]
            if n[0] > max_pitch:
                max_pitch = n[0]
        y_min = min_pitch - 1
        y_max = max_pitch + 1
    else:
        y_min = 0
        y_max = 1


    idx_to_dist = {}
    for i in range(len(best_idxs)):
        idx_to_dist[best_idxs[i]] = best_dists[i]


    for r in range(rows):
        ax = axes[r]
        placed_label_anchors = []  # (x,y) of already placed distance labels in this row
        row_start = r * beats_per_row
        row_end = (r + 1) * beats_per_row

        ax.set_xlim(row_start, row_end)
        ax.set_ylim(y_min, y_max)

        if r == rows - 1:
            ax.set_xlabel("Bars", fontsize=10)
        ax.set_ylabel("Pitch", fontsize=8)

        # major ticks at downbeats (bar starts)
        bar_idxs_in_row = []
        for i, b in enumerate(downbeats_beats):
            if row_start <= b <= row_end:
                bar_idxs_in_row.append(i)

        if len(bar_idxs_in_row) > 0:
            xticks = []
            xtlabels = []
            for i in bar_idxs_in_row:
                xticks.append(downbeats_beats[i])
                xtlabels.append(str(i + 1))
            ax.set_xticks(xticks)
            ax.set_xticklabels(xtlabels)

        ax.grid(True, axis="x", alpha=0.15)
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", labelsize=7)

        for note in notes:
            p = note[0]
            b_start = note[3]
            b_end = note[4]

            if b_end < row_start or b_start > row_end:
                continue

            xs = max(b_start, row_start)
            xe = min(b_end, row_end)
            ax.hlines(p, xs, xe, linewidth=3.0, color="grey", alpha=0.4, zorder=0)


        for w_idx in best_idxs:
            w_start, w_end, w_anchor_pitch = windows_meta[w_idx]

            if w_end < row_start or w_start > row_end:
                continue

            pitch_shift = pitch_shift_for_window_anchor(
                w_anchor_pitch, query_notes, onset_eps_beats=onset_eps_beats
            )

            q_vis = []
            for qnote in query_notes:
                qp = qnote[0]
                qs = qnote[1]
                qe = qnote[2]

                qs_shift = qs + w_start
                qe_shift = qe + w_start

                if qe_shift < row_start or qs_shift > row_end:
                    continue

                start_x = max(qs_shift, row_start)
                end_x = min(qe_shift, row_end)
                q_vis.append((qp + pitch_shift, start_x, end_x))

            if len(q_vis) == 0:
                continue

            row_min_p = float("inf")
            row_max_p = float("-inf")
            for qv in q_vis:
                p = qv[0]
                if p < row_min_p:
                    row_min_p = p
                if p > row_max_p:
                    row_max_p = p
            row_min_p -= 0.5
            row_max_p += 0.5

            x_left = float("inf")
            x_right = float("-inf")
            for qv in q_vis:
                s = qv[1]
                e = qv[2]
                if s < x_left:
                    x_left = s
                if e > x_right:
                    x_right = e

            if w_idx in gt_set:
                box_color = "lightblue"
            else:
                box_color = "lightcoral"

            box = Rectangle(
                (x_left, row_min_p),
                width=x_right - x_left,
                height=row_max_p - row_min_p,
                facecolor=box_color,
                edgecolor=box_color,
                alpha=0.25,
                zorder=0.3,
            )
            ax.add_patch(box)

            if w_idx in gt_set:
                note_color = "blue"
            else:
                note_color = "red"

            for qv in q_vis:
                qp_s = qv[0]
                qs_s = qv[1]
                qe_s = qv[2]
                ax.hlines(qp_s, qs_s, qe_s, linewidth=0.5, color=note_color, zorder=2, alpha=0.7)

            # draw distance label (avoid overlap)
            if row_start <= w_start < row_end:
                if w_idx in gt_set:
                    label_color = "blue"
                else:
                    label_color = "red"

                x_label = x_left
                y_top = row_max_p + 0.3
                y_label = y_top
                va_lbl = "bottom"

                x_thresh = 4  # beats (x-axis)
                y_thresh = 3  # pitch units (y-axis)
                for (xp, yp) in placed_label_anchors:
                    if abs(xp - x_label) < x_thresh and abs(yp - y_top) < y_thresh:
                        y_label = row_min_p - 0.3
                        va_lbl = "top"
                        break

                # if still colliding, keep stepping downward
                while True:
                    collided = False
                    for (xp, yp) in placed_label_anchors:
                        if abs(xp - x_label) < x_thresh and abs(yp - y_label) < y_thresh:
                            collided = True
                            break
                    if not collided:
                        break
                    y_label -= 0.8

                ax.text(
                    x_label,
                    y_label,
                    f"{idx_to_dist[w_idx]:.3f}",
                    ha="left",
                    va=va_lbl,
                    fontsize=10,
                    color=label_color,
                    zorder=3,
                )
                placed_label_anchors.append((x_label, y_label))

    fig.tight_layout(h_pad=0.7)
    fig.savefig(out_path, dpi=150)
    print("figure saved to " + str(out_path))



if __name__ == "__main__":


    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("midi_file", type=pathlib.Path)
    ap.add_argument("distances_csv", type=pathlib.Path)
    ap.add_argument("window_len_beats", type=float)
    ap.add_argument("--scale-time", "--scale_time", "--SCALE_TIME", dest="scale_time", type=float, required=True)
    ap.add_argument("--query-midi", type=pathlib.Path, required=True)
    ap.add_argument("--gt", type=pathlib.Path, required=True)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--row-beats", type=float, default=6.0)
    ap.add_argument("--out", type=pathlib.Path, default="matches.png")
    args = ap.parse_args()

    if not math.isfinite(args.scale_time) or args.scale_time <= 0:
        ap.error("--scale-time must be a positive finite number")

    gt_set = read_gt_indices(args.gt)

    notes, ppq, pm = load_and_scale_notes(args.midi_file, args.scale_time)
    w_units = args.window_len_beats * args.scale_time


    tick_units = (1.0 / ppq) * args.scale_time
    eps_group_units = 0.5 * tick_units  # half-tick for stable onset grouping
    eps_border_units = tick_units / 1000  # tiny epsilon for consistent windowing

    groups = group_by_onset(notes, eps=eps_group_units)
    windows_meta = build_windows(groups, w_units, eps_border=eps_border_units)

    downbeats_beats = compute_downbeats_beats(pm)


    idxs, dists = read_distance_pairs(args.distances_csv)


    print("using distances CSV: " + str(args.distances_csv))


    order = np.lexsort((np.asarray(idxs), np.asarray(dists)))

    best_idxs = []
    best_dists = []

    for i in order[: args.top]:
        best_idxs.append(idxs[i])
        best_dists.append(dists[i])

    # load query midi fragment (tick-quantised) and derive onset epsilon (beats)
    query_notes, query_ppq = load_query_fragment(args.query_midi)
    onset_eps_beats = 0.5 / query_ppq  # half-tick in beats


    plot_panels(
        notes,
        windows_meta,
        best_idxs,
        best_dists,
        query_notes,
        onset_eps_beats,
        downbeats_beats,
        args.row_beats,
        args.out,
        gt_set,
    )
