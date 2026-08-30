"""
Name:        build_kdtrees_windows.py
Author:      Antonio Rizzitiello
Date:        18 January 2026
Description: Creates a kd-tree for every overlapping window of a MIDI file.
"""


import argparse
import pathlib
import pickle
import numpy as np
import pretty_midi
from scipy.spatial import cKDTree 




def load_and_scale_notes(midi_path: pathlib.Path, scale_time: float):
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    ppq = pm.resolution

    notes = []
    for inst in pm.instruments:
        for n in inst.notes:
            #quantise times to integer ticks for stability
            start_tick = int(round(pm.time_to_tick(n.start)))
            end_tick = int(round(pm.time_to_tick(n.end)))

            onset_beats = start_tick / ppq
            dur_beats = (end_tick - start_tick) / ppq
            if dur_beats <= 0:
                continue

            onset_units = onset_beats * scale_time
            dur_coord = np.log2(dur_beats / 4.0)

            notes.append((n.pitch, onset_units, dur_coord))

    notes.sort(key=lambda x: (x[1], x[0], x[2]))
    return notes, ppq


def group_by_onset(notes, eps):
    #group notes whose onset units differ by less than epsilon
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
    # returns two lists: absolute coordinates for optional debugging (windows_orig) and normalized coordinates (windows_norm)

    windows_orig = []
    windows_norm = []
    n_groups = len(groups)
    start_idx = 0

    while start_idx < n_groups:
        start_group = groups[start_idx]
        start_onset = start_group[0][1]
        end_time = start_onset + w_units - eps_border

        idx = start_idx
        flattened_rest = []
        while idx < n_groups and groups[idx][0][1] <= end_time:
            if idx != start_idx:
                flattened_rest.extend(groups[idx])
            idx += 1

        for lead in start_group:
            win = [lead]
            for n in start_group:
                if n is not lead:
                    win.append(n)
            win.extend(flattened_rest)

            windows_orig.append(win)

            onset_shift = win[0][1]
            pitch_shift = win[0][0]
            win_norm = []
            for p, o, d in win:
                win_norm.append((p - pitch_shift, o - onset_shift, d))
            windows_norm.append(win_norm)

        
        start_idx += 1

    return windows_orig, windows_norm


def build_kdtrees(windows_norm):
    kdtrees = []
    for win in windows_norm:
        array = np.asarray(win, dtype=float)
        kdtrees.append(cKDTree(array))
    return kdtrees




def print_windows_summary(w_orig):
    for idx, wo in enumerate(w_orig):
        # onset normalise using this window's anchor onset
        onset0 = wo[0][1]
        wn_onset_only = []
        for p, o, d in wo:
            wn_onset_only.append((p, o - onset0, d))

        first = wn_onset_only[0]
        if wn_onset_only:
            # choose the last element among those with maximum onset
            last_idx = 0
            max_onset = wn_onset_only[0][1]

            for i in range(1, len(wn_onset_only)):
                onset_value = wn_onset_only[i][1]
                if onset_value > max_onset or (onset_value == max_onset and i > last_idx):
                    max_onset = onset_value
                    last_idx = i

            last = wn_onset_only[last_idx]
        else:
            last = first


        pitches_list = []
        for i in wo:
            pitches_list.append(str(int(round(i[0]))))

        pitches_abs = ",".join(pitches_list)

        print(
            str(idx) + "\t" +
            str(first[0]) + "," + str(round(first[1], 1)) + "," + str(round(first[2], 1)) + "\t" +
            str(last[0]) + "," + str(round(last[1], 1)) + "," + str(round(last[2], 1)) + "\t" +
            str(pitches_abs)
        )




if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("midi_file", type=pathlib.Path)
    parser.add_argument("window_length", type=float)
    parser.add_argument("--scale-time", type=float, required=True)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    if not np.isfinite(args.window_length) or args.window_length <= 0:
        parser.error("window_length must be a positive finite number")

    if not np.isfinite(args.scale_time) or args.scale_time <= 0:
        parser.error("--scale-time must be a positive finite number")

    midi_path = args.midi_file
    w_units = args.window_length * args.scale_time
    out_path = args.out or midi_path.with_name(str(midi_path.stem) + "_windows_kdtrees.pkl")

    notes, ppq = load_and_scale_notes(midi_path, args.scale_time)

    if not notes:
        raise ValueError("the midi file doesn't contain any note")

    # ppq & scale-time aware tolerances
    tick_units = (1.0 / ppq) * args.scale_time
    eps_group = 0.5 * tick_units # half tick for stable chord grouping
    eps_border = tick_units / 1000 # tiny epsilon for consistent windowing

    groups = group_by_onset(notes, eps=eps_group)
    windows_orig, windows_norm = build_windows(groups, w_units, eps_border)

    kdtrees = build_kdtrees(windows_norm)

    print("windows (onset normalized):")
    print_windows_summary(windows_orig)

    with open(out_path, "wb") as fh:
        pickle.dump(kdtrees, fh)

    print("\nsaved " + str(len(kdtrees)) + " kd-trees to " + str(out_path) + "\n")




