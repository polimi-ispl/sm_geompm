"""
Name:        eval_mAP.py
Author:      Antonio Rizzitiello
Date:        18 January 2026
Description: Computes the mean Average Precision (mAP) from a directory of AP CSV files.
"""



import csv
import sys
from pathlib import Path


ap_values = []

for csv_file in Path(sys.argv[1]).iterdir():
    if csv_file.suffix.lower() == '.csv':
        with open(csv_file, newline='', encoding='utf-8-sig') as file:
            reader = csv.reader(file)
            header = next(reader)  # read the header row
            row = next(reader)     # read the first data row
            ap_values.append(float(row[0]))
            if not (0 <= ap_values[-1] <= 1 and 'ap' in header[0].lower()): raise ValueError

mean_ap = sum(ap_values) / len(ap_values)

print(format(mean_ap, ".3f"))
