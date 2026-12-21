"""
VeriID AI - ELA threshold calibration helper (Member 4)
Run from the repo root:  python scripts/calibrate_ela.py
Prints the real ELA score and region count for every sample image, grouped by
folder, so you can pick TAMPER_SCORE_THRESHOLD / MIN_CONTOUR_AREA from data.
"""

import glob
import os
import sys

# Make `src` importable no matter where the script is launched from
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.ela_engine import analyze_image_tampering, TAMPER_SCORE_THRESHOLD, MIN_CONTOUR_AREA

SAMPLES = os.path.join(ROOT, "data", "test_samples")
EXTS = ("*.jpg", "*.jpeg", "*.png")

# Folders whose images are expected to be tampered
TAMPERED_FOLDERS = {"tampered"}


def main():
    print(f"Current settings: TAMPER_SCORE_THRESHOLD={TAMPER_SCORE_THRESHOLD}, MIN_CONTOUR_AREA={MIN_CONTOUR_AREA}\n")
    rows = []
    for folder in sorted(os.listdir(SAMPLES)):
        path = os.path.join(SAMPLES, folder)
        if not os.path.isdir(path):
            continue
        files = sorted(f for ext in EXTS for f in glob.glob(os.path.join(path, ext)))
        for f in files:
            # skip the "_live" selfie photos; ELA is run on the document image only
            if os.path.splitext(os.path.basename(f))[0].endswith("_live"):
                continue
            r = analyze_image_tampering(f)
            rows.append((folder, os.path.basename(f), r["anomaly_score"], len(r["flagged_regions"]), r["tampering_detected"]))

    print(f"{'folder':14}{'file':36}{'score':>8}{'regions':>9}  flagged")
    print("-" * 78)
    for folder, name, score, regions, flagged in rows:
        print(f"{folder:14}{name:36}{score:8.2f}{regions:9d}  {flagged}")

    tp = sum(1 for r in rows if r[0] in TAMPERED_FOLDERS and r[4])
    fn = sum(1 for r in rows if r[0] in TAMPERED_FOLDERS and not r[4])
    fp = sum(1 for r in rows if r[0] not in TAMPERED_FOLDERS and r[4])
    tn = sum(1 for r in rows if r[0] not in TAMPERED_FOLDERS and not r[4])
    print(f"\nTampered folder: caught {tp}, missed {fn}")
    print(f"All other folders: false alarms {fp}, correctly clean {tn}")
    print("(stress_tests and impersonation contain mixed cases, so judge those by eye.)")


if __name__ == "__main__":
    main()