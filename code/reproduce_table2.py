r"""
reproduce_table2.py

Reproduces Table 2's weather tests and the historical burned-through-gap
sensitivity analysis from released CSVs. No imagery or checkpoints required.
Weather supports an association, not proof that fire continued on each gap
day. The burned-through comparison cannot rule out a temporary fire pause.

Requires scipy (pip install scipy) in addition to pandas/numpy.

Run from any directory:
    python reproduce_table2.py [--data-dir PATH]
"""
import argparse
from pathlib import Path
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# (display name, column, direction the gap should differ)
VARS = [
    ("Precipitation",        "precip_mm",     "greater"),
    ("Specific humidity",    "spec_humidity", "greater"),
    ("Max. temperature",     "tmax_K",        "less"),
    ("Energy release comp.", "erc",           "less"),
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args(argv)
    fdw = pd.read_csv(args.data_dir / "fire_day_weather.csv")
    gew = pd.read_csv(args.data_dir / "gap_events_weather.csv")

    gap = fdw[fdw.day_type == "interior_gap"]
    det = fdw[fdw.day_type == "detection"]

    print("=== Day-level Mann-Whitney (one-sided), interior-gap vs. detection ===")
    for name, col, direction in VARS:
        a = gap[col].dropna()
        b = det[col].dropna()
        stat, p = mannwhitneyu(a, b, alternative=direction)
        print(f"  {name:<22} gap {direction:<8} p = {p:.2e}  "
              f"(n_gap={len(a)}, n_det={len(b)})")

    print("\n=== Fire-level paired Wilcoxon (one-sided), per-fire MEDIAN ===")
    print("    (mean-pairing does NOT reproduce these values -- median is")
    print("     required, see paper Methods / README note)")
    for name, col, direction in VARS:
        gm = gap.groupby("fire_id")[col].median()
        dm = det.groupby("fire_id")[col].median()
        paired = pd.concat([gm.rename("gap"), dm.rename("detection")], axis=1).dropna()
        x = paired.gap.values
        y = paired.detection.values
        stat, p = wilcoxon(x, y, alternative=direction)
        print(f"  {name:<22} paired {direction:<8} p = {p:.2e}  "
              f"(n_fires={len(paired)})")

    print("\n=== Sensitivity check: precipitation on burned-through gaps ===")
    print("    Historical comparison of per-gap mean precipitation against detection days;")
    print("    these are different aggregation units, not a causal or confound-free test.")
    bt = gew[gew.post_ge_pre == True]  # noqa: E712
    print(f"  burned-through gap events: {len(bt)}")
    det_precip = det.precip_mm.dropna()
    stat, p = mannwhitneyu(bt.gap_mean_precip_mm.dropna(), det_precip,
                            alternative="greater")
    print(f"  burned-through gap precip > detection precip: p = {p:.2e}")
    bt_rain = (bt.gap_max_precip_mm > 2).mean()
    det_rain = (det.precip_mm > 2).mean()
    print(f"  rain>2mm: burned-through gaps {100*bt_rain:.1f}% vs. "
          f"detection {100*det_rain:.1f}% (ratio {bt_rain/det_rain:.1f}x)")
    print("    Above: any rainy day within a gap vs. a single rainy detection day.")


if __name__ == "__main__":
    main()
