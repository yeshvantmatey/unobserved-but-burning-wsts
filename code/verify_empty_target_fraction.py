"""Count empty targets for an explicitly chosen benchmark sample population.

This is a historical two-fold diagnostic, not the camera-ready Table 3 scorer.
It requires separately obtained WSTS HDF5 imagery and the benchmark src/.
No model inference is performed, but dataset construction inventories imagery.

The legacy default test adjustment is five days; the original historical
stratified script used one day. These are different eligible populations.
Do not assume either reproduces historical percentages without checking its
membership against the saved manifest. Camera-ready exports retain their
own documented sample manifests and must not be silently overwritten.

Example:
  python verify_empty_target_fraction.py --benchmark-src PATH_TO_SRC \
      --data-dir PATH_TO_HDF5 --test-adjustment 5
Use --help without installing the benchmark or importing its model stack.
"""
import argparse
from pathlib import Path
import sys

DEFAULT_FLAGS = Path(__file__).resolve().parent.parent / "data" / "wsts_label_flags.csv"
SPLITS = {0: (2021, [2018, 2019]), 7: (2018, [2019, 2020]),
          4: (2020, [2018, 2021]), 10: (2019, [2020, 2021])}


def empty_target_fraction(ds, lookup):
    """Use the actual enumerated target days; reject incomplete flag coverage."""
    n_empty = 0
    for _, fire, in_fire_idx in ds.kept_samples:
        target_day = in_fire_idx + ds.skip_initial_samples + ds.n_leading_observations
        key = (str(fire), target_day)
        if key not in lookup:
            raise ValueError(f"Missing flag identity: {key}")
        n_empty += int(lookup[key] == 0)
    return n_empty, len(ds.kept_samples)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-src", type=Path, required=True,
                        help="Benchmark src directory containing dataloader/.")
    parser.add_argument("--data-dir", type=Path, required=True, help="WSTS HDF5 root.")
    parser.add_argument("--flags-csv", type=Path, default=DEFAULT_FLAGS)
    parser.add_argument("--folds", type=int, choices=tuple(SPLITS), nargs="+", default=[0, 7])
    parser.add_argument("--test-adjustment", type=int, default=5,
                        help="Eligible targets begin at this zero-based day index (default: 5).")
    args = parser.parse_args(argv)
    if args.test_adjustment < 1:
        parser.error("--test-adjustment must be at least 1")
    if not (args.benchmark_src / "dataloader" / "FireSpreadDataset.py").is_file():
        parser.error("--benchmark-src must contain dataloader/FireSpreadDataset.py")
    if not args.data_dir.is_dir() or not args.flags_csv.is_file():
        parser.error("The data directory and flag CSV must exist.")

    sys.path.insert(0, str(args.benchmark_src.resolve()))
    from NoisyFireSpreadDataset import NoisyFireSpreadDataset, read_label_flags
    flags = read_label_flags(args.flags_csv)
    lookup = {(r.fire_id, int(r.day_index)): int(r.fire_pixels) for r in flags.itertuples()}
    print(f"Single-day inputs; eligible target index >= {args.test_adjustment}.")
    for fold in args.folds:
        test_year, stats_years = SPLITS[fold]
        ds = NoisyFireSpreadDataset(
            data_dir=str(args.data_dir), included_fire_years=[test_year],
            n_leading_observations=1,
            n_leading_observations_test_adjustment=args.test_adjustment,
            crop_side_length=128, load_from_hdf5=True, is_train=False,
            remove_duplicate_features=False, features_to_keep=None,
            return_doy=False, stats_years=stats_years,
            label_flags_csv=args.flags_csv, label_filter="standard")
        empty, total = empty_target_fraction(ds, lookup)
        if not total:
            raise ValueError(f"Fold {fold} contains no eligible targets.")
        print(f"Fold {fold} / test {test_year}: {empty}/{total} = {100*empty/total:.3f}% empty targets.")


if __name__ == "__main__":
    main()
