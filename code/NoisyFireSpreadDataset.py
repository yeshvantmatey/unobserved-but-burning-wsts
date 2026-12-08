"""Target-selection wrapper for the released WSTS reliability annotations.

This camera-ready wrapper never changes input maps, targets, or preprocessing.
It can be installed beside the benchmark's dataloader/FireSpreadDataset.py,
or imported from this release's code/ directory with the benchmark src/ on
PYTHONPATH. The upstream benchmark and its dependencies are required.

Scoring names and historical aliases:
  standard / none: keep every eligible sample.
  flagged_only / exclude_flagged: remove flagged empty TARGETS only.
  detection_only / detection_day: remove ALL empty TARGETS.
  random_drop: remove the same sample count as flagged_only, uniformly at
    random; this is a training-set-size control, not an evaluation protocol.

Eligibility (including leading-day adjustment) is supplied by the caller.
Flagged maps remain available as inputs. No reconstruction overlay is part
of this release. Complete, unique label coverage is required for filtering;
incomplete coverage must not silently alter the evaluation population.
"""
from typing import Optional

import numpy as np
import pandas as pd

if __package__ and __package__.endswith("dataloader"):
    from .FireSpreadDataset import FireSpreadDataset
else:
    from dataloader.FireSpreadDataset import FireSpreadDataset


def read_label_flags(path):
    """Read flags with explicit boolean parsing and unique daily identities."""
    flags = pd.read_csv(path, dtype={"fire_id": str})
    required = {"fire_id", "day_index", "exclude_from_loss", "fire_pixels"}
    missing = required - set(flags.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    if flags[list(required)].isna().any().any():
        raise ValueError("Flag identities and required values must not be missing.")
    for col in ("day_index", "fire_pixels"):
        values = pd.to_numeric(flags[col], errors="raise")
        if ((values < 0) | (values != np.floor(values))).any():
            raise ValueError(f"{col} must contain nonnegative integers.")
        flags[col] = values.astype(np.int64)
    if flags.duplicated(["fire_id", "day_index"]).any():
        raise ValueError("Duplicate (fire_id, day_index) label rows.")
    normalized = flags.exclude_from_loss.astype(str).str.strip().str.lower()
    bool_values = normalized.map({"true": True, "false": False, "1": True, "0": False})
    if bool_values.isna().any():
        raise ValueError("exclude_from_loss must be True/False or 1/0.")
    flags["exclude_from_loss"] = bool_values.astype(bool)
    if (flags.exclude_from_loss & (flags.fire_pixels != 0)).any():
        raise ValueError("A flagged empty fire-day must have zero fire pixels.")
    return flags


class NoisyFireSpreadDataset(FireSpreadDataset):
    FILTER_ALIASES = {
        "none": "standard", "standard": "standard",
        "exclude_flagged": "flagged_only", "flagged_only": "flagged_only",
        "detection_only": "detection_only", "detection_day": "detection_only",
        "random_drop": "random_drop",
    }
    VALID_FILTERS = tuple(FILTER_ALIASES)

    def __init__(self, *args, label_flags_csv: Optional[str] = None,
                 label_filter: str = "none", random_drop_seed: int = 0, **kwargs):
        if label_filter not in self.FILTER_ALIASES:
            raise ValueError(f"Unknown label_filter {label_filter!r}; choose {self.VALID_FILTERS}.")
        if any(k in kwargs for k in ("reconstruct_overlay", "reconstruct_max_gap")):
            raise ValueError("Reconstruction overlays are outside this paper's release.")
        self.label_filter = self.FILTER_ALIASES[label_filter]
        if self.label_filter != "standard" and label_flags_csv is None:
            raise ValueError(f"{self.label_filter} requires label_flags_csv.")
        super().__init__(*args, **kwargs)
        if self.label_filter == "random_drop" and not self.is_train:
            raise ValueError("random_drop is a training control, not a scoring protocol.")

        self.flag_lookup = {}
        if label_flags_csv is not None:
            flags = read_label_flags(label_flags_csv)
            self.flag_lookup = {
                (r.fire_id, int(r.day_index)): (bool(r.exclude_from_loss), int(r.fire_pixels))
                for r in flags.itertuples()
            }

        all_samples, flagged_mask, target_px, unmatched = [], [], [], []
        for year, fires in self.datapoints_per_fire.items():
            for fire_name, n_points in fires.items():
                for in_fire_index in range(n_points):
                    target_day = (in_fire_index + self.skip_initial_samples
                                  + self.n_leading_observations)
                    key = (str(fire_name), target_day)
                    info = self.flag_lookup.get(key)
                    if info is None and label_flags_csv is not None:
                        unmatched.append(key)
                    all_samples.append((year, fire_name, in_fire_index))
                    flagged_mask.append(info[0] if info else False)
                    target_px.append(info[1] if info else -1)
        if unmatched:
            raise ValueError(f"Missing flag rows for {len(unmatched)} eligible targets; "
                             f"first identities: {unmatched[:3]}. Check fire IDs and day indexing.")

        flagged_mask = np.asarray(flagged_mask, dtype=bool)
        target_px = np.asarray(target_px, dtype=np.int64)
        n_total, n_flagged = len(all_samples), int(flagged_mask.sum())
        keep = np.ones(n_total, dtype=bool)
        if self.label_filter == "flagged_only":
            keep = ~flagged_mask
        elif self.label_filter == "detection_only":
            keep = target_px > 0
        elif self.label_filter == "random_drop":
            dropped = np.random.default_rng(random_drop_seed).choice(
                n_total, size=n_flagged, replace=False)
            keep[dropped] = False
        self.kept_samples = [s for s, retained in zip(all_samples, keep) if retained]
        self.length = len(self.kept_samples)
        print(f"[NoisyFireSpreadDataset] {self.label_filter}: {self.length}/{n_total} "
              f"samples retained; {n_flagged} flagged targets in eligible population.")

    def find_image_index_from_dataset_index(self, target_id):
        if target_id < 0:
            target_id += self.length
        if target_id < 0 or target_id >= self.length:
            raise IndexError(f"Dataset index {target_id} outside {self.length} retained samples.")
        return self.kept_samples[target_id]

    def __len__(self):
        return self.length
