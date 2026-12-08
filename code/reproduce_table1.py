r"""
reproduce_table1.py

Reproduces the audit counts, continuity summaries, and T1 reason counts from
the released daily and event CSVs. No WSTS imagery or checkpoints required.
The stored channel count and pixel prevalence are not reconstructed from
these two tables; threshold sensitivity is documented in its separate CSV.
This reads existing tier assignments; it does not regenerate them.

Run from any directory:
    python reproduce_table1.py [--data-dir PATH]
"""
import argparse
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args(argv)
    d = pd.read_csv(args.data_dir / "wsts_label_flags.csv")
    t = pd.read_csv(args.data_dir / "gap_events_tiered.csv")
    if d.duplicated(["fire_id", "day_index"]).any():
        raise ValueError("Duplicate fire-day identities in released flags.")

    print("=== Dataset ===")
    print("Fire events:", d.fire_id.nunique())
    print("Fire-days:", len(d))

    print("\n=== Empty maps and interior gaps ===")
    empty = (d.fire_pixels == 0).sum()
    print(f"Empty fire-days: {empty} ({100*empty/len(d):.1f}%)")

    g = d[d.day_type == "interior_gap"]
    active = d[d.day_type.isin(["interior_gap", "detection"])]
    print(f"Interior-gap fire-days: {len(g)} / {len(active)} "
          f"({100*len(g)/len(active):.1f}%)")
    print(f"Interior-gap events: {len(t)}")
    print(f"  median / max length (days): {int(t.gap_len.median())} / "
          f"{int(t.gap_len.max())}")

    print("\n=== Attribution and flags ===")
    vc = t.tier.value_counts()
    for k in ["T1_noise_high", "T2_ambiguous", "T3_maybe_paused"]:
        n = int(vc.get(k, 0))
        print(f"  {k} (events): {n} ({100*n/len(t):.1f}%)")

    fd_vc = g.tier.value_counts()
    for k in ["T1_noise_high", "T2_ambiguous", "T3_maybe_paused"]:
        n = int(fd_vc.get(k, 0))
        print(f"  {k} (fire-days): {n}")

    t1 = t[t.tier == "T1_noise_high"]
    print(f"\n  T1 events: {len(t1)}")
    print("  T1 disjunction condition counts (a T1 event may cite several):")
    print("    burn-through:          ",
          int(t1.tier_reason.str.contains("burned through").sum()))
    print("    companion detection:   ",
          int(t1.tier_reason.str.contains("detected fire").sum()))
    print("    companion cloud flag:  ",
          int(t1.tier_reason.str.contains("cloud fraction").sum()))
    print("    established brevity:   ",
          int(t1.tier_reason.str.contains("vanished for only").sum()))

    nvnp = int(t1.tier_reason.str.contains("detected fire").sum())
    print(f"\n  Companion-sensor detection rate: {nvnp}/{len(t1)} "
          f"= {100*nvnp/len(t1):.1f}% of T1 events")

    bool_flags = g.exclude_from_loss.astype(str).str.lower().map({"true": True, "false": False})
    if bool_flags.isna().any():
        raise ValueError("Invalid exclude_from_loss values.")
    released = int(bool_flags.sum())
    print(f"\nFlagged empty fire-days (released): {released} "
          f"({100*released/len(d):.2f}% of all fire-days)")
    t1t2 = int(g.tier.isin(["T1_noise_high", "T2_ambiguous"]).sum())
    if released != t1t2:
        raise ValueError("Flag count differs from the released T1 + T2 count.")
    print(f"  (= T1 + T2 fire-days: {t1t2})")

    print("\n=== Continuity ===")
    print(f"  burned through (post >= pre): {100*t.post_ge_pre.mean():.1f}%")
    print(f"  post > 1.5x pre: "
          f"{100*(t.size_ratio_post_over_pre > 1.5).mean():.1f}%")

    print("\n=== Median smaller-flank size ===")
    flank_min = t[["pre_gap_fire_pixels", "post_gap_fire_pixels"]].min(axis=1)
    print(f"  median of min(pre, post): {flank_min.median():.1f} px")

    print("\n=== Fires with >=1 interior gap / burned-through gaps ===")
    print(f"  fires with interior gap: {g.fire_id.nunique()}")
    print(f"  burned-through gap events: {int(t.post_ge_pre.sum())}")


if __name__ == "__main__":
    main()
