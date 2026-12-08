"""
Historical mono-temporal gap-adjacent analysis — fire-clustered intervals
=========================================================================
Stratifies observed-target test samples by whether the INPUT day was a
normal detection or a flagged empty fire-day (per the released reliability
flags), and reports mean probability on observed burning pixels,
recall at strict p > 0.5, and approximate sampled-negative AP per stratum.
The 95% bootstrap CIs are computed by
resampling whole FIRES (fire_id) with replacement and pooling each sampled
fire's records — the right unit, since fire-days from the same fire are
correlated, not independent. This is the stratified evaluation protocol
described in the paper's Methods. They condition on a fixed trained fit and
do not measure variation across training seeds. Only evaluated target crops
with observed positive pixels enter this historical diagnostic.

SCOPE: this is the legacy single-day SMP U-Net evaluator, not the added
U-TAE pipeline or the corrected four-year exact-AP protocol scorer. Its
default one-day eligibility differs from the added five-day common cohort.
The camera-ready notebook and supplied output tables document those results.
Sampled-negative AP is approximate even with inverse-probability weights;
use --negative-rate 1 for exact AP (potentially much more memory/runtime).
The release fixes sampling edge cases and weights but does not replace any
historical saved numbers with a new evaluation.

REQUIREMENTS TO RUN:
  - The WildfireSpreadTS HDF5 imagery (Gerard et al., 2023), NOT included in
    this release due to size and licensing — obtain separately from the
    original benchmark.
  - Trained model checkpoints, NOT included in this release (each ~165 MB,
    exceeds supplementary size constraints). Train your own following the
    paper's Implementation section (mono-temporal U-Net / ResNet-18 encoder,
    Dice loss, benchmark preprocessing unchanged). Exact historical training
    provenance is incomplete; a new fit is not the original fitted model.
  - The label flags CSV released alongside this script
    (data/wsts_label_flags.csv).
  - This repository's dataloader module (code/NoisyFireSpreadDataset.py) and
    the benchmark's model definitions on the Python path.

Run with explicit paths (use --help for all options):
    python wsts_gap_adjacent_analysis.py --benchmark-src SRC --data-dir HDF5 \
        --checkpoint baseline=BASELINE.ckpt --output-dir NEW_OUTPUT_FOLDER
"""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

# ----------------------------------------------------------------------------
# Defaults retain the legacy single-day diagnostic population.
# ----------------------------------------------------------------------------
FLAGS_CSV = Path(__file__).resolve().parent.parent / "data" / "wsts_label_flags.csv"
N_LEADING = 1

STRATUM_LABELS = {
    "after_detection": "After-observed",
    "after_flagged": "After-flagged",
    "after_blank_other": "After-blank (other)",
}
MODEL_LABELS = {
    "baseline": "Baseline (seed 0)",
    "cleanTrain": "Exclude-flagged",
    "randomDrop": "Random-drop (control)",
    "baseline_s1": "Baseline (seed 1)",
}

def build_dataset(args):
    from NoisyFireSpreadDataset import NoisyFireSpreadDataset
    return NoisyFireSpreadDataset(
        data_dir=str(args.data_dir), included_fire_years=[args.test_year],
        n_leading_observations=N_LEADING,
        n_leading_observations_test_adjustment=args.test_adjustment,
        crop_side_length=128, load_from_hdf5=True, is_train=False,
        remove_duplicate_features=False, features_to_keep=None,
        return_doy=False, stats_years=args.stats_years,
        label_flags_csv=args.flags_csv, label_filter='standard')


def load_flag_table(path):
    from NoisyFireSpreadDataset import read_label_flags
    flags = read_label_flags(path)
    return {(str(r.fire_id), int(r.day_index)):
            (bool(r.exclude_from_loss), int(r.fire_pixels))
            for r in flags.itertuples()}


def stratum_for(fire, target_day, lut):
    info_in = lut.get((fire, target_day - N_LEADING))
    if info_in is None:
        raise ValueError(f"Missing input-day flag row: {(fire, target_day - N_LEADING)}")
    excl, px = info_in
    if px > 0:
        return "after_detection"
    return "after_flagged" if excl else "after_blank_other"


def evaluate_model(name, ckpt_path, ds, lut, device, negative_rate, seed):
    """Return list of per-sample records (dicts) for bootstrapping."""
    import torch
    from tqdm import tqdm
    from models import SMPModel
    model = SMPModel.load_from_checkpoint(ckpt_path, map_location=device)
    model.eval().to(device)
    rng = np.random.default_rng(seed)
    records = []

    for idx in tqdm(range(len(ds)), desc=f"eval {name}"):
        year, fire, in_fire_idx = ds.kept_samples[idx]
        target_day = in_fire_idx + ds.skip_initial_samples + N_LEADING
        info_t = lut.get((str(fire), target_day))
        if info_t is None:
            raise ValueError(f"Missing target flag row: {(str(fire), target_day)}")
        if info_t[1] == 0:
            continue
        s = stratum_for(str(fire), target_day, lut)
        if s is None:
            continue

        x, y = ds[idx]
        batch = (x.unsqueeze(0).to(device), y.unsqueeze(0).to(device))
        with torch.inference_mode():
            y_hat, y_gt = model.get_pred_and_gt(batch)
            p = torch.sigmoid(y_hat).float().flatten().cpu().numpy()
        t = y_gt.long().flatten().cpu().numpy()
        if not np.isfinite(p).all() or not np.isin(t, [0, 1]).all():
            raise ValueError("Predictions must be finite and target labels binary.")

        pos = t == 1
        n_pos = int(pos.sum())
        if n_pos == 0:
            continue
        neg_idx = np.where(~pos)[0]
        k = min(len(neg_idx), max(1, int(len(neg_idx) * negative_rate)))
        neg_sel = rng.choice(neg_idx, size=k, replace=False)

        records.append(dict(
            model=name, stratum=s,
            fire_id=str(fire),
            day_index=int(target_day),
            n_pos=n_pos,
            sum_p_fire=float(p[pos].sum()),
            hits05=int((p[pos] > 0.5).sum()),
            ap_scores=np.concatenate([p[pos], p[neg_sel]]).astype(np.float32),
            ap_labels=np.concatenate(
                [np.ones(n_pos, np.int8), np.zeros(k, np.int8)]),
            ap_weights=np.concatenate(
                [np.ones(n_pos, np.float32),
                 np.full(k, len(neg_idx) / k if k else 0.0, np.float64)]),
        ))
    return records


def pooled_metrics(recs, indices):
    """Compute (mean_p_fire, recall05, AP_w) pooling the given record indices."""
    indices = list(indices)
    n_pos = sum(recs[i]["n_pos"] for i in indices)
    if n_pos == 0:
        return np.nan, np.nan, np.nan
    mpf = sum(recs[i]["sum_p_fire"] for i in indices) / n_pos
    rec = sum(recs[i]["hits05"] for i in indices) / n_pos
    scores = np.concatenate([recs[i]["ap_scores"] for i in indices])
    labels = np.concatenate([recs[i]["ap_labels"] for i in indices])
    weights = np.concatenate([recs[i]["ap_weights"] for i in indices])
    ap = average_precision_score(labels, scores, sample_weight=weights)
    return mpf, rec, ap


def bootstrap(recs, n_boot, rng):
    """Percentile 95% CIs by resampling whole fires (fire_id) with
    replacement, then pooling each sampled fire's records. Clustering
    at the fire level, rather than the fire-day level, accounts for
    correlation between fire-days from the same fire."""
    if not recs or n_boot < 1:
        raise ValueError("Bootstrap requires records and at least one resample.")
    fire_ids = sorted({r["fire_id"] for r in recs})
    by_fire = {fid: [] for fid in fire_ids}
    for i, r in enumerate(recs):
        by_fire[r["fire_id"]].append(i)
    n_fires = len(fire_ids)

    point = pooled_metrics(recs, list(range(len(recs))))
    boots = np.empty((n_boot, 3))
    for b in range(n_boot):
        sampled_fires = rng.choice(fire_ids, size=n_fires, replace=True)
        idx = [i for fid in sampled_fires for i in by_fire[fid]]
        boots[b] = pooled_metrics(recs, idx)
    lo = np.nanpercentile(boots, 2.5, axis=0)
    hi = np.nanpercentile(boots, 97.5, axis=0)
    return point, lo, hi


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-src", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--flags-csv", type=Path, default=FLAGS_CSV)
    parser.add_argument("--checkpoint", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--test-year", type=int, default=2021)
    parser.add_argument("--stats-years", type=int, nargs="+", default=[2018, 2019])
    parser.add_argument("--test-adjustment", type=int, default=1)
    parser.add_argument("--negative-rate", type=float, default=0.02)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if not 0 < args.negative_rate <= 1 or args.n_boot < 1 or args.test_adjustment < 1:
        parser.error("Require 0 < negative-rate <= 1, n-boot >= 1, test-adjustment >= 1.")
    checkpoints = {}
    for item in args.checkpoint:
        name, separator, path = item.partition("=")
        if not separator or not name or name in checkpoints or not Path(path).is_file():
            parser.error(f"Checkpoint must have a unique name and existing path: {item}")
        checkpoints[name] = path
    if not (args.benchmark_src / "dataloader" / "FireSpreadDataset.py").is_file():
        parser.error("benchmark-src must contain dataloader/FireSpreadDataset.py")
    if not args.data_dir.is_dir() or not args.flags_csv.is_file():
        parser.error("Data directory and flags CSV must exist.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Use a new or empty output folder to preserve existing results.")
    sys.path.insert(0, str(args.benchmark_src.resolve()))
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Historical mono diagnostic: target index >= {args.test_adjustment}; "
          f"negative sampling rate {args.negative_rate}.")
    ds = build_dataset(args)
    lut = load_flag_table(args.flags_csv)
    rng = np.random.default_rng(args.seed)

    all_records = []
    for name, path in checkpoints.items():
        model_records = evaluate_model(name, path, ds, lut, device, args.negative_rate, args.seed)
        if not model_records:
            raise ValueError(f"No observed-positive target crops evaluated for {name}.")
        all_records += model_records

    order = ["after_detection", "after_flagged", "after_blank_other"]
    rows = []
    for model_name in dict.fromkeys(r["model"] for r in all_records):
        for s in order:
            recs = [r for r in all_records
                    if r["model"] == model_name and r["stratum"] == s]
            if not recs:
                continue
            (mpf, rec, ap), lo, hi = bootstrap(recs, args.n_boot, rng)
            rows.append(dict(
                model=model_name, stratum=s,
                n_samples=len(recs),
                n_fires=len({r["fire_id"] for r in recs}),
                fire_pixels=sum(r["n_pos"] for r in recs),
                mean_p_fire=mpf, mean_p_fire_lo=lo[0], mean_p_fire_hi=hi[0],
                recall_at_05=rec, recall_lo=lo[1], recall_hi=hi[1],
                AP_w=ap, AP_w_lo=lo[2], AP_w_hi=hi[2]))

    df = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_dir / "gap_adjacent_analysis.csv", index=False)
    record_columns = ["model", "stratum", "fire_id", "day_index", "n_pos", "sum_p_fire", "hits05"]
    pd.DataFrame(all_records)[record_columns].to_csv(args.output_dir / "sample_records.csv", index=False)
    metadata = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    metadata.update(scope="legacy_single_day_SMP", bootstrap_unit="fire_event",
                    threshold="p > 0.5", AP_exact=(args.negative_rate == 1),
                    targets="original positive maps with positive evaluated crops")
    (args.output_dir / "analysis_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    pd.set_option("display.width", 200)
    print("\n========== Gap-adjacent stratified evaluation (95% bootstrap CIs, "
          f"{args.n_boot} resamples over fire events) ==========")
    for r in rows:
        print(f"{r['model']:>12} | {r['stratum']:<18} n={r['n_samples']:<5} "
              f"fire_px={r['fire_pixels']:<7} "
              f"mean_p_fire={r['mean_p_fire']:.4f} "
              f"[{r['mean_p_fire_lo']:.4f},{r['mean_p_fire_hi']:.4f}]  "
              f"recall@.5={r['recall_at_05']:.4f} "
              f"[{r['recall_lo']:.4f},{r['recall_hi']:.4f}]  "
              f"AP_w={r['AP_w']:.4f} [{r['AP_w_lo']:.4f},{r['AP_w_hi']:.4f}]")

    print("\nHedging/blindness signal (after_flagged vs after_detection), "
          "with CIs:")
    dfi = df.set_index(["model", "stratum"])
    for m in df.model.unique():
        try:
            det = dfi.loc[(m, "after_detection")]
            flg = dfi.loc[(m, "after_flagged")]
            print(f"  {m:<12} mean_p_fire {det.mean_p_fire:.3f} "
                  f"[{det.mean_p_fire_lo:.3f},{det.mean_p_fire_hi:.3f}] -> "
                  f"{flg.mean_p_fire:.3f} "
                  f"[{flg.mean_p_fire_lo:.3f},{flg.mean_p_fire_hi:.3f}]")
        except KeyError:
            pass

        # figure with error bars
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    metrics = [("mean_p_fire", "mean_p_fire_lo", "mean_p_fire_hi",
                "Mean probability on observed burning pixels"),
               ("recall_at_05", "recall_lo", "recall_hi",
                "Recall at p > 0.5 on observed burning pixels"),
               ("AP_w", "AP_w_lo", "AP_w_hi", "AP (sampled negatives unless rate=1)")]
    models = list(df.model.unique())
    width = 0.8 / max(len(models), 1)
    xs = np.arange(len(order))
    tick_labels = [STRATUM_LABELS.get(s, s) for s in order]
    for ax, (val, lo, hi, title) in zip(axes, metrics):
        for j, m in enumerate(models):
            sub = df[df.model == m].set_index("stratum").reindex(order)
            v = sub[val].values
            err = np.vstack([v - sub[lo].values, sub[hi].values - v])
            ax.bar(xs + j * width, v, width=width,
                   label=MODEL_LABELS.get(m, m),
                   yerr=np.maximum(0, np.nan_to_num(err)), capsize=3)
        ax.set_xticks(xs + width * (len(models) - 1) / 2)
        ax.set_xticklabels(tick_labels, rotation=15)
        ax.set_title(title)
    axes[0].legend(title="Training condition")
    plt.tight_layout()
    fig.savefig(args.output_dir / "gap_adjacent_analysis.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved diagnostic outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
