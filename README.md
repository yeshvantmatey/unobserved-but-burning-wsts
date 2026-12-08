# Unobserved but Burning: How Missing Satellite Labels Blind Wildfire-Spread Models

[![Venue](https://img.shields.io/badge/WACV%202027-Accepted%20(Datasets%20Track)-b8431d)](https://doi.org/10.5281/zenodo.23876108)
[![Zenodo](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.23876108-2b5d4e)](https://doi.org/10.5281/zenodo.23876108)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](LICENSE.txt)

Official code, per-day reliability annotations, evaluation protocols, and reproduction materials for **Unobserved but Burning: How Missing Satellite Labels Blind Wildfire-Spread Models** (*IEEE/CVF WACV 2027, Datasets Track*) by **Yeshvant Matey**, **Raymond de Callafon**, and **Ilkay Altintas** (UC San Diego).

> **Zenodo Archive (v1.0.0):** [https://doi.org/10.5281/zenodo.23876108](https://doi.org/10.5281/zenodo.23876108)  
> **Original WildfireSpreadTS Imagery:** [https://doi.org/10.5281/zenodo.8006177](https://doi.org/10.5281/zenodo.8006177)

## Visual Summary

![Interior satellite gap example](figures/fig3_interior_gap_filmstrip.png)
*Representative interior satellite gap (`Fire_25410483`): active fire grows from 326 px (day 0) to 491 px (day 1), drops to 0 px on day 2 (red box), and reappears expanded at 874 px on day 3.*

| Attribution & Reliability Tiers (88.6% High-Confidence T1) | Post-Gap Blindness Collapse (0.63 → 0.01) |
|---|---|
| ![Attribution evidence](figures/fig2_attribution_tiers.png) | ![Post-gap blindness](figures/fig4_post_gap_blindness_fold0.png) |

## Quick Verification (CPU Only, < 1 s)

```bash
python code/reproduce_table1.py
python code/reproduce_table2.py
```

## Citation

```bibtex
@inproceedings{matey2027unobserved,
  title     = {Unobserved but Burning: How Missing Satellite Labels Blind Wildfire-Spread Models},
  author    = {Matey, Yeshvant and de Callafon, Raymond and Altintas, Ilkay},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV), Datasets Track},
  year      = {2027},
  note      = {Accepted; Reliability annotations: https://doi.org/10.5281/zenodo.23876108}
}
```

---

## Detailed Release Documentation

This package accompanies **Unobserved but Burning: How Missing Satellite Labels Blind Wildfire-Spread Models**, WACV 2027. It updates the original supplementary package with the completed four-year evaluation, the single five-day U-TAE comparison, and the active-span matched-removal analysis.

This is an annotation and analysis layer on WildfireSpreadTS (WSTS; Gerard et al., 2023). The existing daily reliability flags and gap assignments are preserved. The package does not redistribute the underlying satellite imagery, model checkpoints, or full prediction caches. Obtain WSTS imagery and its benchmark source separately if reproducing model execution.

**Release status (2026-11-01):** final supplementary package prepared for submission. The reliability annotations, supporting evidence, and evaluation protocol are publicly available on Zenodo, version 1.0.0: [10.5281/zenodo.23876108](https://doi.org/10.5281/zenodo.23876108). The original WSTS imagery is available separately at [10.5281/zenodo.8006177](https://doi.org/10.5281/zenodo.8006177). This supplement contains additional paper results and evaluation implementations. Its PDF and ZIP are prepared separately; their public upload has not been verified.

## Authors and acknowledgment

- **Yeshvant Matey** — Department of Mechanical and Aerospace Engineering, University of California San Diego; ymatey@ucsd.edu.
- **Raymond de Callafon** — Department of Mechanical and Aerospace Engineering, University of California San Diego; callafon@ucsd.edu.
- **Ilkay Altintas** — San Diego Supercomputer Center, University of California San Diego; ialtintas@ucsd.edu.

Postal address: 9500 Gilman Drive, La Jolla, CA 92093, USA.

This work was supported by Google.org research funding to the Societal Computing and Innovation Lab at UC San Diego.

## Start here: reproduce the supplementary tables

Open `code/reproduce_camera_ready_results.ipynb` in Jupyter and run its cells in order. It needs only the supplied CSVs and a CPU. It does not train models, perform inference, change flags, download data, or run a new experiment. Explanations, calculations, checks, and displayed results are together in the notebook.

From the extracted package root, a minimal environment and interactive launch are:

```sh
python -m pip install numpy pandas scipy ipython nbformat jupyterlab nbconvert ipykernel
python -m jupyter lab code/reproduce_camera_ready_results.ipynb
```

For a noninteractive execution that retains a separate executed copy:

```sh
python -m jupyter nbconvert --to notebook --execute code/reproduce_camera_ready_results.ipynb --output reproduce_camera_ready_results.executed.ipynb --output-dir audit --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=120
```

Select a Python kernel containing the listed packages. The recorded CSV calculations took about 0.31 seconds in the release audit, excluding process/kernel startup. Allow a few seconds to a minute for local notebook startup and display; runtime depends on the environment.

`WRITE_DERIVED=True` regenerates only `data/derived/`, `latex/tables/`, and `audit/notebook_checks.json`. Set it to `False` for an inspection-only run. The author-only FINALIZE_SUPPLEMENT and COMPILE_SUPPLEMENT controls default to false. They update metadata and build the PDF only when explicitly enabled. Source CSV checksums are checked before and after execution. The notebook reproduces counts, weather tests, descriptive summaries, fixed-threshold metrics, positive-pixel means, and the displayed tables. **AP values and bootstrap interval endpoints are read from the completed reports.** Recomputing exact AP from predictions requires the omitted prediction caches; rerunning training is not required for this package's CSV audit.

Two additional short CSV checks can be run from the package root:

```sh
python code/reproduce_table1.py
python code/reproduce_table2.py
```

Both accept `--data-dir PATH` to select another copy of the released data. See `requirements-summary.txt` for dependency scope and tested versions.

## Package contents

| Location | Contents |
|---|---|
| Supplementary PDF and `latex/` | Updated supplementary document, editable LaTeX source, style, and table fragments. |
| `code/reproduce_camera_ready_results.ipynb` | Executed CSV-only audit and table reproduction. |
| `code/*.py` | Five maintained historical reproduction/filtering tools, described below. |
| `data/` | Original annotations/evidence and preserved historical result CSVs. |
| `data/historical/` | Corrected historical evaluation, eligibility manifest, per-fire aggregates, and fire-clustered interval evidence. |
| `data/temporal/` | Completed added-year and U-TAE reports, common target manifest, per-fire sufficient statistics, and run register. |
| `data/matched_removal/` | Candidate/support counts, removal memberships, balance summaries, and saved paired/control results. |
| `data/derived/` | Tables assembled by the reproduction notebook. These can be regenerated. |
| `protocols/` | Recorded evaluation, control, and training configurations, with historical source information. |
| `reference_notebooks/` | Execution-disabled copies of the completed experiment notebooks. |
| `audit/` | Source manifest, notebook checks, and code audit notes. |
| `release_metadata.json` | Final author/contact/funding metadata and the published dataset DOI. |

### Primary annotations and evidence

- `wsts_label_flags.csv`: one row per fire-day, with `fire_id`, `year`, `day_index`, `day_type`, `fire_pixels`, `tier`, and `exclude_from_loss`. The 13,607 rows cover 607 events. The Boolean flag identifies 1,732 T1/T2 empty days; it is an inferred reliability judgment, not independently verified daily fire truth.
- `gap_events_tiered.csv`: one row per interior-gap event. Gap length, surrounding fire sizes, evidence, and `tier_reason` explain the existing assignment. It contains 804 events: 712 T1, 82 T2, and 10 T3. Every day in a gap receives its event's tier; T3 days remain unflagged.
- `fire_day_weather.csv` and `gap_events_weather.csv`: per-day and per-gap weather evidence. Fire-level paired tests use each fire's **median**, not mean, within each group.
- `vnp14a1_gap_days.csv`: companion-product detections and cloud evidence. Bounding-box cloud support does not establish that the burning pixels were cloud-covered.
- `mtbs_coverage.csv`: cumulative footprint comparison against MTBS. This is a spatial plausibility check, not validation of activity on a missing day. Nonempty mapped burn area and positive active-fire overlap are different counts.
- `fire_locations.csv`: spatial reference information for fire events.
- `threshold_sensitivity.csv`: saved one-at-a-time threshold settings. The historical joint-extreme T1 range is documented separately in the supplementary text; this CSV does not contain that full joint sweep.
- `gap_spatial_profile.csv`: gap-flank spatial overlap. `containment` means intersection area divided by **pre-gap** fire area; the earlier supplement incorrectly described the smaller footprint as its denominator.

`results_runs.csv` and the two top-level `gap_adjacent_analysis*.csv` files are preserved historical exports. They are not the corrected four-year table by themselves. Use the source-specific files below and the assembled `data/derived/` tables for the camera-ready version.

## Which results come from which files?

| Result | Authoritative saved inputs | Reproduced view |
|---|---|---|
| Audit counts, evidence reasons, weather and spatial summaries | Top-level annotation/evidence CSVs | `tier_counts`, `tier_reason_patterns`, `weather_tests`, `spatial_summary` under `data/derived/`. |
| Three scoring protocols across four years; persistence comparison | `historical/scores.csv`, `temporal/scores.csv` | `data/derived/evaluation_all_years.csv`. |
| Original training comparison | `results_runs.csv` | `data/derived/original_training_comparison.csv`. |
| Seven single-day fits and one U-TAE fit | `historical/clustered_ci_candidates.csv`, `temporal/paper_input_response.csv`, `temporal/scores.csv` | `data/derived/stratified_all_fits.csv`. |
| U-TAE comparison and earlier-history groups | `temporal/scores.csv`, `temporal/per_fire.csv` | `data/derived/temporal_history_comparison.csv`. |
| Active-span equal-count removal | `matched_removal/eligibility.csv`, `subset_summary.csv`, `paired_results.csv`, and memberships | `data/derived/matched_removal_unet.csv`. |

The `protocols/` files record the completed configurations. Reference notebooks retain the implementation and original local paths for provenance; some historical metadata paths refer to the authors' environment, not files included in this package. `audit/source_manifest.json` records where the copied source artifacts came from and their hashes.

## Protocol and cohort definitions

- **Standard:** score every eligible test target.
- **Flagged-only:** remove samples whose target is a flagged empty fire-day. Unflagged empty targets remain.
- **Detection-day** (`detection_only` in code): remove every empty target, whether flagged or not.

All three comparisons keep predictions fixed. Input maps are not filtered or reconstructed. Removing empty targets leaves the positive target pixels, and therefore pooled recall at a fixed threshold, unchanged. It can increase AP by shrinking the negative pool; an increase alone does not validate the flags. The corrected flagged-only AP gains are 0.67–1.36% relative across the four test years. The earlier 1.8–13.3% description concerns removing all empty targets.

Four splits are used: fold 0 trains on 2018/2019, validates on 2020, tests on 2021; fold 7 trains on 2019/2020, validates on 2021, tests on 2018; fold 4 trains on 2018/2021, validates on 2019, tests on 2020; fold 10 trains on 2020/2021, validates on 2018, tests on 2019. Folds 0 and 7 share training year 2019 and are not wholly disjoint splits.

Historical aggregate evaluation starts at target index 5; historical stratified evaluation starts at index 1. Added experiments use the documented common five-day-eligible dates and crops. Preserve those distinctions when reproducing tables. Historical and added training schedules are also different; all four years are not identically trained replications.

The added fits are single-day U-Net on folds 4 and 10 and five-day U-TAE on fold 4, each with seed 0 and 10,000 optimizer updates. The selected checkpoint minimizes validation loss. U-TAE removes only its terminal ReLU, keeps its final batch normalization, and applies sigmoid to obtain probabilities. Architecture, loss, batching, and eligibility differences prevent interpreting the comparison as a pure effect of history length. The original folds retain their historical fits; their full training provenance was not recovered.

For input-response groups, original daily maps define whether a sample follows an observed or flagged day; metrics use the evaluated pixels. In the 2020 five-day comparison, the original-map-positive group has **198 samples / 116 fires**. The additional diagnostic keeps only positive target crops: **192 samples / 115 fires**. Six originally positive maps have no positive pixels left in the evaluated crop. Their exclusion leaves the mean on positive pixels unchanged, but can change AP and precision because those also depend on negative pixels.

On the 192 matched positive crops, U-TAE recall is 43.3%, precision 0.66%, and AP 0.0237; U-Net recall is 0%. These are results against recorded labels, not a demonstration that the missing fire state has been accurately reconstructed. Earlier-history groups are defined inside the evaluated crop, and their sets of fires can overlap. Bootstrap intervals resample whole fire events for a fixed model; they do not quantify seed variability.

The matched-removal sensitivity is restricted to the active span of the original 2018 and 2021 test fires. Only one fire per year supports within-fire matching. Cross-fire results use saved subsets and are descriptive sensitivity results, not population confidence intervals. Equal removed sample counts across different fires do not imply equal removed pixel counts. The small, mixed contrasts do not establish a general AP improvement specific to flagged targets.

## Historical Python tools

These tools supplement the CSV notebook. They do not implement the new U-TAE training pipeline, and they should not be used to silently replace the saved camera-ready results.

| Script | Scope |
|---|---|
| `NoisyFireSpreadDataset.py` | Benchmark dataset wrapper that changes target membership only. `standard`/`none`, `flagged_only`/`exclude_flagged`, and `detection_only`/`detection_day` are explicit aliases. `random_drop` is a training-only count-matched control. Requires the upstream benchmark; includes no reconstruction overlay. |
| `reproduce_table1.py` | Counts, continuity summaries, and T1 reason counts from the released daily/event CSVs. It does not independently recover the channel count, pixel prevalence, or joint-extreme threshold sweep. |
| `reproduce_table2.py` | One-sided weather tests and the historical burned-through sensitivity check. The latter is not a confound-free or causal test. |
| `verify_empty_target_fraction.py` | Counts empty targets for an explicitly chosen benchmark population. Requires WSTS imagery and inventories the dataset, but performs no inference. |
| `wsts_gap_adjacent_analysis.py` | Legacy single-day SMP U-Net inference and fire-clustered intervals. Requires imagery, benchmark source, and checkpoints. This is not a U-TAE or four-year exact-AP reproduction shortcut. |

To inspect options without launching model work:

```sh
python code/verify_empty_target_fraction.py --help
python code/wsts_gap_adjacent_analysis.py --help
```

For an explicitly requested reproduction with separately obtained resources, the CLI forms are:

```sh
python code/verify_empty_target_fraction.py --benchmark-src PATH_TO_WSTS_SRC --data-dir PATH_TO_HDF5 --folds 0 7 --test-adjustment 5
python code/wsts_gap_adjacent_analysis.py --benchmark-src PATH_TO_WSTS_SRC --data-dir PATH_TO_HDF5 --checkpoint baseline=PATH_TO_CHECKPOINT --output-dir NEW_OUTPUT_FOLDER --test-year 2021 --stats-years 2018 2019 --test-adjustment 1
```

The gap evaluator defaults to 2% negative-pixel sampling. Its `AP_w` is an **approximation**, even after correcting inverse-inclusion weights; it is not the exact ranked AP in the camera-ready score tables. `--negative-rate 1` uses all pixels but can require substantially more memory and time. The release fixes sampling edge cases without rerunning or overwriting historical outputs. Missing checkpoint paths or incomplete flag coverage cause an error rather than silent omissions.

## Reference notebooks and verification limits

The three files in `reference_notebooks/` preserve the completed evaluation reconciliation, matched-removal sensitivity, and temporal training/evaluation implementations. Their outputs are omitted, and their first code cell deliberately raises an error. **Leave that guard in place when reviewing this release.** These notebooks retain historical execution instructions and local paths; they are not portable Run All entry points. The release audit requires only `code/reproduce_camera_ready_results.ipynb` and does not authorize new model execution.

`audit/notebook_checks.json` records that 37 source CSVs were unchanged and all 60 added score rows passed independent threshold-metric reconstruction from per-fire sufficient statistics, with maximum absolute discrepancy about 2.22e-16. The source annotations were not reassigned. AP was not recomputed from prediction arrays in this package audit. Stored confidence bounds were assembled from completed reports rather than regenerated as new experiments.

`audit/code_checks.md` records the separate script checks, import verification, and synthetic tests. A successful CSV audit confirms internal consistency of supplied artifacts; it does not supply missing daily ground truth or establish generalization beyond the reported years, architectures, and seeds.

Original scientific outputs are preserved as evidence. Changes in this package concern documentation, corrected protocol interpretation, additional completed results, reproducible table assembly, and maintenance of the released support code. No new experiment was run while preparing the package.

## Editable PDF source and license

The final PDF has 8 pages. Its editable source is latex/main.tex, with
tables generated by the notebook. Compile with a complete LaTeX installation
(for example, run pdflatex main.tex twice from latex/) or open the project in
a LaTeX editor. The official WACV style is retained.

The original package's CC-BY-4.0 designation is retained for the authors'
annotations and analysis material. See LICENSE.txt and
THIRD_PARTY_NOTICES.md; third-party code retains its original terms.
protocols/fit_checkpoint_summary.csv and the related JSON files distinguish
selected checkpoints, full training budgets, and final partial epochs.

## Citation correction, 2026-10-21

The supplementary source and PDF now cite VNP14A1 collection 002 (DOI 10.5067/VIIRS/VNP14A1.002), matching all 1,402 retained granule headers. Scientific data and results are unchanged. The ZIP had not been rebuilt at that stage; the November 1 submission archive supersedes it.

## Reference attribution update, 2026-10-22

The VNP14A1 V002 reference now credits Louis Giglio (2023). The U-TAE training-configuration paragraph cites the original Sainte Fare Garnot and Landrieu (ICCV 2021) paper. Chen et al. is recommended for the main-paper Introduction; no additional supplement prose was needed. The rebuilt PDF remains seven pages, all citations resolve, and all pages were visually checked. At that stage, all 59 data CSV/table files and the existing ZIP were unchanged. The November 1 submission archive includes these reference corrections.
