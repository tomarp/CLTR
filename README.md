# CLTR: Chrono-Light Thermal Response

CLTR is a laboratory study of how light level and time of day change thermal physiology, perception and fan use during
warm exposure. This repository holds the analysis framework and the source of the public website.

![CLTR](./docs/assets/logos/cltr.png)

| | |
|---|---|
| Website and atlas | https://tomarp.github.io/CLTR/ |
| Dataset | https://doi.org/10.5281/zenodo.18270221 (public record, restricted files) |
| First publication | Elkounni, Vellei, Le Dréau, Schweiker and Inard (2025). *Scientific Reports*. https://doi.org/10.1038/s41598-025-22542-w |

## Study

- 20 healthy adults, four sessions each: 80 sessions
- 2 × 2 repeated-measures design: bright or dim light, morning or midday
- about 185 minutes per session at about 30 °C: acclimation, then repeated blocks of fan at constant speed, skin
  rewarming, fan under the participant's control and steady state
- indoor and outdoor climate, fan use, questionnaires, Empatica wristband and BIOPAC recordings

## Repository layout

```text
docs/                      website (GitHub Pages), with the published atlas in docs/atlas/
framework/cltr_framework/  validation, preprocessing, analysis and reports
framework/docs/            notes on the state of the framework
scripts/publish_atlas.py   copies generated reports into docs/atlas/
```

The dataset and the generated results are kept outside the repository.

## Run the framework

Python 3.11 or later:

```bash
cd framework
pip install -e .
python -m cltr_framework run-all --dataset-root <CLTR dataset folder> --outdir <results folder>
```

The stages can also run one by one (`validate`, `preprocess`, `analyze`, `report`). `--report-scope cohort` limits the
reports to the cohort pages, and `--reuse-existing` reuses finished steps.

Publish the reports in the website:

```bash
python scripts/publish_atlas.py --results-dir <results folder> --docs-atlas-dir docs/atlas
```

Add `--cohort-only` to replace only the cohort pages and leave the session pages as they are.

## Before you use the data

In the Zenodo version 10.5281/zenodo.18270221, 397 session-minutes have two rows in `env/indoor_climate.csv`,
`master_files/fan_behavior_timeseries.csv` and `master_files/skin_temperature_timeseries.csv`. Reduce them to one row per
`Session ID` and `minute index` before you merge tables.

## Reading the atlas

- The atlas is exploratory. It describes the recordings and shows which contrasts deserve a targeted analysis. The
  results of the study are those of the publications.
- Contrasts between conditions compare 20 participants at most, one value per participant, condition and phase, with
  Benjamini-Hochberg correction over all contrasts.
- The predictive benchmarks use 80 sessions of 20 participants. The reported best model is the best of many, so its
  accuracy is optimistic.

**Correction of 31 December 2026.** Earlier versions of chapter 5 counted each participant up to nine times, because the
repeated blocks of a session were paired with each other. With one value per participant, 13 contrasts remain
significant instead of 197: ten for indoor air temperature and three for chest temperature. The decision register no
longer derives control advice from breakpoints that the data do not support. The cohort pages were regenerated with
Python 3.15, pandas 3.1, SciPy 1.18, statsmodels 0.15 and scikit-learn 1.10; the session pages are unchanged.

## Contact

Puneet Tomar, through the issues of this repository.
