# Research Protocol — Faculty Review Version

## Objective
Evaluate whether lagged daily admissions and discharges add predictive value to occupancy-history-only models for 1-, 3- and 7-day-ahead daily midnight inpatient census forecasts.

## Primary estimand
For forecast origin t, predict the number of synthetic inpatient stays active at midnight on t+h, h in {1,3,7}.

## Hypotheses
H1: Event-augmented features reduce MAE relative to occupancy-only features on a chronological held-out period.
H2: Performance differs by forecast horizon.
H3: Event augmentation may improve detection of high-census days, defined using a training-only 90th percentile threshold.

## Data
Bundled data are synthetic. Optional external data source: HLT005 sample on Hugging Face, also synthetic and licensed CC BY-NC 4.0. Not a substitute for real-world validation.

## Design
Retrospective time-series forecasting benchmark; direct multi-horizon supervised learning; chronological 70/15/15 partitions. Fixed model configurations for initial prototype. Models: persistence, Random Forest, HistGradientBoosting.

## Outcomes
MAE (beds), RMSE (beds), WAPE (%), and high-census recall. Add interval coverage and calibration only after implementing a probabilistic method.

## Leakage safeguards
All lags and rolling windows are shifted to use observations available by the forecast origin. Future realized admission/discharge counts are not predictors. Threshold for high occupancy is computed on training only.

## Limitations
Synthetic process, no actual hospital, no staffed-bed denominator, no patient transfers, no denied admissions, no real-world validation, no external test site. These limitations preclude claims of clinical validity.

## Required before real-data work
Faculty approval; data-use permission; institutional ethics determination; approved compute/storage; data dictionary; exact inpatient cohort definition; handling of deaths, transfers, leave, missing discharge timestamps and administrative corrections; preregistered evaluation plan.
