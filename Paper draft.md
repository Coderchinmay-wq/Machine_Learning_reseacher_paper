# Forecasting Hospital Bed Occupancy from Admission and Discharge Events: A Chronological Multi-Horizon Evaluation with Calibrated Uncertainty

> **DRAFT NOTICE:** All numbers/figures below were produced on a *synthetic* event log (4 years, ~86k stays) to validate the pipeline. Re-run `bed_forecast.py` on real data and replace Section 5 before submission. Methodology (Sec. 3-4) is final.

## Abstract
Hospital capacity planning requires forecasts of the number of occupied beds days ahead. We reconstruct midnight occupancy from admission and discharge timestamps and compare naive and seasonal baselines, SARIMA, exponential smoothing, a survival-based "flow" model, ridge regression and gradient boosting under strict rolling-origin evaluation at 1, 3, 7 and 14 days. We add ablations, Diebold-Mariano tests, rolling split-conformal prediction intervals and a capacity-exceedance analysis. [Real-data finding goes here.] On our synthetic benchmark, all non-naive models halve the error of baselines at 1-3 days but none significantly beats a seasonal naive forecast at 7-14 days, intervals under-cover at long horizons, and ML models under-predict during surges.

## 1. Introduction
Bed shortages cause ED boarding, cancelled electives and poorer outcomes. Forecasting occupancy supports staffing and surge planning. Occupancy is the integral of admissions minus discharges, so event logs offer structure that pure time-series methods ignore. Contributions: (i) a reproducible event-to-census pipeline with logical validation; (ii) a leakage-free chronological comparison of statistical, survival and ML models; (iii) uncertainty and peak-capacity evaluation, which prior work rarely reports.

## 2. Related Work
Early work applied ARIMA to bed occupancy (Farmer; Joy & Jones combined ARIMA with ANNs). Kutafina et al. (2019) used NARX recurrent networks for 60-day forecasts in medium-sized hospitals. A 2022 BMC study used K-means with SVR for weekly inpatient demand. A Bristol NHS study used multiple-seasonal ARIMA for 45-day occupancy reconstructed from admission/discharge dates (BMJ Open 2022). Work on critical-care availability showed routine admissions/discharge/occupancy counts suffice for interpretable ML (BMJ Health Care Inform 2024), and ML-based emergency-admission forecasts improved on conventional time series by up to 17% in a bed-assignment setting (Health Care Manag Sci 2023). Gap: few studies exploit the exact flow identity or patient survival, compare against seasonal baselines with significance tests, or evaluate calibration and capacity exceedance. See `literature_matrix.md`.

## 3. Data
**Source:** [REAL DATA: describe hospital, ethics approval, period]. Synthetic benchmark: 4 years, Poisson arrivals with weekly/annual seasonality, trend, three surge episodes, mixture log-normal LOS, 60% suppression of weekend discharges, afternoon discharge times.
**Reconstruction:** occ[d] = #{admit <= T_d < discharge}, T_d = midnight starting day d; adm[d], dis[d] count events in (T_{d-1}, T_d]. **Validation:** removed discharge<admit and duplicates; right-censored open stays; asserted occ[d]-occ[d-1]=adm[d]-dis[d] (max violation 0) and matched brute-force census on 25 random days (0 mismatches). Synthetic: mean LOS 5.28 d, median 3.85, P95 14.7; occupancy never below 200. 60-day warm-up excluded. EDA: Figs 1-3 (weekday/discharge-hour effects, ACF).

## 4. Methods
**Task:** at midnight of day t, forecast occ[t+h], h in {1,3,7,14}. Only information up to t is used.
**Baselines:** Naive (occ[t]); Seasonal naive (occ[t+h-7m], m=ceil(h/7); equals naive when h is a multiple of 7).
**Statistical:** SARIMA(2,1,1)(1,0,1)_7; ETS(A,Ad,A)_7. Parameters refit every 60 days, state re-filtered daily.
**Survival "flow" model:** with Kaplan-Meier LOS survival S (training data only, censoring handled), E[occ(t+h)] = sum over current inpatients S(age+h)/S(age) + sum_k lambda_{t+k} S(h-k+0.5), lambda = mean arrivals on the same weekday over the last 6 weeks.
**ML:** direct models predicting occ[t+h]-occ[t]: RidgeCV and HistGradientBoosting (300 iters, depth 3, lr 0.05). Features: occupancy differences (lags 1-14), admission and discharge lags 0-6 and 7/28-day means, target weekday and annual harmonics, flow forecast and flow-minus-occupancy. Refit every 30 days on origins whose targets were already observed (no leakage).
**Evaluation:** expanding window, last 365 days as test, every day an origin. MAE, RMSE, MASE (naive h-step training MAE), bias; Diebold-Mariano (Harvey-corrected, rectangular HAC lag h-1) vs seasonal naive.
**Uncertainty:** rolling split-conformal: signed residuals of the last 120 out-of-sample origins whose targets were known; 80%/95% intervals, coverage, width, interval score.
**Peak capacity:** C = 90th percentile of training occupancy (352.7 beds). Exceedance probability = share of calibration residuals pushing the forecast above C; AUROC, AP, precision/recall at p>=0.3, MAE and bias on days above C.
**Ablations:** GBM without admission, discharge, calendar, flow, or occupancy-lag groups.

## 5. Results (synthetic benchmark)
**5.1 Accuracy (test MAE, beds).**

| Model | h=1 | h=3 | h=7 | h=14 |
|---|---|---|---|---|
| Naive | 22.60 | 33.52 | 23.72 | 28.60 |
| Seasonal naive | 23.45 | 23.55 | 23.72 | 28.60 |
| SARIMA | 10.39 | 17.91 | 22.81 | 27.88 |
| ETS | 10.39 | 17.79 | 23.71 | 28.56 |
| Flow (survival) | 26.52 | 34.10 | 30.18 | 37.87 |
| Ridge | 10.12 | **16.53** | **21.36** | **25.69** |
| GBM | **9.93** | 17.54 | 22.66 | 26.53 |

At h=1 and 3, all SARIMA/ETS/Ridge/GBM models cut MAE by ~55% and ~30-50% relative to the best baseline (DM p<0.001). At h=7 and 14 improvements were modest (Ridge 10% and 10% lower MAE) and not significant vs seasonal naive (p=0.11, 0.48; GBM 0.58, 0.57; SARIMA 0.31, 0.63; ETS 0.48, 0.05 [h=7, h=14]). Fig 5.

**5.2 Flow model.** Overall bias was small (+1.1 beds at h=1) but MAE was worse than naive because the model assumes weekday-independent discharge hazard; errors reached +58 beds (Mondays) and -31/-37 beds (weekends). This motivates weekday-aware hazards and explains why ML models using calendar features do better.

**5.3 Ablations (GBM MAE).** Removing any single feature group changed MAE by <= ~1 bed, with no consistent direction across horizons (e.g. h=1: full 9.93, no calendar 10.33, no admissions 9.86). We therefore cannot claim that event-derived features improve accuracy on this benchmark. Fig 6. Multiple seeds/blocks should be added for real data.

**5.4 Uncertainty.** Conformal coverage was close to nominal at h=1 (80%: 0.79-0.80) but under-covered at h=14 (80%: 0.70-0.72; 95%: 0.83-0.88), because trend and surge-driven non-stationarity make recent residuals unrepresentative. Intervals for ML/stat models were ~60% narrower than for naive baselines at h=1 (80% width 31 vs 83). Fig 8.

**5.5 Peak capacity.** 24-25% of test days exceeded C (trend plus surges beyond training range). AUROC at h=1: 0.99 (GBM, SARIMA, ETS), vs 0.96 (seasonal naive); at h=14 all models 0.83-0.93 and seasonal-naive-type/SARIMA/ETS were best. At p>=0.3 SARIMA/ETS had recall 0.85-0.97 with precision 0.62-0.90. Point forecasts under-predicted peak days: GBM/Ridge bias -29/-27 beds at h=7 and about -37/-41 at h=14 versus about -8 (SARIMA/ETS), because tree/linear models on differenced targets do not extrapolate beyond the training range. Fig 7.

## 6. Discussion
Short-horizon gains are large and robust because occupancy is highly persistent plus weekly structure. At 1-2 weeks, honest seasonal baselines are hard to beat; many published improvements may disappear under significance testing. Practically, peak performance matters more than average error, and the ML models' peak under-prediction would give false reassurance during surges; hybrid use (statistical trend + ML residual) or training on surge periods is recommended. Comparison with prior studies: our short-horizon relative gains are in line with reports of ML beating conventional methods, but our long-horizon null result cautions against unqualified claims. [Replace with real-data comparison.]

## 7. Limitations
Synthetic results do not generalize; real data add holidays, elective scheduling, bed closures, unit transfers and reporting artifacts. Hospital-wide census only (no ward/specialty split, no ICU). No exogenous covariates (weather, epidemics). Survival model is weekday-blind and uses a single fixed LOS curve. Single test year; one seed; conformal coverage assumes exchangeable recent residuals. Capacity threshold is a proxy for real staffed beds. Possible left-censoring and right-censoring at extraction.

## 8. Reproducibility / Ethics
Code, seeds and run log in repository. Real data require ethics/IRB approval and de-identification; timestamps must keep a consistent calendar (MIMIC-IV's per-patient date shifting makes it unsuitable for hospital-wide census).

## References (verify details via DOI)
1. Kutafina E, Bechtold I, Kabino K, Jonas SM. Recursive neural networks in hospital bed occupancy forecasting. BMC Med Inform Decis Mak 2019;19:39. doi:10.1186/s12911-019-0776-1
2. Machine learning based forecast for the prediction of inpatient bed demand. BMC Med Inform Decis Mak 2022;22:55. doi:10.1186/s12911-022-01787-9
3. Can we accurately forecast non-elective bed occupancy and admissions in the NHS? A time-series MSARIMA analysis. BMJ Open 2022. doi:10.1136/bmjopen-2021-056523
4. Feasibility of forecasting future critical care bed availability using bed management data. BMJ Health Care Inform 2024;31:e101096. doi:10.1136/bmjhci-2024-101096
5. ML-based emergency admission forecasting for patient-bed assignment. Health Care Manag Sci 2023. doi:10.1007/s10729-023-09652-5
6. Bed occupancy rate prediction with static and dynamic EMR variables (LSTM). PMC10995785.
