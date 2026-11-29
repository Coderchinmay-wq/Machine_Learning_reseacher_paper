# Hospital Bed Occupancy Forecasting — Research Prototype

## Status and critical limitation
This is a **faculty-review prototype**, not a journal-ready clinical study. The bundled `data/synthetic_daily_occupancy.csv` and `data/synthetic_patient_events.csv` are simulated by this package. They are not real hospital observations and must not be described as such.

## What's included
- `data/`: synthetic event-level and daily aggregate demo data
- `src/train_models.py`: reproducible baseline and tree-model pipeline
- `src/download_public_synthetic_dataset.py`: optional downloader for an external synthetic dataset
- `notebooks/Hospital_Bed_Occupancy_Forecasting.ipynb`: Google Colab notebook
- `results/`: actual metrics and predictions from the bundled synthetic dataset
- `figures/`: exploratory and forecast plots
- `references/literature_review_matrix.csv`: initial literature matrix
- `paper/Faculty_Review_Manuscript_Draft.docx`: structured draft for faculty review

## Data sources and licenses
1. Bundled simulation: generated for this prototype; no patient data.
2. Optional external sample: https://huggingface.co/datasets/xpertsystems/hlt005-sample . The dataset card identifies it as synthetic and displays CC BY-NC 4.0. Review the license and dataset card before reuse or redistribution.
3. PatientFlow research resource: https://github.com/UCL-CORU/patientflow . The repository includes synthetic data and references a separately access-controlled anonymised dataset. See its documentation and JOSS paper. Do not treat the synthetic data as real-world validation.

## Optional online synthetic dataset
The package includes `src/prepare_hlt005.py`, which downloads the public `bed_utilization.csv` file from the HLT005 Hugging Face dataset card and aggregates unit-level daily values to a hospital-wide synthetic series. The dataset card states that the records are synthetic and displays CC BY-NC 4.0. The Hugging Face dataset viewer currently reports a schema/configuration error because the admissions and bed-utilization CSVs have different columns; download the individual CSV directly as the script does. Verify the live schema and license before use.

Run:
```bash
python src/prepare_hlt005.py
python src/train_models.py --data data/external_hlt005/hlt005_daily_aggregate.csv --output results_hlt005
```
The script's `capacity` column is retained for occupancy-rate analysis but the current model predicts census counts.

## Reproduce locally
```bash
pip install -r requirements.txt
python src/train_models.py --data data/synthetic_daily_occupancy.csv --output results_reproduced
```

## Reproduce in Google Colab
Upload the ZIP, extract it, upload `data/synthetic_daily_occupancy.csv` to the Colab runtime, and run the notebook cells. The notebook is in `notebooks/`.

## Method
Direct multi-horizon prediction for 1, 3 and 7 days. Chronological 70/15/15 split. Feature sets: occupancy history only versus occupancy plus lagged admission/discharge counts. Models: persistence, Random Forest, HistGradientBoosting. Metrics: MAE, RMSE, WAPE and recall of high-occupancy days (threshold is the training-set 90th percentile).

## Important methodological caveats
- Occupancy is a midnight census proxy, not an occupancy rate.
- The synthetic generator creates admissions and lengths of stay; it is not an observed hospital process.
- Model settings are fixed in this prototype; full validation and rolling-origin evaluation are still needed.
- The current results do not establish a novel contribution.
- A real-data study requires approved data access, ethics/data governance review as applicable, transparent cohort rules, transfer handling, capacity denominators, missing-data handling, and external validation.

## Proposed next research step
After faculty approval, replace the synthetic data with an appropriately licensed/approved real dataset and rerun the exact pipeline. MIMIC-IV may be considered after credentialing and data-use approval, but it must be checked for whether its admission/discharge tables can support the chosen census definition and cohort scope.
