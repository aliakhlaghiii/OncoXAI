# OncoXAI | Predicting recurrence-free survival in breast cancer

Does an early change in tumour diameter improve prediction of recurrence-free survival beyond clinical features and baseline MRI measurements?

[Open the analysis notebook](OncoXAI_01_Data_Audit.ipynb)

## Main finding

The early change in diameter showed **no consistent improvement** in this exploratory analysis. Among 154 participants with complete data for the day-42 scenario, adding the change reduced the mean concordance index and slightly increased the three-year Brier score in the Cox models. A separate logistic regression analysis showed a small change in the opposite direction.

| Day-42 Cox model | Mean Harrell’s C ↑ | Mean three-year IPCW Brier score ↓ |
| --- | ---: | ---: |
| Age, hormone receptor status and HER2 status | 0.6125 | 0.1655 |
| Clinical features plus baseline tumour diameter | 0.6234 | 0.1652 |
| Clinical features, baseline diameter and early diameter change | 0.6085 | 0.1661 |

Higher concordance indicates better risk ranking. Lower Brier scores indicate lower prediction error. All three rows use the same participants and validation splits.

## Data and timing

The endpoint is local or distant disease progression or death within 1,095 days of starting chemotherapy. Early diameter change is the second MRI measurement minus the baseline measurement in millimetres. A negative value indicates tumour shrinkage.


The notebook uses the Level 2a and Level 3 clinical and outcome workbooks from [I-SPY 1 / ACRIN 6657 on TCIA](https://www.cancerimagingarchive.net/collection/ispy1/). It uses recorded MRI measurements, without loading raw images.

- **162** participants in the Level 3 data audit.
- **159** eligible for the baseline model.
- **156** with paired early MRI measurements, including two with missing HER2 status.
- **154** complete cases in the primary day-42 comparison.

Individual scan dates were unavailable. The day-42 analysis assumes that the second measurement would be available by then. Both the baseline and updated predictions refer to the same endpoint, three years from baseline. The example risk update uses a synthetic patient profile.

## Dynamic risk prediction

For a synthetic 50-year-old patient with hormone receptor-positive, HER2-negative disease, tumour diameter decreased from 60 mm to 40 mm. At day 42, the model using baseline diameter estimated a **14.94%** event risk by year three. Including the 20 mm decrease gave **14.86%**. Comparing both models at day 42 isolates the effect of adding the new measurement to the model. The example illustrates how the prediction updates and does not establish a treatment effect.

## Validation

The notebook compares penalised Cox models using five repeats of stratified five-fold cross-validation. It checks that training and validation participants do not overlap and estimates censoring weights within training folds. A sensitivity analysis includes the two missing HER2 values using the most frequent category in each training fold.

The proportional hazards diagnostic flagged both MRI predictors. To check whether the conclusion depended on that assumption, the notebook also fits a censoring-weighted ridge logistic regression at three years. Adding early change reduced its Brier score from 0.16569 to 0.16537.

## Limitations

All 162 Level 3 participants also appear in Level 2a, so the two workbooks cannot serve as independent cohorts. These results describe internal validation on one trial dataset. The timing assumption and lack of an independent validation cohort limit interpretation. This is a research project and should not guide individual treatment decisions.

## Run the notebook

In Google Colab, upload the notebook and run all cells in order. For a local run on macOS or Linux, start in the directory containing the notebook.

The saved outputs were produced with Python 3.13, pandas 2.2.3, openpyxl 3.1.5 and lifelines 0.30.3.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab pandas==2.2.3 openpyxl==3.1.5 lifelines==0.30.3 numpy matplotlib scikit-learn
jupyter lab OncoXAI_01_Data_Audit.ipynb
```

Run the cells in order. The notebook downloads the two workbooks to `oncoxai_data/` and checks their SHA-256 digests. If automatic download fails locally, download the original workbooks from TCIA into that folder and restart the notebook. Keep the original filenames and check the file versions if a digest differs.


## Data attribution

I-SPY 1 / ACRIN 6657, The Cancer Imaging Archive. [Dataset DOI](https://doi.org/10.7937/K9/TCIA.2016.HdHpgJLK) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
