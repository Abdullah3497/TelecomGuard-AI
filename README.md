# TelecomGuard AI

**An Explainable Machine Learning-Based Customer Churn Prediction and Intelligent Retention Recommendation System**

TelecomGuard AI predicts which telecom customers are likely to leave, explains *why* (SHAP), simulates *what could change the outcome* (counterfactual what-if analysis) and suggests profile-specific retention actions - and checks how far each prediction can be trusted - all in a nine-page Streamlit dashboard that runs locally with no paid APIs.

---

## 1. Problem statement

| | |
|---|---|
| **Business problem** | Telecom operators lose revenue when subscribers leave (churn). Keeping a customer is usually cheaper than acquiring a new one, so the operator wants to find at-risk customers early and act. |
| **Machine-learning problem** | Supervised **binary classification**: predict `Churn` (1 = left, 0 = stayed) and a calibrated probability of leaving from a customer's profile, services and billing. |
| **Why classification** | The outcome is a recorded yes/no label in historical data; the predicted probability lets us rank customers and group them into Low / Medium / High risk. |
| **Beyond prediction** | (1) Why does the model predict churn? (2) What realistic change would lower the risk? |

## 2. Dataset

* **IBM Telco Customer Churn** sample dataset - <https://github.com/IBM/Customer-Churn-Data> (also on Kaggle: `blastchar/telco-customer-churn`).
* **7,043 customers, 21 columns**, target `Churn` (Yes = 1, No = 0): 1,869 churned (26.5 %), 5,174 stayed.
* **Independent features (19):** `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`. `customerID` is an identifier and is never a feature.
* **Downloaded automatically** by `src/data_loader.py` into `data/raw/Telco-Customer-Churn.csv`. The raw file is never modified; the cleaned copy is written to `data/processed/telco_clean.csv`. No data is generated or simulated.
* **If the download fails** (offline, firewall): download `Telco-Customer-Churn.csv` from either link above and place it at `data/raw/Telco-Customer-Churn.csv`. The code detects it and continues.
* **Data quality facts (from `data_loader.inspect`):** no `NaN`s; no duplicate rows or customer IDs (22 customers have the same feature values as another customer under a different ID; they are kept because they are plausibly different people, but see Limitations); `TotalCharges` is stored as text because **11 rows are blank** - all 11 are customers with `tenure = 0` (just signed up, not yet billed), so they are set to **0** instead of being statistically imputed. The cleaner raises an error if a blank ever appears for a customer with tenure > 0.

## 3. Features of the project

1. Automatic dataset download, inspection, and cleaning (raw data preserved).
2. Leakage-safe preprocessing: scaler and one-hot encoder live inside sklearn `Pipeline`/`ColumnTransformer`; stratified split; fixed seed (42).
3. 10 EDA figures with data-computed interpretations (`reports/figures/`, `reports/eda_insights.md`).
4. Five different algorithms - Logistic Regression, Decision Tree, Random Forest, SVM (RBF), XGBoost - tuned by 5-fold stratified cross-validation on training data only.
5. Class imbalance handled by comparing **class weighting vs. none** and **threshold 0.5 vs. a tuned threshold** (no SMOTE).
6. **Platt-calibrated probabilities** and Low / Medium / High risk bands with a documented, checked methodology.
7. **SHAP** global and individual explanations integrated in the app.
8. **Counterfactual what-if simulator** + automatic counterfactual search, evaluated for validity, actionability, sparsity and plausibility (with ablations).
9. **Rule-based retention recommender** grounded in SHAP and the customer's actual attributes.
10. **Prediction reliability**: conformal prediction, unusual-input detection and model agreement.
11. **Model and threshold controls** in the sidebar: every page follows the chosen model and churn-flag threshold.
12. **Model Lab**: change training parameters, retrain for real and compare with the saved model.
13. 9-page Streamlit app, executable notebook, 90 automated tests.

## 4. Technology stack

Python 3.11+ (tested on 3.12 and 3.13) · pandas, NumPy · scikit-learn 1.9.1 · XGBoost 3.4.1 · SHAP 0.54.1 · Matplotlib, Seaborn · Plotly · Streamlit · Jupyter · pytest.
Methods and references: Platt scaling (Platt, 1999); SHAP / Shapley values (Lundberg & Lee, 2017); TreeExplainer (Lundberg et al., 2020); counterfactual explanations (Wachter, Mittelstadt & Russell, 2017); random forests (Breiman, 2001); XGBoost (Chen & Guestrin, 2016).

## 5. Folder structure

```
TelecomGuard-AI/
├── app.py                         # Streamlit entry point (sidebar navigation)
├── requirements.txt  README.md  .gitignore
├── .streamlit/config.toml         # theme
├── data/raw/                      # original IBM CSV (never modified)
├── data/processed/                # telco_clean.csv, split_ids.csv (train/test membership)
├── notebooks/TelecomGuard_Complete_Analysis.ipynb   # executed, full analysis
├── src/
│   ├── config.py                  # paths, seed, column groups, colours, risk-band policy
│   ├── data_loader.py             # download, inspect, clean
│   ├── preprocessing.py           # feature engineering, split, Pipeline + ColumnTransformer
│   ├── eda.py                     # 10 figures + generated interpretations
│   ├── train.py                   # tuning, calibration, threshold, selection, saving
│   ├── evaluate.py                # metrics and evaluation plots
│   ├── calibration.py             # Platt scaling, expected calibration error
│   ├── explainability.py          # SHAP (global + individual), Plotly figures
│   ├── counterfactual.py          # what-if simulation, counterfactual search, evaluation
│   ├── evaluate_counterfactuals.py# runs the counterfactual evaluation + ablations
│   ├── recommendations.py         # rule-based retention recommender
│   ├── reliability.py             # conformal prediction, unusual inputs, model agreement
│   ├── model_lab.py               # retraining with user-chosen parameters
│   ├── inference.py               # load model, validate input, predict, risk band
│   └── ui.py                      # shared Streamlit helpers
├── app_pages/                     # 1_Overview ... 9_Model_Lab
├── models/trained_models/         # five .joblib pipelines
├── models/preprocessing/          # calibrators, fitted preprocessor, thresholds, statistics, SHAP cache
├── reports/                       # model_comparison.csv, figures/, evaluation JSON/CSV, reports
└── tests/                         # preprocessing, predictions, recommendations, reliability, app (end to end)
```

## 6. Installation and commands

```bash
pip install -r requirements.txt     # 1. install dependencies
python -m src.train                 # 2. download data, run EDA, tune/calibrate/evaluate 5 models, save everything (~2-3 min)
streamlit run app.py                # 3. launch the app at http://localhost:8501
```

Optional:

```bash
python -m src.explainability               # rebuild the SHAP caches + summary plots of all five models (~2 min)
python -m src.reliability                  # rebuild and evaluate the reliability checks (~1.5 min)
python -m src.evaluate_counterfactuals     # re-run the counterfactual evaluation (~2.5 min)
python -m pytest tests -q                  # 90 automated tests (~5 min)
jupyter notebook notebooks/TelecomGuard_Complete_Analysis.ipynb   # run all cells (~1 min)
```

The ZIP already contains trained models and reports. Saved models only load with the library versions that created them: if you see "input stream corrupted" or a similar load error (common with an older Anaconda XGBoost), the app shows a **Retrain models now** button (or run `python -m src.train`) which re-creates all models for your environment in 2-3 minutes.

## 7. How the pipeline works

### 7.1 Preprocessing and leakage prevention
`FunctionTransformer(add_features)` → `ColumnTransformer` (`StandardScaler` for numbers, pass-through for `SeniorCitizen`, `OneHotEncoder(handle_unknown="ignore")` for categoricals) → classifier, wrapped in **one** `Pipeline`.
Because the transformers are inside the pipeline, they are fitted only on training data (and only on the training folds in cross-validation). The target and ID are excluded from features; tests verify the scaler mean equals the *train* mean and not the full-data mean. One engineered feature, `n_addon_services` (count of the six add-ons), is a row-wise count and cannot leak.

### 7.2 Training protocol (the test set is touched once)
1. Stratified 80/20 split: 5,634 train / 1,409 test, identical churn rate (26.5 %) in both.
2. `GridSearchCV` (5-fold stratified, ROC-AUC) on the training set for each algorithm; class weighting is one of the searched settings.
3. **Out-of-fold (OOF) predictions** on the training set → Platt calibrator and the **F1-optimal threshold** for each model.
4. **Final model selection** (below) uses only OOF training results.
5. Every model is evaluated **once** on the untouched test set.

### 7.3 Why these algorithms
Logistic Regression - interpretable linear baseline · Decision Tree - readable rules · Random Forest - robust to non-linearity/interactions · SVM (RBF) - kernel method with curved boundaries · XGBoost - strong gradient-boosted trees for tabular data. Different hyper-parameter settings of one algorithm are never counted as separate models.

### 7.4 Why these metrics
*Recall* = share of real churners caught (missed churners are lost revenue); *precision* = share of flagged customers who truly churn (low precision wastes retention offers); *F1* balances them; *ROC-AUC* measures ranking quality independent of any threshold; *accuracy* is reported but **not** used for selection, because 73.5 % of customers stay, so "never predict churn" is already 73.5 % accurate.

## 8. Results (actual output of `python -m src.train`)

### 8.1 Test-set results (1,409 customers, calibrated probabilities, F1-tuned threshold)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Threshold | CV balance score* |
|---|---|---|---|---|---|---|---|
| **Random Forest (selected)** | 0.759 | 0.532 | **0.786** | **0.634** | 0.844 | 0.29 | **0.7005** |
| XGBoost | 0.763 | 0.539 | 0.746 | 0.626 | **0.847** | 0.32 | 0.6983 |
| Logistic Regression | 0.762 | 0.539 | 0.714 | 0.615 | 0.841 | 0.34 | 0.6946 |
| SVM (RBF) | 0.764 | 0.543 | 0.703 | 0.613 | 0.833 | 0.44 | 0.6853 |
| Decision Tree | 0.766 | 0.544 | 0.735 | 0.625 | 0.836 | 0.35 | 0.6799 |

\* mean of recall, precision, F1 and ROC-AUC on 5-fold out-of-fold **training** predictions - the rule used for selection (fixed before looking at the test set). Full table including default-0.5 metrics, Brier score and calibration error: `reports/model_comparison.csv`; confusion matrices, ROC curves, bar chart and per-model classification reports are in `reports/figures/` and `reports/classification_reports.txt`.

**Selected final model: Random Forest.** It ranks first under the pre-declared balance rule and has the highest recall (it catches 78.6 % of churners on unseen customers). **Honest reading:** the models are very close (balance scores differ by < 0.01; test ROC-AUC 0.833-0.847). XGBoost has a marginally higher test ROC-AUC, the Random Forest a marginally higher F1. A 1,409-customer test set cannot reliably separate differences this small, so the Random Forest is chosen by the rule, not because it clearly beats XGBoost or Logistic Regression.

### 8.2 Class imbalance
At the default 0.5 threshold, unweighted models miss about half of churners (recall ≈ 0.50-0.55). Class weighting restores recall but lowers precision; tuning the threshold gives almost the same benefit without re-weighting (mean F1 gain from tuning: +0.053 for unweighted models, +0.005 for weighted ones; after tuning both strategies are within ~0.01 F1). Hence calibrated probabilities with a tuned threshold are used and SMOTE is not (`reports/imbalance_comparison.csv`).

### 8.3 Calibration and risk bands
* Platt scaling (fitted on OOF training predictions) makes probabilities match observed frequencies; expected calibration error on the test set is 0.031 for the Random Forest (`reports/figures/calibration_curve.png`).
* **Churn flag** ("likely to churn"): calibrated probability ≥ 0.29 (the F1-optimal threshold).
* **Risk bands** are anchored to the training base rate (26.5 %): **Low** < 0.5 × base rate (< 13.3 %), **High** ≥ 2 × base rate (≥ 53.1 %), **Medium** in between. *The multipliers 0.5 and 2 are a documented policy choice, not a statistically derived optimum.* They were then **checked on the untouched test set**:

| Band | Test customers | Observed churn rate |
|---|---|---|
| Low | 608 | 5.1 % |
| Medium | 541 | 30.3 % |
| High | 260 | 68.8 % |

The bands clearly separate risk on unseen customers (evidence that they are useful, not proof that these exact cut-offs are optimal).

### 8.4 Main EDA findings (all computed from the data)
Month-to-month contracts churn at 42.7 % vs 2.8 % on two-year contracts · churn is 52.9 % in the first 6 months and 9.5 % after 4 years · fibre 41.9 % vs DSL 19.0 % · electronic check 45.3 % vs 15.2-19.1 % for other payment methods · churners pay more (median $79.65 vs $64.43) · customers with Online Security / Tech Support churn at ~15 % vs ~42 % without · streaming add-ons show only a small gap (30 % vs 34 %). All are *associations*, not proven causes.

## 9. Advanced feature 1 - Explainable AI (SHAP)

**How SHAP works.** SHAP assigns each feature a *Shapley value*: its average marginal contribution to a prediction over all orders in which features could be added. For one customer: **model output = base value + sum of SHAP values**. Positive values push towards churn; negative towards staying.

**Explainer.** `shap.TreeExplainer` (exact for the selected Random Forest); `LinearExplainer` (logistic regression) and `KernelExplainer` (SVM) are used when you choose those models in the sidebar. SHAP is computed on the **transformed** matrix (scaled numbers + one-hot columns), then mapped back to readable names (`Contract = Month-to-month`); in the global bar chart one-hot columns are summed back to their original feature.

**Correspondence with real predictions.** The explained quantity is the model's own output; the code verifies additivity (largest error ≈ 1e-15) and tests assert it. The probability shown in the app is the Platt-calibrated version of the same score (monotonic, so rankings and signs of effects are unchanged).

**Global result** (mean |SHAP|, 1,000 test customers, grouped per original feature): Contract (0.073) > InternetService (0.048) > tenure (0.047) > OnlineSecurity (0.038) > TechSupport (0.031) > TotalCharges (0.027) > PaymentMethod (0.025) > MonthlyCharges (0.018). Longer tenure and longer contracts push towards staying; month-to-month contracts, fibre, missing security/support and electronic check push towards churn; higher monthly charges raise risk.
**Individual:** a waterfall, tables of the factors pushing towards / away from churn, and plain-language text on the Customer Prediction, Explainable AI and Retention pages.

## 10. Advanced feature 2 - Retention intelligence and counterfactual simulator

### 10.1 Risk analysis
Calibrated probability → Low / Medium / High as in §8.3, with the methodology documented in-app and validated on the test set.

### 10.2 Counterfactual analysis (how it works)
*Question: what is the smallest set of realistic changes to this customer's plan that lowers the model's churn probability?*
1. Build a list of **realistic single actions** from the customer's current profile: longer contract, automatic payment (or mailed check) instead of electronic check, paper billing, DSL instead of fibre, add an add-on service, 10 % / 20 % discount.
2. Try every combination of **up to three actions** that touch *different* attributes.
3. Apply each to a copy of the customer (keeping the profile logically consistent: no add-ons without internet, etc.) and **re-score it with the trained model**.
4. Rank by probability reduction; show original vs. new probability, difference, the changes made, and whether the customer drops below the churn-flag threshold.

**Immutable attributes** (customer ID, tenure, billing history, demographics, phone service) are never changed; the manual simulator only exposes actionable ones and `simulate()` refuses anything else. Add-on prices are **estimated** by a linear fit of monthly charge on the services held (R² = 0.93 on training data), so adding a service also raises the simulated bill.
**Hypothetical, not guaranteed:** results show how the *model* responds; the data are observational and the app says so on every relevant page.

### 10.3 Evaluation of the counterfactual system (553 test customers flagged as churners, ≤ 3 changes)

| Criterion | Result |
|---|---|
| **Validity** - probability reduced | 100 % of customers have a scenario that lowers it |
| **Validity** - drops below the churn-flag threshold | **99.1 %** (median best reduction 41.6 percentage points) |
| **Actionability** | 100 % of scenarios change only actionable attributes; 0 immutable-attribute violations (guaranteed by design - this verifies the code, not real-world feasibility) |
| **Sparsity** | 1.51 changes on average to cross the threshold (341 customers need 1 change, 133 need 2, 74 need 3) |
| **Plausibility** | 92.3 % of all scenarios pass realism rules; 100 % of the minimal counterfactuals do |

**Ablations (which actions drive the numbers?)**

| Variant | Validity (crosses threshold) | Median best reduction | Plausibility (all scenarios) |
|---|---|---|---|
| All actions | 99.1 % | 41.6 pp | 92.3 % |
| Without discounts | 99.1 % | 41.6 pp | 99.9 % |
| Without contract change | **82.1 %** | 33.6 pp | 92.6 % |

Reading: the high validity is **driven by moving customers to longer contracts** (every best scenario contains a contract change), not by discounts. Without a contract change, 82 % of flagged customers can still be moved below the threshold using payment method, add-ons or DSL. All implausible scenarios come from discounts that push the bill below the range seen for that service.
**Limitations:** the model cannot know whether a customer would *accept* a longer contract; costs of offers are not modelled; add-on prices are estimates; effects are associations, not causal. The 99 % is therefore an upper bound on feasibility, and a real programme should be tested with an A/B experiment.

### 10.4 Retention recommendation engine
Rules in `src/recommendations.py` fire only when **(a)** the customer's actual attribute matches (e.g. `Contract == Month-to-month`, monthly charge in the top 25 %, electronic check, tenure ≤ 12 months, no Online Security / Tech Support, fibre), **(b)** the SHAP explanation shows that attribute **raises this customer's risk**, and **(c)** where the action can be simulated (contract, payment, add-ons, price relief, DSL), re-scoring the model on the changed profile shows a **lower** probability. Actions that cannot be simulated (onboarding support for short tenure, a service-quality check for fibre customers) are labelled as such and carry no numeric estimate. The electronic-check rule additionally requires that the training data support it (churn > 1.2 × overall). Each recommendation shows the **risk factor, recommended action, reason (with training-data evidence), expected direction of impact** (model-estimated change, e.g. "71 % → 39 %"), and a disclaimer; recommendations are ranked by the SHAP contribution of the factor. Nothing claims a recommendation *will* prevent churn.

## 11. Advanced feature 3 - Prediction reliability

**Question:** when can a *single* prediction be trusted, and when should a person look? (`src/reliability.py`, page 8)

1. **Conformal prediction** (Vovk et al., 2005; Angelopoulos & Bates, 2023). For each outcome, the customer's score is compared with the out-of-fold scores of past customers who really had that outcome. Outcomes that are too unusual are ruled out; one left = clear, two left = uncertain. Done separately for churners and stayers because churners are the minority.
2. **Unusual input.** Mean distance to the 10 most similar training customers; above the 99th percentile of the training customers' own distances = unusual (nearest-neighbour outlier detection, Ramaswamy et al., 2000).
3. **Model agreement.** At least 4 of the 5 models must give the same churn flag.

*High* = all three pass; *Low* = unusual input, or checks 1 and 3 both fail; *Moderate* = everything else.

**Evaluation on the 1,409 test customers (Random Forest):**

| Verdict (90 % level) | Customers | Accuracy |
|---|---|---|
| High | 956 | **84.4 %** |
| Moderate | 325 | 59.7 % |
| Low | 128 | 53.9 % |
| All | 1,409 | 75.9 % |

| Promised coverage | Measured | Churners | Stayers | Clear answers |
|---|---|---|---|---|
| 80 % | 80.0 % | 81.0 % | 79.6 % | 93.0 % |
| 90 % | 89.3 % | 87.4 % | 90.0 % | 69.1 % |
| 95 % | 95.0 % | 96.3 % | 94.6 % | 47.8 % |

The unusual-input check flags 1.8 % of real test customers, 100 % of artificial customers with extreme values (90-120 months, $150-300 bills) and 86.2 % of artificial customers with scrambled attributes.
**Limitations:** the model does not become more accurate; the checks show *where* it is accurate. The coverage promise is approximate (out-of-fold scores, model refitted on all training rows), holds on average rather than per customer, and only while new customers resemble the training data. Detection rates apply to these two artificial types only. Results for all five models: `reports/reliability_evaluation.json`.

## 12. The Streamlit app

The **sidebar** selects one of the five trained models and the churn-flag threshold for the whole app. Risk bands stay fixed because they are anchored to the average churn rate.

| Page | What it does (all from the real model and data) |
|---|---|
| 1 Overview | Customer counts, churn distribution, churn by contract / tenure / internet / payment, business insights computed from the data |
| 2 Customer Prediction | Select a customer (held-out test set or all) or enter a new one; validated inputs; churn verdict, probability gauge, risk band, SHAP-based plain-language explanation |
| 3 Model Performance | Live effect of the chosen model and threshold, comparison table, bar chart, ROC curves and confusion matrices computed live from the saved models, selected model and selection rationale, imbalance study, calibration, risk-band validation, classification reports |
| 4 Explainable AI | Global SHAP importance, SHAP summary plot, dependence plot, individual waterfall, methodology |
| 5 Retention Intelligence | Customer risk-factor chart, ranked personalised recommendations with reasons and evidence, CSV export |
| 6 What-if Simulator | Adjust actionable attributes, original vs. simulated probability, comparison chart, automatic counterfactual suggestions, evaluation metrics |
| 7 Dataset Explorer | Filters, statistics, data preview + CSV download, interactive charts |
| 8 Prediction Reliability | Reliability verdict, prediction set at a chosen confidence level, unusual-input check, agreement of the five models, most similar past customers, evaluation |
| 9 Model Lab | Choose an algorithm and its training parameters, retrain with 5-fold cross-validation, compare with the saved model, score a customer with the retrained model |

## 13. Testing

`python -m pytest tests -q` → **90 tests**: cleaning of the 11 blank `TotalCharges`, target encoding, stratified/reproducible/disjoint split, **no-leakage check** (scaler fitted on train only), unseen-category handling, all five models saved and loadable, churn-like and loyal profiles produce high/low probability with both outcomes, risk-band logic, saved metrics reproduce from the saved model, input validation, SHAP additivity, counterfactuals change only actionable features and never immutable ones, price/consistency of simulated profiles, recommendation relevance (rules fire only for matching profiles), no promised outcomes, estimates come from real re-scoring.
New tests cover the conformal p-values (checked by hand), measured coverage, higher accuracy of *High* verdicts for every model, unusual inputs, SHAP additivity of all five models and real retraining in the Model Lab.
`tests/test_app.py` runs the real app with Streamlit's `AppTest`: all nine pages with all five models, sidebar model and threshold, invalid input, what-if controls and Model Lab training.

## 14. Limitations

* One dataset from one operator (IBM sample data); results may not transfer to other operators or periods.
* Observational data: SHAP and counterfactuals describe the **model's** behaviour; they do not prove that changing a feature *causes* a customer to stay.
* Test set has 1,409 customers (374 churners): differences of ~0.01 in F1 / AUC between top models are within noise.
* Counterfactual add-on prices are estimated; retention cost, acceptance and profit are not modelled; validity (99 %) mainly reflects the large effect of moving to a longer contract.
* Risk-band multipliers (0.5 × and 2 × base rate) are a policy choice; they are validated on the test set but are not statistically optimal.
* 22 customers share identical feature values with another customer, so a few near-duplicate profiles may fall in both train and test, which can make test scores very slightly optimistic.
* `tenure` and `TotalCharges` are highly correlated (r = 0.83), so SHAP shares credit between them.
* SVM explanations use the slow, approximate `KernelExplainer` (about 2 seconds per customer; the global view uses 100 instead of 1,000 customers).
* The counterfactual evaluation in §10.3 was run for the selected Random Forest at its tuned threshold only.

## 15. Acknowledgements

* **AI assistance:** Claude (Anthropic) was used to build, test and document this project.
