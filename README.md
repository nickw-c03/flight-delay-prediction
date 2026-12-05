# Predicting U.S. Flight Delays with PySpark

**MIS 584: Big Data Technologies, University of Arizona (Fall 2026)**. Team project.

Can we predict whether a U.S. domestic flight will arrive **15+ minutes late** using only information known *before* departure? We built a PySpark pipeline on **13.8 million flights** (Jan 2024 – Dec 2025) from the U.S. Bureau of Transportation Statistics, trained three classifiers, and compared them against simple historical baselines.

📓 **Full notebook:** [`flight_delay_prediction.ipynb`](flight_delay_prediction.ipynb)

---

## My role: Data Collection & Cleaning (Section 1)

- Automated download and unzipping of **24 monthly BTS files** (14.08M raw flights, 110 columns each) with Python
- Loaded and validated the data in **PySpark**: column consistency across months, duplicate check (0 found), missing key fields (0 found), cancelled and diverted flights
- Wrote a reusable `clean_flights()` function, tested on one month and then applied to all 24
- Produced the shared clean dataset (**13,844,731 flights, 21 columns**) that every other section used
- Defined `EXCLUDE_FROM_MODELS`: the 7 columns only known after departure (actual delays and delay causes), so the models never saw them. This prevented **data leakage**.

## Results (test months: Oct – Dec 2025, 1.73M flights)

| Model | AUC-ROC | PR-AUC | F1 (late) |
|---|---|---|---|
| **Gradient-Boosted Trees** | **0.644** | **0.333** | **0.345** |
| Random Forest | 0.643 | 0.327 | 0.342 |
| Logistic Regression | 0.642 | 0.323 | 0.336 |
| Airport baseline | 0.534 | 0.243 | 0.225 |
| Airline baseline | 0.523 | 0.241 | 0.261 |
| Random guess | 0.500 | 0.226 | 0.219 |

**Key findings**
- All three models clearly beat the historical airline and airport baselines.
- The models work best as a **risk ranking**: the riskiest 10% of flights were late **39.5%** of the time, compared with **9.1%** for the safest 10% (4.3×).
- **Time of day and season** were the strongest predictors. Distance and airline added little.
- Performance dropped from October to December, so models like this should be retrained regularly.
- Accuracy is misleading here: always guessing "on time" scores 77.5% while catching zero late flights. That's why we compared models on AUC-ROC, PR-AUC and F1.

## Approach

1. **Data collection & cleaning** (PySpark): 24 monthly files, quality checks, removed cancelled and diverted flights, created the `late` label
2. **Exploration** (PySpark, Spark SQL, Matplotlib/Seaborn): delay patterns by airline, airport, route, hour, month and reported cause
3. **Modeling** (Spark MLlib): logistic regression, random forest and gradient-boosted trees; time-based train/validation/test split; class weights for the imbalanced target; hyperparameter tuning on validation months
4. **Evaluation**: scored once on held-out test months against baselines, with ROC/PR curves, confusion matrix, risk deciles and month-by-month drift

## Tech stack
Python · PySpark (Spark SQL, MLlib) · pandas · scikit-learn · Matplotlib · Seaborn · Google Colab

## Data
[BTS Reporting Carrier On-Time Performance](https://www.transtats.bts.gov/) (Jan 2024 – Dec 2025). The raw data (~14M rows) isn't included in this repo because of its size. The notebook downloads it directly from BTS.

## Team
- **Nicholas Waits-Cabrales**: Data Collection & Cleaning
- Teammate 1: Exploration
- Teammate 2: Model Creation
- Teammate 3: Evaluation
