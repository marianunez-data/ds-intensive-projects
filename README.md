# Data Science Foundations

A collection of seven data science projects covering the full analytical pipeline  from exploratory data analysis and statistical hypothesis testing through machine learning classification with model explainability.

Each project addresses a real-world business problem using structured methodology: data cleaning, exploratory analysis, statistical testing with effect size quantification, and actionable business recommendations grounded in data.

> **Note:** These projects represent foundational competencies developed during an intensive Data Science Program. For production-grade ML systems, deployed APIs, and advanced NLP/CV models, see my [pinned repositories](https://github.com/marianunez-data).

---

## Projects

| #   | Project                                                        | Domain          | Key Techniques                                                                           | Folder                           |
| --- | -------------------------------------------------------------- | --------------- | ---------------------------------------------------------------------------------------- | -------------------------------- |
| 01  | [Music Streaming Analysis](#01--music-streaming-analysis)      | Entertainment   | EDA · Chi-Square Testing · City Segmentation                                             | `01-music-streaming-analysis/`   |
| 02  | [Instacart Basket Analysis](#02--instacart-basket-analysis)    | E-commerce      | Multi-Table Joins · Reorder Behavior · Consumer Segmentation                             | `02-instacart-basket-analysis/`  |
| 03  | [Telecom Plan Comparison](#03--telecom-plan-comparison)        | Telecom         | Revenue Analysis · Levene + t-test + Cohen's d · Plotly · Cohort Analysis                | `03-telecom-plan-comparison/`    |
| 04  | [Video Game Market Analysis](#04--video-game-market-analysis)  | Retail / Gaming | Regional Segmentation · Platform Lifecycle · Hypothesis Testing                          | `04-video-game-market-analysis/` |
| 05  | [Ride-Sharing & SQL Analysis](#05--ride-sharing--sql-analysis) | Transportation  | SQL · Levene + t-test + Cohen's d · Weather Impact · Modular Functions                   | `05-ride-sharing-sql-analysis/`  |
| 06  | [Mobile Plan Classification](#06--mobile-plan-classification)  | Telecom         | Optuna · Pipeline · StratifiedKFold · SHAP · Threshold Tuning                            | `06-mobile-plan-classification/` |
| 07  | [Bank Churn Prediction](#07--bank-customer-churn-prediction)   | Banking         | Class Imbalance · Statistical Imputation · Threshold Optimization · Interaction Analysis | `07-bank-churn-prediction/`      |

---

## 01: Music Streaming Analysis

**Business Problem:** Compare music streaming behavior between users in two major cities to validate marketing hypotheses about listening patterns and inform city-specific content strategy.

**Approach:** Cleaned and preprocessed 65K streaming records, engineered temporal features, then tested three hypotheses about user activity differences by day of week, peak hours, and genre preferences using chi-square tests of independence.

**Key Findings:**
- User activity patterns differ significantly between cities (χ² = 891.56, p ≈ 0), Springfield peaks Monday/Friday while Shelbyville peaks Wednesday
- Genre preferences are statistically different (p < 0.001) but practically similar, same top 5 genres with <2pp share differences
- Both cities share three daily listening peaks (8-9 AM, 1-2 PM, 8-9 PM), enabling unified time-slot targeting

**Stack:** `pandas` · `matplotlib` · `seaborn` · `scipy`

---

## 02: Instacart Basket Analysis

**Business Problem:** Analyze grocery ordering patterns across 480K orders and 4.5M order-product records to understand purchasing behavior, reorder habits, and product popularity for inventory and recommendation optimization.

**Approach:** Joined 5 relational datasets, investigated duplicate patterns (Wednesday 2AM ingestion artifact), analyzed ordering cadence, product reorder rates, basket composition, and department-level purchasing trends.

**Key Findings:**
- Bimodal reorder distribution: weekly shoppers (7-day peak) and monthly shoppers (30-day cap)
- 35.2% of customers made only a single order, the largest retention opportunity
- Bananas dominate with >84% reorder rate; produce and dairy drive repeat purchasing
- Median basket size of 8 items suggests room for cross-selling to increase average order value

**Stack:** `pandas` · `matplotlib` · `seaborn` · `numpy`

---

## 03: Telecom Plan Comparison

**Business Problem:** Determine which of two prepaid telecom plans (Surf vs Ultimate) generates more revenue to inform advertising budget allocation across 500 customers.

**Approach:** Built a modular revenue calculation engine applying telecom billing rules (ceil-rounded minutes and GB). Performed full statistical testing pipeline (Levene → t-test → Cohen's d) for plan and regional comparisons. Added interactive Plotly visualizations and registration cohort analysis.

**Key Findings:**
- Ultimate generates higher per-user revenue ($72 vs $57, p < 0.001, Cohen's d = -0.41 small effect)
- Levene's test detected unequal variances (p < 0.001) → correctly applied Welch's t-test
- No regional revenue difference between NY-NJ and other markets (p = 0.57, d = -0.07 negligible)
- Cohort analysis revealed Surf overages grow with customer tenure, upsell window at 6+ months

**Stack:** `pandas` · `numpy` · `scipy.stats` · `plotly` · `matplotlib` · `seaborn`

---

## 04: Video Game Market Analysis

**Business Problem:** Identify patterns that determine video game success across platforms, genres, and regions (NA, EU, JP) to plan worldwide advertising campaigns for an online game store.

**Approach:** Analyzed 16,713 games spanning 1980–2016, focusing on the 2013-2016 period for current market dynamics. Examined platform lifecycles, critic/user score correlations with sales, and regional preference divergence with hypothesis testing.

**Key Findings:**
- PS4 dominates globally; platform lifecycles average ~10 years (PS2 → PS3 → PS4 transition visible)
- Critic scores show moderate sales correlation (r = 0.25); user scores show near-zero (r = 0.09)
- Japan is a fundamentally different market: 3DS + RPGs dominate while Xbox and shooters barely register
- Xbox One and PC user ratings differ significantly (p < 0.001); Action vs Sports do not (p = 0.11)

**Stack:** `pandas` · `matplotlib` · `seaborn` · `scipy.stats`

---

## 05: Ride-Sharing & SQL Analysis

**Business Problem:** Analyze the Chicago taxi market for Zuber's launch, identify competitors, popular destinations, and quantify weather impact on trip duration using SQL-extracted data.

**Approach:** Wrote SQL queries against a relational database to extract three analysis datasets. Built modular Python functions for the statistical pipeline. Applied full hypothesis testing workflow: duplicate removal (197 rows) → Levene's test → t-test → Cohen's d effect size.

**Key Findings:**
- Flash Cab leads with ~20% market share; 64 companies create a fragmented lower tier
- Loop, River North, and Streeterville dominate drop-off destinations (downtown business travel)
- Weather significantly impacts Loop → O'Hare duration (p < 0.001): bad weather adds ~6 minutes
- Levene's test confirmed equal variances (p = 0.981) → Student's t-test applied; Cohen's d = -0.49 (small effect)

**Stack:** `SQL` · `pandas` · `scipy.stats` · `matplotlib` · `seaborn`

---

## 06: Mobile Plan Classification

**Business Problem:** Build a classification model to recommend the optimal mobile plan (Smart or Ultra) for legacy customers based on usage behavior. Target accuracy: ≥ 0.75.

**Approach:** Compared three classifiers using **5-fold stratified cross-validation** with sklearn Pipelines (preventing data leakage). Optimized hyperparameters with **Optuna Bayesian search** (100 trials, optimizing ROC-AUC). Performed **decision threshold tuning** to address Ultra recall limitations. Explained predictions with **SHAP** values including beeswarm and waterfall plots.

**Results:**
- Optuna-tuned Random Forest: **0.82 accuracy**, **0.83 ROC-AUC** (CV: 0.82 ± 0.02)
- Threshold analysis: lowering from 0.50 → 0.36 improves Ultra recall from 54% to 62% with minimal accuracy loss
- SHAP confirmed `mb_used` as the dominant predictor, aligns with business logic (Ultra = higher data plan)
- Discussed why Optuna chose `class_weight=None` over `balanced` for a 70/30 split

**Stack:** `scikit-learn` · `Pipeline` · `Optuna` · `SHAP` · `StratifiedKFold`

---

## 07: Bank Customer Churn Prediction

**Business Problem:** Predict whether a bank customer will churn. Target: F1 ≥ 0.59.

**Approach:** Justified imputation decisions with **chi-square statistical testing** (Tenure MCAR confirmed, p = 0.886). Built deep EDA including correlation analysis, 6 density distributions, and **Age × Products interaction heatmap** revealing a 92.6% churn segment. Addressed 80/20 class imbalance with `class_weight='balanced'`. Performed **threshold optimization** with precision-recall trade-off analysis and designed a tiered deployment strategy.

**Results:**
- Random Forest: **F1 = 0.64**, **AUC-ROC = 0.87** (exceeds 0.59 target)
- Threshold tuning: optimized threshold (0.45) improves recall from 70% to 76% while maintaining F1 above target
- Critical finding: customers aged 41-50 with 3+ products churn at **92.6%**, immediate retention target
- Tiered response strategy: urgent (>0.60 probability), proactive (0.40-0.60), monitor (<0.40)

**Stack:** `scikit-learn` · `LogisticRegression` ·  `RandomForestClassifier` · `StandardScaler` · `scipy.stats` · Threshold Optimization

---

## Tech Stack

| Category            | Tools                                                  |
| ------------------- | ------------------------------------------------------ |
| Languages           | Python · SQL                                           |
| Data Manipulation   | pandas · numpy                                         |
| Visualization       | matplotlib · seaborn · plotly                          |
| Machine Learning    | scikit-learn · Optuna                                  |
| Explainability      | SHAP                                                   |
| Statistical Testing | scipy.stats (Levene · t-test · chi-square · Cohen's d) |
| Environment         | Jupyter Notebook                                       |

---

## Getting Started

```bash
# Clone the repository
git clone https://github.com/marianunez-data/ds-intensive-projects.git
cd data-science-foundations

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

# Install all dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook
```

Each project folder contains its notebook and a `data/` subfolder with the required datasets.

---

## Repository Structure

```
data-science-foundations/
├── README.md
├── requirements.txt
├── .gitignore
│
├── 01-music-streaming-analysis/
│   ├── music_streaming_analysis.ipynb
│   └── data/
│
├── 02-instacart-basket-analysis/
│   ├── instacart_basket_analysis.ipynb
│   └── data/
│
├── 03-telecom-plan-comparison/
│   ├── telecom_plan_comparison.ipynb
│   └── data/
│
├── 04-video-game-market-analysis/
│   ├── video_game_market_analysis.ipynb
│   └── data/
│
├── 05-ride-sharing-sql-analysis/
│   ├── ride_sharing_sql_analysis.ipynb
│   └── data/
│
├── 06-mobile-plan-classification/
│   ├── mobile_plan_classification.ipynb
│   └── data/
│
└── 07-bank-churn-prediction/
    ├── bank_churn_prediction.ipynb
    └── data/
```

---

**Maria Camila Gonzalez Nuñez** · [GitHub](https://github.com/marianunez-data) · [LinkedIn](https://www.linkedin.com/in/marianunez-data) · [Portfolio](https://marianunez-data.github.io)
