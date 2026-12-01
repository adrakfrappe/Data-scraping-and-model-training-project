[README.md](https://github.com/user-attachments/files/35693113/README.md)
# 🏒 NHL Team Performance Analysis: Web Scraping, Preprocessing & Machine Learning

An end-to-end data science project built for the **Programming for AI** course. It scrapes 20+ seasons of hockey team statistics, builds a clean and leak-free preprocessing pipeline, and trains regression and classification models to predict **how many games a team wins** and **whether a team has a winning season**.

## Project Overview

| | |
|---|---|
| **Data source** | [Scrape This Site: Hockey Teams](https://www.scrapethissite.com/pages/forms/) |
| **Size** | 582 team-seasons, 35 teams, 21 seasons (1990 to 2011) |
| **Task A (Regression)** | Predict `Wins` for a team-season |
| **Task B (Classification)** | Predict `team_status` (1 if `Win % >= 0.5`, else 0) |
| **Tools** | Python, pandas, NumPy, scikit-learn, statsmodels, BeautifulSoup, Matplotlib, Seaborn |

## Repository Structure

```
pai-project/
├── csvs/
│   ├── hockey_raw.csv            # Scraped data, never modified
│   ├── hockey_raw_backup.csv     # Byte-identical backup of the raw data
│   ├── hockey_corruption.csv     # Working data: 5% missing values + target column
│   ├── preprocessed_train.csv    # Cleaned, imputed, scaled, one-hot encoded (432 rows)
│   └── preprocessed_test.csv     # Same preprocessing applied to the test set (150 rows)
├── ipynb/
│   └── hockeyanalysis.ipynb      # Full analysis notebook
└── scrape_metadata.txt           # Source URL, collection date, row count, columns
```

## Workflow

### 1. Web Scraping
- Built a paginated scraper with `requests` and `BeautifulSoup` that keeps requesting pages until one comes back empty.
- Added a 1-second delay between requests to be polite to the server.
- Saved the raw data, a backup copy, and a metadata file (URL, collection timestamp, shape, columns).
- At the end of the notebook, the raw file and backup are compared byte by byte to prove the raw data was never altered.

### 2. Controlled Missing Data
- Created the classification target `team_status` from `Win %`.
- Randomly blanked about 5% of `Goals For`, `Goals Against` and `+ / -` with a fixed seed so results are reproducible.
- The genuine gaps in `OT Losses` (not recorded in early seasons, 38% missing) are kept and documented.

### 3. Exploratory Data Analysis
- Histograms with KDE, boxplots, skewness analysis (log / Yeo-Johnson comparison), IQR outlier detection and a correlation heatmap.
- Outliers were reviewed and kept, since they correspond to real seasons (such as the shortened 1994-95 season).

### 4. Leak-Free Modelling Setup
- **Chronological split:** trained on earlier seasons (432 rows) and tested on later seasons (150 rows), which respects the time order of the data.
- **Leakage prevention:** `Wins`, `Losses`, `OT Losses`, `Win %` and `team_status` were removed from the inputs.
- **Pipelines:** `ColumnTransformer` combining median imputation and `StandardScaler` for numeric features with one-hot encoding for `Team Name`, all fitted on training data only.

### 5. Models and Results

**Regression (predicting `Wins`, test set)**

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **Random Forest** | 2.35 | 3.14 | **0.769** |
| Linear Regression | 2.75 | 3.42 | 0.726 |
| Decision Tree | 2.99 | 3.92 | 0.641 |

**Classification (predicting winning season, test set)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.88 | 0.87 | 0.93 | 0.90 | **0.952** |
| Random Forest | 0.80 | 0.95 | 0.68 | 0.79 | 0.937 |
| Decision Tree | 0.76 | 0.94 | 0.61 | 0.74 | 0.781 |

Evaluation includes confusion matrices, ROC curves, a decision-threshold analysis (0.3 to 0.7), residual plots, actual-vs-predicted plots and Random Forest feature importances.

### 6. Advanced Techniques

**Technique 1: Multicollinearity check (VIF)**
- `+ / -` is exactly `GF - GA` (this holds in 100% of rows), so these columns overlap heavily.
- VIF values were above 9.7 for all three goal features. On the complete raw data they were practically infinite.
- Dropping `+ / -` reduced VIF to about 1.2 and made the linear coefficients easier to interpret, at the cost of only a small change in test error.

**Technique 2: KNN and Iterative imputation**
- Compared median, KNN (k=5) and Iterative (BayesianRidge) imputation inside the model pipelines.
- Iterative imputation had the best average result for both regression RMSE (3.24 vs 3.49 for median) and classification ROC-AUC.
- The best single regression result came from Random Forest with KNN imputation (RMSE 2.80, R² 0.816).

## Key Takeaways
- Goal-based statistics explain most of the variation in season wins; a Random Forest explains about 77% of it on unseen later seasons.
- Logistic Regression ranked winning and non-winning seasons best (ROC-AUC about 0.95), and a simple linear model beat a more complex one on the classification task.
- **Limitation:** goals for and against are end-of-season statistics, so these models explain how goal performance translates into wins rather than forecasting future seasons. A true pre-season forecast would need lagged or rolling features and roster information.

## How to Run

```bash
git clone https://github.com/adrakfrappe/pai-project.git
cd pai-project
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels beautifulsoup4 requests jupyter
jupyter notebook ipynb/hockeyanalysis.ipynb
```

The notebook writes its CSV and metadata files to the current working directory. Run it from the folder where you want them saved, or move them into `csvs/` afterwards.

## Skills Demonstrated
Web scraping · Data cleaning · Missing-data handling · Exploratory data analysis · Feature engineering · Data-leakage prevention · scikit-learn pipelines · Regression and classification · Model evaluation (MAE, RMSE, R², ROC-AUC, F1) · Multicollinearity analysis (VIF) · Advanced imputation (KNN, Iterative)

## Authors
This project was completed as a pair for the **Programming for AI** course by:

- **Muhammad Sharjeel Zubairy**: [LinkedIn](https://www.linkedin.com/in/sharjeel-zubairy/)
- **Muaaz Imran**: [LinkedIn](https://www.linkedin.com/in/muhammad-muaaz-imran-69637337a/)

Repository: [github.com/adrakfrappe/pai-project](https://github.com/adrakfrappe/pai-project)
