# DataPulse — Automated Data Analysis & Visualization Platform

A dynamic, dataset-independent web application built with **Python and Streamlit** that lets you upload any CSV or Excel dataset to automatically explore, assess data quality, clean, analyze, visualize, preprocess, and export results—including a complete **12-section PDF report**.

No column names or analysis results are hardcoded. Every workflow adapts dynamically to the structure, types, missingness, and distributions of your uploaded dataset.

---

## Features

### Core Sections
1. **Overview Dashboard**
   - Total rows & columns, numerical/categorical/datetime/boolean breakdown, missing values (count & %), duplicate rows, IQR outliers, memory usage, and overall Data Quality Score (0–100).
   - Quality gauge, column-type donut chart, missingness bar chart, interactive distribution & frequency previews, and statistical summary tables.
2. **Data Explorer**
   - Upload CSV (auto-encoding + configurable delimiter) and Excel (`.xlsx`, `.xlsm`, multi-sheet selector).
   - Preview head, tail, or random samples; search/filter columns; quick `describe()` table.
   - Automatic semantic type detection with misclassified/mixed column warnings and **manual type overrides**.
   - Single-column inspector and **global interactive multi-column filtering** (numerical ranges, categorical multi-select, boolean filters, datetime date ranges, null inclusion toggles).
3. **Data Cleaning**
   - Missing value detection and configurable handling: Mean, Median, Mode, Constant replacement, Drop Rows, or Drop Columns.
   - Full-row or subset duplicate detection and removal.
   - Safe column data type conversion (`numeric`, `integer`, `float`, `datetime`, `boolean`, `categorical`, `string`).
   - IQR outlier detection with selectable **Cap (Winsorize)**, **Remove**, or **Keep** actions and adjustable IQR multiplier.
   - Non-destructive working copy, before-and-after comparison table, structured audit log, and one-click reset to the untouched original dataset.
4. **Exploratory Data Analysis (EDA)**
   - Numerical descriptive statistics (mean, median, mode, std dev, variance, min, max, Q1, Q3, IQR, skewness, kurtosis, custom percentiles).
   - Categorical & boolean summary tables and frequency distributions (with cumulative %).
   - Dynamic Group-By and multi-aggregation builder.
   - Correlation matrix & heatmap (`pearson`, `spearman`, `kendall`) with strongest-pair ranking.
   - Automated Bivariate Relationship Explorer (Pearson/Spearman for num×num, Kruskal-Wallis for num×cat, Chi-Square/Cramér's V for cat×cat, monthly trends for datetime×num).
5. **Visualization Studio**
   - All 7 interactive Plotly chart types: **Histogram, Bar Chart, Pie Chart, Box Plot, Scatter Plot (with optional linear trendline), Line Chart, Correlation Heatmap**.
   - Dynamic axis selection, color grouping, aggregation controls, custom titles/labels, and color palettes.
   - Input validation prevents incompatible chart/column combinations.
   - Export as **interactive HTML**, **high-DPI PNG** (rendered cleanly via Matplotlib/Seaborn without requiring a browser binary), or **pin directly to the PDF report**.
6. **Data Preprocessing**
   - Missing value imputation (`mean`, `median`, `most_frequent`, `constant`).
   - `LabelEncoder` and cardinality-guarded One-Hot Encoding.
   - `StandardScaler` and `MinMaxScaler` strictly restricted to numerical columns.
   - Preserves both the original upload and cleaned copy; displays preprocessing audit log and preview.
7. **Export & Download Center**
   - Cleaned/filtered dataset as **CSV** and multi-sheet **Excel (`.xlsx`)**.
   - Preprocessed dataset as **CSV** and **Excel**.
   - **Markdown analysis summary report (`.md`)**.
   - Pinned chart **PNG** downloads.
   - **Complete 12-Section PDF Analysis Report** generated via ReportLab with styled tables, KPI banner, embedded charts, audit logs, and recommendations.

### Bonus Features Implemented
- **Automatic Data Quality Report** (weighted 0–100 score across Completeness, Uniqueness, Type Consistency, Outlier Health, and Schema Health + prioritized recommendations).
- **Professional PDF Report Generation** (all 12 required sections).
- **Advanced Interactive Filtering** (numerical, categorical, datetime, boolean combined filters).
- **Automatic Data Type Detection & Manual Overrides** (detects currency/numeric strings, date strings, boolean text, binary 0/1 flags, and mixed columns).
- **Comprehensive Error Handling** (empty files, unsupported formats, corrupted Excel/CSV files, invalid type conversions, incompatible visualizations, scaling non-numeric columns).
- **Modular Architecture** separating Streamlit UI pages from core data processing modules.

---

## Project Architecture

```text
automated_data_analysis/
├── app.py                        # Main entry point, CSS theme, sidebar nav, upload & session state
├── requirements.txt              # Python dependencies
├── README.md                     # Documentation
├── .streamlit/
│   └── config.toml               # Clean analytics theme & sidebar config
├── assets/
│   └── styles.css                # Custom KPI cards, badges, headers, empty states
├── modules/
│   ├── __init__.py
│   ├── utils.py                  # Formatting, session state, caching fingerprints, UI helpers
│   ├── data_loader.py            # CSV/Excel loading, auto type detection, sample demo generators
│   ├── data_quality.py           # Automated quality assessment, IQR outliers, recommendations
│   ├── data_cleaning.py          # Missing values, duplicates, type conversion, outlier handling
│   ├── filtering.py              # Dynamic multi-column filtering engine
│   ├── data_analysis.py          # Descriptive stats, freq dist, group-by, correlations, tests
│   ├── visualizations.py         # Plotly interactive builders + Matplotlib/Seaborn PNG renderers
│   ├── preprocessing.py          # Imputation, Label/One-Hot encoding, Standard/MinMax scaling
│   ├── export.py                 # CSV, Excel, Plotly HTML, Markdown report exporters
│   └── report_generator.py       # 12-section ReportLab PDF generator
├── pages/
│   ├── __init__.py
│   ├── dashboard.py
│   ├── data_explorer.py
│   ├── data_cleaning.py
│   ├── eda.py
│   ├── visualization.py
│   ├── preprocessing.py
│   └── export.py
└── tests/
    ├── __init__.py
    └── test_platform.py          # Pytest suite covering 7 dataset scenarios & edge cases
```

---

## Installation & Running Locally

### 1. Prerequisites
- Python **3.10+** (tested on Python 3.13 on Windows)

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit Application
```bash
streamlit run app.py
```
On Windows with the Python launcher:
```powershell
py -3.13 -m streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

### 4. Try Immediately (No File Required)
Two completely different built-in demo datasets are available inside the sidebar under **Try a sample dataset**:
- **Load Retail Sales Demo** — orders, dates, regions, categories, revenue, profit, ratings, returns, missing values, duplicates, and outliers.
- **Load Developer Survey Demo** — synthetic developer survey-style dataset with countries, ages, years coding, roles, salaries, AI usage, job satisfaction, missing values, outliers, and duplicates.

---

## Testing

Run the automated test suite:
```bash
pytest -v
```
Tests verify:
1. Synthetic Developer Survey dataset end-to-end (type detection, quality, cleaning, immutability, EDA, correlations, PDF report).
2. Independent Retail Sales dataset (CSV & Excel round-trips).
3. Missing value strategies (mean, median, mode, constant, drop rows, drop columns, invalid constant rejection).
4. Duplicate detection and removal (full row & subset).
5. Outlier IQR detection and handling (`keep`, `cap`, `remove`).
6. Datetime detection, conversion, combined dynamic filtering, and temporal trend analysis.
7. Mixed data types (`$1,200.50` strings, `Yes/No` booleans, constant columns) and ML preprocessing (`LabelEncoder`, `OneHotEncoder`, `StandardScaler`, `MinMaxScaler`, categorical scaling guard).
8. All 7 Plotly & static PNG chart builders plus invalid chart validation.
9. Loader error handling (unsupported extension, empty file, headers-only CSV, corrupted XLSX).
10. Group-by aggregations and Markdown report export.

> **Note on the Stack Overflow Developer Survey 2026 dataset:** No dataset file was attached in the workspace, so the test suite and demo loader use a clearly labeled synthetic developer-survey-style dataset (`generate_sample_survey_dataset`) alongside a completely different retail dataset. You can upload the actual Stack Overflow Developer Survey CSV directly through the sidebar uploader without modifying any code.

---

## Technology Stack
- **UI:** Streamlit
- **Data Manipulation:** Pandas, NumPy
- **Interactive Charts:** Plotly
- **Static Charts / PDF Images:** Matplotlib, Seaborn
- **Machine Learning Preprocessing:** Scikit-learn
- **Statistical Tests:** SciPy
- **Excel Support:** OpenPyXL
- **PDF Generation:** ReportLab
- **Encoding Detection:** Chardet
- **Testing:** Pytest
