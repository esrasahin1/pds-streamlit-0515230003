# Beyond the Downloads: Predicting Mobile App Popularity from App Characteristics

## Student Information
- **Student Name:** Esra Şahin
- **Student Number:** 0515230003

## Project Overview
This project investigates whether mobile application characteristics—such as category, size, pricing model, content rating, genre, and minimum supported Android version—can help distinguish highly popular mobile applications from less popular ones using a supervised machine learning classification approach.

The task is formulated as a **binary classification problem**. Rather than predicting exact download counts, the model classifies applications into two distinct popularity groups based on a historical install threshold of 1,000,000 downloads.

**Research Question:**
> "Can an app's characteristics help distinguish applications with one million or more historical installs from those with fewer installs?"

To explore this question, the project combines an exploratory data analysis and preprocessing workflow with a Random Forest classifier delivered through an interactive Streamlit dashboard. Results should be interpreted as patterns learned from a historical snapshot of the mobile app market, demonstrating how pre-download metadata relates to historical install tiers rather than forecasting present-day app performance.

## Dataset Description
- **Dataset:** Google Play Store Apps
- **Source:** [Kaggle – Google Play Store Apps (lava18)](https://www.kaggle.com/datasets/lava18/google-play-store-apps)
- **Original Dataset:** 10,841 rows and 13 columns
- **Cleaned Dataset:** 10,357 rows
- **Modeling Scope:** 7 predictor features and 2 target classes

The dataset contains metadata describing Android applications on the Google Play Store, including application category, file size, free or paid distribution type, price, target audience content rating, genre, minimum required Android version, as well as historical user ratings, review counts, and install tiers.

> **Historical Limitation:**
> This project uses a historical Google Play Store dataset collected around 2018. Although the dataset is not recent, the project investigates a still-relevant question: whether application characteristics can help distinguish apps with different levels of popularity. The results should be interpreted within the context of the historical dataset and should not be considered predictions of current app popularity.

## Target Variable and Predictors
The target variable is **`Popularity`**, derived from the historical `Installs` column using a threshold of **1,000,000 installs**:
- **Popular:** Applications with `1,000,000` or more historical installs
- **Not Popular:** Applications with fewer than `1,000,000` historical installs

Seven application characteristics are used as predictor features:
1. **`Category`:** The primary store category under which the app is listed (e.g., `GAME`, `FAMILY`, `TOOLS`).
2. **`Size`:** The installation package size of the application, standardized to megabytes (MB).
3. **`Type`:** Whether the application is distributed as `Free` or `Paid`.
4. **`Price`:** The listed price of the application in US dollars (`$0.0` for free apps).
5. **`Content Rating`:** The age-appropriateness classification (e.g., `Everyone`, `Teen`, `Mature 17+`).
6. **`Genres`:** The more specific genre or sub-genre label assigned to the application.
7. **`Android Ver`:** The minimum Android operating system version required to run the application.

**Excluded Columns and Leakage Prevention:**
- **`Installs`** is excluded from the predictors because it is directly used to define the `Popularity` target variable.
- **`Reviews`** and **`Rating`** are excluded to avoid potential information leakage, as both reflect post-release user engagement and experience that naturally accumulate alongside popularity.

## Data Cleaning and Pre-processing
Raw store metadata cannot be passed directly to a machine learning model because it contains duplicate entries, malformed values, unit suffixes, and missing entries. Data preparation is handled in `clean_data.py` and `prepare_data.py`, while model-ready transformations are encapsulated in `app.py`.

### 1. Duplicate Removal
Exact duplicate rows present in the raw dataset (`googleplaystore.csv`) are removed using `drop_duplicates()` in `clean_data.py`. Duplicate records can bias frequency counts, distort train/test evaluation if identical apps appear in both splits, and inflate apparent model performance.

### 2. Invalid Record Removal
In the raw dataset, one malformed record has a shifted column structure resulting in a `Rating` value above `5` (which is impossible on Google Play's 1–5 rating scale). `clean_data.py` retains only rows where `Rating` is missing or `<= 5`, reducing the dataset from 10,841 rows to **10,357** valid rows.

### 3. Size Conversion
In `prepare_data.py`, `Size` values are standardized to numeric megabytes (MB): values ending in `M` are parsed directly as floats, values ending in `k` (kilobytes) are divided by `1024` to convert to MB, and `"Varies with device"` or missing entries are converted to `NaN` so they can be handled systematically during imputation.

### 4. Price Conversion
String currency symbols (`$`) are stripped from `Price` in `prepare_data.py` (and verified in `app.py`) so all prices are represented as numeric floating-point values in USD.

### 5. Target Creation
Install strings (such as `"1,000,000+"`) have commas and `+` signs removed and are cast to integers. The binary `Popularity` label is then created as `"Popular"` when `Installs >= 1_000_000` and `"Not Popular"` otherwise.

### 6. Median Imputation
Missing values in numerical features (`Size` and `Price`) are filled using `SimpleImputer(strategy="median")`. Median imputation is preferred over the mean because `Size` and `Price` have skewed distributions with extreme values, and the median is less sensitive to outliers.

### 7. Most-Frequent Imputation
Missing values in categorical features (`Category`, `Type`, `Content Rating`, `Genres`, and `Android Ver`) are filled using `SimpleImputer(strategy="most_frequent")`, replacing missing labels with the most common category observed in the training data.

### 8. One-Hot Encoding
Categorical features are converted into binary numerical indicator columns using `OneHotEncoder(handle_unknown="ignore")`. Setting `handle_unknown="ignore"` ensures that if a previously unseen category appears in the test set or in user input on the prediction form, the encoder produces all-zero indicator columns instead of raising an error.

### 9. StandardScaler
Numerical features (`Size` and `Price`) are standardized using `StandardScaler()` so they have approximately zero mean and unit standard deviation. While tree-based algorithms such as Random Forest do not strictly require feature scaling, `StandardScaler` is included as part of the project's structured numerical preprocessing pipeline to place features on a consistent scale.

### ColumnTransformer and scikit-learn Pipeline
Because numerical and categorical features require different transformations, they are processed through separate sub-pipelines (`numeric_pipeline` and `categorical_pipeline`) and combined using a scikit-learn `ColumnTransformer`. This `preprocessor` is then chained with the classifier inside a single scikit-learn `Pipeline`, ensuring that raw input data undergoes the exact same sequence of transformations during training, evaluation, and interactive prediction.

### Data Leakage Prevention
All preprocessing parameters—median values, most-frequent categories, one-hot category vocabularies, and scaling means/standard deviations—are **fitted exclusively on the training set (`X_train`)** when `model.fit(X_train, y_train)` is called. The test set (`X_test`) is never used to compute these statistics; it is only transformed using the parameters learned from training data. This prevents data leakage and ensures an honest evaluation of generalization performance.

## Machine Learning Model
The project uses a **Random Forest Classifier**, an ensemble learning algorithm that trains multiple decision trees on different bootstrap samples and feature subsets, then aggregates their votes to make a final classification. Random Forest is well suited for tabular datasets containing mixed numerical and one-hot encoded categorical features and can capture non-linear relationships between app characteristics and popularity.

**Model Configuration and Split:**
- **Train/Test Split:** `80%` training set (`8,285` applications) and `20%` held-out test set (`2,072` applications).
- **Reproducibility (`random_state=42`):** Fixes the random seed for both the train/test split and the Random Forest so results remain reproducible across runs.
- **Stratified Split (`stratify=y`):** Preserves the original class proportions (`Popular` vs. `Not Popular`) in both the training and test sets.
- **Ensemble Size (`n_estimators=300`):** Builds 300 decision trees to stabilize predictions.
- **Class Weighting (`class_weight="balanced"`):** Adjusts class weights inversely proportional to class frequencies so the model does not disproportionately favor the majority `Not Popular` class.

**Evaluation Metrics and Held-Out Test Set Results:**
- **Accuracy:** `75.58%` — the proportion of test applications correctly classified by the model.
- **Error Rate:** `24.42%` — the proportion of misclassified test applications, calculated as `1 - accuracy`.

These metrics are computed on the **20% held-out test set** from the historical dataset, alongside a per-class `classification_report` (precision, recall, and F1-score) displayed in the application.

## Feature Importance and Selection
To understand which transformed attributes contribute most to the model's predictions, the application extracts impurity-based `feature_importances_` from the trained `RandomForestClassifier` (fitted on training data only). Features are ranked from highest to lowest importance, allowing inspection of which categories, genres, sizes, prices, or Android versions carry the strongest predictive signal.

Because One-Hot Encoding expands each categorical predictor into multiple binary columns, individual category values appear separately in the ranking. These importance scores reflect **relative predictive contribution** within the trained model and **do not imply causation**. In the Streamlit dashboard, the top 20 features are shown in a table and the top 15 are visualized in a horizontal bar chart.

## Streamlit Application Features
The interactive dashboard (`app.py`) uses a left sidebar navigation menu to switch between six dedicated sections:

1. **Data Overview:** Presents dataset metadata, the Kaggle source link, summary metrics (`10,357` applications, `7` predictors, `2` target classes), a 10-row dataset preview, dataset shape, column data types, numerical summary statistics, predictor/target definitions, and a bar chart of the target class distribution.
2. **Data Visualization:** Displays three exploratory charts in separate rows with interpretations below each: a histogram with KDE of `Size`, a scatter plot of `Size` vs. `Log10(Installs + 1)` colored by `Popularity`, and a box plot of `Log(Price + 1)` by `Popularity`.
3. **Data Pre-processing:** Explains missing-value handling, One-Hot Encoding, and `StandardScaler`; shows missing-value counts before preprocessing, sequential previews of original and transformed training rows, missing-value count after preprocessing (`0`), and a scaling verification table (mean and standard deviation after scaling).
4. **Feature Importance & Selection:** Displays the top 20 most important transformed features in a table, plots the top 15 features in a horizontal bar chart, and explains how to interpret impurity-based importance without inferring causation.
5. **Classification Model:** Summarizes why Random Forest was chosen, the 80/20 stratified split counts, held-out test Accuracy (`75.58%`) and Error Rate (`24.42%`), the full `classification_report` table, and the model configuration parameters.
6. **Make a Prediction:** Provides an interactive form where users select or enter `Category`, `Size`, `Type`, `Price`, `Content Rating`, `Genre`, and `Minimum Android Version`. Submitting the form passes the input through the trained `Pipeline` (applying the exact fitted preprocessing steps and Random Forest model) and displays the predicted class (`Popular` or `Not Popular`) along with class probabilities and a test-performance reference.

## Project Structure
During execution, `app.py` reads `googleplaystore_prepared.csv` directly. The repository contains the following files:

```text
AppPopularityProject/
├── app.py                        # Main Streamlit dashboard application
├── requirements.txt              # Pinned Python package dependencies
├── README.md                     # Project documentation
├── googleplaystore.csv           # Original Kaggle dataset (10,841 rows, 13 columns)
├── googleplaystore_cleaned.csv   # Deduplicated & validated dataset (10,357 rows)
├── googleplaystore_prepared.csv  # Prepared dataset read by app.py at runtime
├── clean_data.py                 # Removes duplicates and invalid Rating > 5 record
├── prepare_data.py               # Converts Size/Price/Installs and creates Popularity target
├── inspect_data.py               # Inspects target distribution and installs summary
└── inspect_target.py             # Verifies target class counts and percentages
```

## Installation and Execution
- **Prerequisites:** Python 3.x installed on your system.
- Ensure `googleplaystore_prepared.csv` is located in the **same directory** as `app.py`.
- Install the pinned dependencies and launch the Streamlit application from the project root folder:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## References
- [Google Play Store Apps Dataset on Kaggle (lava18)](https://www.kaggle.com/datasets/lava18/google-play-store-apps)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [scikit-learn Documentation](https://scikit-learn.org/stable/)

## AI Use Statement
Generative AI tools, including ChatGPT, were used as supporting tools during the development of this project. They assisted with understanding programming concepts, developing and reviewing parts of the Python code, debugging, and preparing project documentation.

The dataset selection, project decisions, implementation review, application testing, and interpretation of results were part of the student's project work. The student reviewed and tested the implementation and is able to explain the main programming concepts, model decisions, and project results.

## Project Links
- **GitHub Repository:** https://github.com/esrasahin1/pds-streamlit-0515230003
- **Live Streamlit App:** https://pds-app-0515230003-t2y6r2y9ahikvg7pkrxfrl.streamlit.app/
