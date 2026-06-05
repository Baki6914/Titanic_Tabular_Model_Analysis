import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from pytorch_tabnet.tab_model import TabNetClassifier


# =========================================================
# Page Configuration
# =========================================================
st.set_page_config(
    page_title="Titanic Tabular Model Analysis",
    page_icon="🚢",
    layout="wide"
)

PROJECT_ROOT = Path(__file__).parent

DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"
MODELS_DIR = OUTPUT_DIR / "models"

EDA_FIGURES_DIR = FIGURES_DIR / "eda"
FEATURE_FIGURES_DIR = FIGURES_DIR / "feature_engineering"
PERFORMANCE_FIGURES_DIR = FIGURES_DIR / "model_performance"
EXPLAINABILITY_FIGURES_DIR = FIGURES_DIR / "explainability"
CALIBRATION_FIGURES_DIR = FIGURES_DIR / "calibration"
TABNET_FIGURES_DIR = FIGURES_DIR / "tabnet"


# =========================================================
# Helper Functions
# =========================================================
@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource
def load_joblib(path: Path):
    return joblib.load(path)


@st.cache_resource
def load_tabnet_model(path: Path):
    model = TabNetClassifier()
    model.load_model(str(path))
    return model


def make_metric_table(df: pd.DataFrame, metric_columns):
    display_df = df.copy()
    for col in metric_columns:
        if col in display_df.columns:
            display_df[col] = display_df[col].round(4)
    return display_df


def prediction_label(value: int) -> str:
    return "Survived" if int(value) == 1 else "Not Survived"


def find_figure(filename: str, preferred_dir: Path | None = None) -> Path | None:
    """
    Tries to find a figure first in the preferred directory,
    then recursively under outputs/figures.
    """
    if preferred_dir is not None:
        candidate = preferred_dir / filename
        if candidate.exists():
            return candidate

    matches = list(FIGURES_DIR.rglob(filename))
    if matches:
        return matches[0]

    return None


def show_image(filename: str, preferred_dir: Path | None = None, caption: str | None = None):
    path = find_figure(filename, preferred_dir)

    if path is not None:
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.warning(f"Figure not found: {filename}")


def show_first_available_image(candidates, caption=None):
    """
    Useful when a figure may have been saved with slightly different names.
    """
    for filename, folder in candidates:
        path = find_figure(filename, folder)
        if path is not None:
            st.image(str(path), caption=caption, use_container_width=True)
            return

    st.warning("None of the expected figure files were found.")


def model_file_name(model_name: str) -> str:
    return model_name.lower().replace(" ", "_") + "_pipeline.pkl"


# =========================================================
# Load Artifacts
# =========================================================
with open(MODELS_DIR / "feature_config.json", "r") as f:
    feature_config = json.load(f)

engineered_features = feature_config["engineered_features"]
best_tabnet_threshold = float(feature_config["best_tabnet_threshold"])

train_df = load_csv(DATA_DIR / "train.csv")
test_df = load_csv(DATA_DIR / "test.csv")

cv_results = load_csv(TABLES_DIR / "final_cross_validation_summary.csv")
validation_results = load_csv(TABLES_DIR / "final_validation_results_with_tabnet.csv")
brier_results = load_csv(TABLES_DIR / "brier_confidence_analysis_with_tabnet.csv")
threshold_results = load_csv(TABLES_DIR / "tabnet_threshold_analysis.csv")
key_findings = load_csv(TABLES_DIR / "key_findings_summary.csv")
validation_passengers = load_csv(TABLES_DIR / "validation_passengers.csv")

# Models used for live instance-level diagnosis.
# Gradient Boosting remains in CV comparison, but it was not used in final inference.
inference_model_names = [
    "Logistic Regression",
    "Random Forest",
    "XGBoost",
    "MLP"
]

sklearn_models = {}
for model_name in inference_model_names:
    path = MODELS_DIR / model_file_name(model_name)
    if path.exists():
        sklearn_models[model_name] = load_joblib(path)

tabnet_model = load_tabnet_model(MODELS_DIR / "tabnet_model.zip")
tabnet_preprocessor = load_joblib(MODELS_DIR / "tabnet_preprocessor.pkl")


# =========================================================
# Header
# =========================================================
st.title("🚢 Titanic Tabular Model Analysis Dashboard")

st.markdown(
    """
This dashboard presents an experimental analysis of the Titanic Kaggle dataset as a **small-scale tabular classification problem**.

The project investigates:

- exploratory data analysis,
- preprocessing and feature engineering,
- classical ML vs neural network model comparison,
- cross-validation stability,
- reliability and calibration,
- explainability,
- and interactive model-level / passenger-level diagnosis.

The purpose is not only to show model outputs, but also to explain **why each analysis was performed and what conclusion was obtained**.
"""
)


# =========================================================
# Tabs
# =========================================================
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "1. EDA",
    "2. Preprocessing & Feature Engineering",
    "3. Model Design & Metrics",
    "4. Cross-Validation",
    "5. Reliability & Calibration",
    "6. Explainability",
    "7. Interactive Diagnosis",
    "8. Conclusions"
])


# =========================================================
# Tab 1: EDA
# =========================================================
with tab1:
    st.header("1. Exploratory Data Analysis")

    st.markdown(
        """
### Purpose
Before building models, the dataset must be understood.

### Questions
- What is the survived / not survived distribution?
- How does survival rate change by sex?
- How does passenger class affect survival?
- How is age distributed among survived and not survived passengers?
- Which columns contain missing values?

### Method
Basic visual analysis was performed using count plots, bar plots, histograms, and missing value analysis.

### Main Finding
Female passengers and first-class passengers had higher survival rates.  
The `Cabin` and `Age` columns contained important missing values.  
These observations motivated preprocessing and feature engineering decisions.
"""
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Training rows", train_df.shape[0])
    col2.metric("Training columns", train_df.shape[1])
    col3.metric("Test rows", test_df.shape[0])

    st.subheader("Sample training data")
    st.dataframe(train_df.head(), use_container_width=True)

    st.subheader("EDA figures")

    col1, col2 = st.columns(2)

    with col1:
        show_image("survival_distribution.png", EDA_FIGURES_DIR, "Survival class distribution")
        show_image("survival_rate_by_sex.png", EDA_FIGURES_DIR, "Survival rate by sex")

    with col2:
        show_image("survival_rate_by_pclass.png", EDA_FIGURES_DIR, "Survival rate by passenger class")
        show_image("missing_values_train.png", EDA_FIGURES_DIR, "Missing values in training data")

    show_image("age_distribution_by_survival.png", EDA_FIGURES_DIR, "Age distribution by survival")


# =========================================================
# Tab 2: Preprocessing & Feature Engineering
# =========================================================
with tab2:
    st.header("2. Preprocessing & Feature Engineering")

    st.markdown(
        """
## Preprocessing

### Purpose
Machine learning models cannot directly use missing values or raw text categories.  
Therefore, the dataset was converted into a clean numerical format.

### Applied steps
- Missing numerical values such as `Age` and `Fare` were filled using median imputation.
- Missing categorical values such as `Embarked` were filled using the most frequent category.
- Categorical variables were converted using one-hot encoding.
- Numerical variables were standardized.

### Why this matters
Preprocessing ensures that all models receive consistent input and prevents data leakage by fitting transformations only on training data.
"""
    )

    st.info(
        "The preprocessing pipeline was implemented using scikit-learn ColumnTransformer and Pipeline."
    )

    st.divider()

    st.markdown(
        """
## Feature Engineering

### Purpose
Feature engineering creates more meaningful variables from existing raw columns.

| New Feature | Source | Meaning |
|---|---|---|
| `Title` | `Name` | Passenger title such as Mr, Mrs, Miss, Master |
| `FamilySize` | `SibSp + Parch + 1` | Family size on board |
| `IsAlone` | `FamilySize == 1` | Whether the passenger travelled alone |
| `CabinKnown` | `Cabin` missing or not | Whether cabin information is available |
| `AgeBin` | `Age` | Age group |
| `FareBin` | `Fare` | Fare group |

### Research Question
Does feature engineering improve model performance compared to raw features?

### Main Finding
Feature engineering improved most models, especially Logistic Regression, XGBoost, Gradient Boosting, and MLP.  
Random Forest changed only slightly, while TabNet showed a metric-dependent behavior: raw features gave slightly higher ROC-AUC, but engineered features improved recall and F1-score.
"""
    )

    st.subheader("Feature engineering evidence")

    col1, col2 = st.columns(2)

    with col1:
        show_image("survival_rate_by_title.png", FEATURE_FIGURES_DIR, "Survival rate by title")
        show_image("survival_rate_by_isalone.png", FEATURE_FIGURES_DIR, "Survival rate by IsAlone")

    with col2:
        show_image("survival_rate_by_family_size.png", FEATURE_FIGURES_DIR, "Survival rate by family size")
        show_image("survival_rate_by_cabinknown.png", FEATURE_FIGURES_DIR, "Survival rate by CabinKnown")

    st.subheader("Raw vs engineered comparison")

    col1, col2 = st.columns(2)

    with col1:
        show_image(
            "cv_model_comparison_roc_auc_with_tabnet.png",
            PERFORMANCE_FIGURES_DIR,
            "ROC-AUC comparison"
        )

    with col2:
        show_image(
            "cv_model_comparison_f1_with_tabnet.png",
            PERFORMANCE_FIGURES_DIR,
            "F1-score comparison"
        )

    st.markdown(
    """
### Interpretation by Model

Feature engineering did not affect all models in the same way.  
The effect depends on both the model type and the evaluation metric.

| Model | Effect of Feature Engineering |
|---|---|
| **Logistic Regression** | Improved clearly. Since Logistic Regression is a linear model, engineered features such as `Title`, `FamilySize`, and `CabinKnown` helped represent useful patterns more explicitly. |
| **XGBoost** | Improved performance and achieved the best overall cross-validation ROC-AUC. This shows that engineered features also helped a strong tabular boosting model. |
| **Gradient Boosting** | Improved with engineered features, supporting the idea that additional meaningful representations benefit boosting-based models. |
| **MLP** | Improved compared to raw features, but still remained weaker than classical tabular models. This suggests that a standard neural network is not automatically superior on small tabular datasets. |
| **Random Forest** | Changed only slightly. Random Forest can already capture some non-linear relations from raw features, so the gain from feature engineering was limited. |
| **TabNet** | Raw features produced slightly higher ROC-AUC, but engineered features improved recall and F1-score. This means engineered features helped TabNet make more balanced class decisions, even if raw features ranked examples slightly better. |

### Overall Conclusion
Feature engineering generally improved model behavior, especially for Logistic Regression, XGBoost, Gradient Boosting, and MLP.  
However, the effect was not uniform across all models. Therefore, feature engineering should be evaluated using multiple metrics such as ROC-AUC, F1-score, and recall instead of relying on a single score.
"""
)


# =========================================================
# Tab 3: Model Design & Metrics
# =========================================================
with tab3:
    st.header("3. Model Design & Evaluation Metrics")

    st.markdown(
        """
This section explains **why the selected models and metrics were used**.  
The goal is to make the experimental design clear before presenting the results.
"""
    )

    # -----------------------------------------------------
    # 1. Research purpose
    # -----------------------------------------------------
    st.subheader("1. Purpose of the Experiment")

    st.markdown(
        """
### Main Research Goal
The project compares **classical machine learning models** and **neural network-based tabular models**
on a small tabular classification dataset.

### Core Questions
- Do engineered features improve model performance compared to raw features?
- Do neural network models outperform classical tabular models?
- Is the highest-performing model also the most reliable?
- Can explainability methods show whether the models learn meaningful patterns?
"""
    )

    st.info(
        "This design allows the project to go beyond simple accuracy comparison. "
        "Models are evaluated in terms of performance, reliability, explainability, and feature engineering impact."
    )

    st.divider()

    # -----------------------------------------------------
    # 2. Experimental pipeline diagram
    # -----------------------------------------------------
    st.subheader("2. Experimental Pipeline")

    pipeline_df = pd.DataFrame([
        {
            "Stage": "1. EDA",
            "Purpose": "Understand survival patterns and missing values",
            "Output": "EDA figures"
        },
        {
            "Stage": "2. Preprocessing",
            "Purpose": "Convert raw data into clean numerical model input",
            "Output": "Imputed, encoded, scaled features"
        },
        {
            "Stage": "3. Feature Engineering",
            "Purpose": "Create meaningful features from raw columns",
            "Output": "Raw vs Engineered feature sets"
        },
        {
            "Stage": "4. Model Training",
            "Purpose": "Compare classical ML and NN-based models",
            "Output": "Trained models"
        },
        {
            "Stage": "5. Evaluation",
            "Purpose": "Measure performance and reliability",
            "Output": "Accuracy, F1, ROC-AUC, Brier Score"
        },
        {
            "Stage": "6. Explainability",
            "Purpose": "Understand model decisions",
            "Output": "Coefficients, feature importance, SHAP, TabNet importance"
        }
    ])

    st.dataframe(pipeline_df, use_container_width=True, hide_index=True)

    st.markdown(
        """
### Interpretation
The experiment is designed as a full analysis pipeline:  
first the dataset is understood, then transformed, then models are trained and evaluated using multiple perspectives.
"""
    )

    st.divider()

    # -----------------------------------------------------
    # 3. Model groups
    # -----------------------------------------------------
    st.subheader("3. Model Groups and Roles")

    model_design_df = pd.DataFrame([
        {
            "Model": "Logistic Regression",
            "Model Family": "Classical ML",
            "Role in Experiment": "Simple and interpretable baseline",
            "Why Included?": "Shows how far a simple linear model can go with good features."
        },
        {
            "Model": "Random Forest",
            "Model Family": "Classical ML / Tree-based",
            "Role in Experiment": "Non-linear baseline",
            "Why Included?": "Tests whether tree ensembles can capture non-linear tabular relationships."
        },
        {
            "Model": "Gradient Boosting",
            "Model Family": "Classical ML / Boosting",
            "Role in Experiment": "Boosting baseline",
            "Why Included?": "Provides a classical boosting comparison before XGBoost."
        },
        {
            "Model": "XGBoost",
            "Model Family": "Strong Tabular ML",
            "Role in Experiment": "Strong classical tabular model",
            "Why Included?": "Often performs very well on structured tabular datasets."
        },
        {
            "Model": "MLP",
            "Model Family": "Neural Network",
            "Role in Experiment": "Standard NN baseline",
            "Why Included?": "Tests whether a basic perceptron-based neural network is suitable."
        },
        {
            "Model": "TabNet",
            "Model Family": "Tabular Neural Network",
            "Role in Experiment": "Modern tabular NN",
            "Why Included?": "Designed for tabular data and provides feature importance through attention."
        }
    ])

    st.dataframe(model_design_df, use_container_width=True, hide_index=True)

    st.markdown(
        """
### Design Decision
The models were not selected randomly.  
They represent a progression from simple classical baselines to stronger tree-based models and neural-network-based tabular models.
"""
    )

    # Visual grouping using columns
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            """
### Classical Baselines
- Logistic Regression
- Random Forest

**Purpose:**  
Check whether simple or tree-based classical models already perform strongly.
"""
        )

    with col2:
        st.markdown(
            """
### Strong Tabular ML
- Gradient Boosting
- XGBoost

**Purpose:**  
Test high-performing tabular boosting approaches.
"""
        )

    with col3:
        st.markdown(
            """
### Neural Models
- MLP
- TabNet

**Purpose:**  
Compare a standard NN with a tabular-specific NN.
"""
        )

    st.divider()

    # -----------------------------------------------------
    # 4. Feature set design
    # -----------------------------------------------------
    st.subheader("4. Feature Set Design")

    feature_set_df = pd.DataFrame([
        {
            "Feature Set": "Raw Features",
            "Included Information": "Pclass, Sex, Age, SibSp, Parch, Fare, Embarked",
            "Purpose": "Baseline representation using original useful columns"
        },
        {
            "Feature Set": "Engineered Features",
            "Included Information": "Raw features + Title, FamilySize, IsAlone, CabinKnown, AgeBin, FareBin",
            "Purpose": "Test whether meaningful derived variables improve model behavior"
        }
    ])

    st.dataframe(feature_set_df, use_container_width=True, hide_index=True)

    st.success(
        "Main comparison: each applicable model is evaluated on Raw and Engineered feature sets to measure the effect of feature engineering."
    )

    st.divider()

    # -----------------------------------------------------
    # 5. Metrics and interpretation
    # -----------------------------------------------------
    st.subheader("5. Evaluation Metrics and Their Roles")

    metrics_df = pd.DataFrame([
        {
            "Metric": "Accuracy",
            "What It Measures": "Overall correct prediction ratio",
            "Why It Matters": "Gives a general success rate, but can hide class-specific errors."
        },
        {
            "Metric": "Precision",
            "What It Measures": "When the model predicts Survived, how often it is correct",
            "Why It Matters": "Important for understanding false positives."
        },
        {
            "Metric": "Recall",
            "What It Measures": "How many truly survived passengers are detected",
            "Why It Matters": "Important because missing survived passengers lowers positive-class detection."
        },
        {
            "Metric": "F1-score",
            "What It Measures": "Balance between precision and recall",
            "Why It Matters": "Useful when accuracy alone is not enough."
        },
        {
            "Metric": "ROC-AUC",
            "What It Measures": "How well the model ranks survived vs not survived passengers",
            "Why It Matters": "Shows discrimination ability independent of a fixed threshold."
        },
        {
            "Metric": "Brier Score",
            "What It Measures": "Error of predicted probabilities",
            "Why It Matters": "Shows whether probability estimates are reliable."
        }
    ])

    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    st.markdown(
        """
### Key Metric Logic
- **ROC-AUC** tells whether a model can separate classes well.
- **F1 and Recall** show how good the final class decisions are.
- **Brier Score** shows whether the predicted probabilities are trustworthy.

This is why the project does not select the best model using only one metric.
"""
    )

    st.divider()

    # -----------------------------------------------------
    # 6. Expected evidence from each analysis
    # -----------------------------------------------------
    st.subheader("6. What Each Analysis Is Expected to Prove")

    evidence_df = pd.DataFrame([
        {
            "Analysis": "EDA",
            "Question Answered": "Which variables appear related to survival?",
            "Expected Evidence": "Sex, Pclass, Age, Fare, Cabin missingness patterns"
        },
        {
            "Analysis": "Feature Engineering",
            "Question Answered": "Do derived features improve model behavior?",
            "Expected Evidence": "Raw vs Engineered comparison"
        },
        {
            "Analysis": "Cross-Validation",
            "Question Answered": "Which models generalize better on a small dataset?",
            "Expected Evidence": "Mean and standard deviation across folds"
        },
        {
            "Analysis": "Reliability",
            "Question Answered": "Are predicted probabilities trustworthy?",
            "Expected Evidence": "Brier Score, confidence gap, calibration curve"
        },
        {
            "Analysis": "Explainability",
            "Question Answered": "Which features drive the predictions?",
            "Expected Evidence": "Coefficients, feature importance, SHAP, TabNet importance"
        },
        {
            "Analysis": "Interactive Diagnosis",
            "Question Answered": "How do models behave at model-level and instance-level?",
            "Expected Evidence": "Dynamic model metrics and passenger-level probability comparison"
        }
    ])

    st.dataframe(evidence_df, use_container_width=True, hide_index=True)

    st.divider()

    # -----------------------------------------------------
    # 7. Final design conclusion
    # -----------------------------------------------------
    st.subheader("Design Conclusion")

    st.success(
        """
The experiment is designed to evaluate models from multiple angles:
feature representation, model family, cross-validation stability, reliability, and explainability.

Therefore, the project does not simply ask:
"Which model has the highest accuracy?"

Instead, it asks:
"Which model behaves better, more reliably, and more interpretably on a small tabular dataset?"
"""
    )


# =========================================================
# Tab 4: Cross-Validation
# =========================================================
with tab4:
    st.header("4. Cross-Validation Model Comparison")

    st.markdown(
        """
### Purpose
The Titanic dataset is small. A single train-validation split may be misleading.  
Therefore, stratified 5-fold cross-validation was used.

### Method
The dataset was divided into 5 folds.  
Each time, 4 folds were used for training and 1 fold was used for validation.  
The final score is the average of 5 validation results.

### Main Findings
- XGBoost achieved the strongest overall ROC-AUC.
- TabNet outperformed MLP, showing that tabular-specific neural networks can be better than a standard MLP.
- However, TabNet did not surpass the strongest boosting models.
- Feature engineering generally improved results, but the effect depended on the metric and model.
"""
    )

    st.subheader("Cross-validation results")

    metric_cols = [
        "Accuracy Mean", "Accuracy Std", "Precision Mean", "Recall Mean",
        "F1 Mean", "ROC-AUC Mean", "ROC-AUC Std"
    ]

    st.dataframe(
        make_metric_table(cv_results, metric_cols),
        use_container_width=True
    )

    st.subheader("Cross-validation comparison figures")

    col1, col2 = st.columns(2)

    with col1:
        show_image(
            "cv_model_comparison_roc_auc_with_tabnet.png",
            PERFORMANCE_FIGURES_DIR,
            "ROC-AUC comparison"
        )

    with col2:
        show_image(
            "cv_model_comparison_f1_with_tabnet.png",
            PERFORMANCE_FIGURES_DIR,
            "F1-score comparison"
        )

    show_image(
        "cv_model_comparison_recall_with_tabnet.png",
        PERFORMANCE_FIGURES_DIR,
        "Recall comparison"
    )

    st.markdown(
        """
### Interpretation
ROC-AUC measures ranking ability, while F1 and recall are threshold-dependent classification metrics.  
This distinction is important because some models can rank examples well but still have weaker recall at the default threshold.
"""
    )

    st.subheader("Final validation results")
    st.dataframe(
        make_metric_table(
            validation_results,
            ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Brier Score"]
        ),
        use_container_width=True
    )


# =========================================================
# Tab 5: Reliability & Calibration
# =========================================================
with tab5:
    st.header("5. Reliability and Calibration Analysis")

    st.markdown(
        """
### Purpose
A model can have high performance but poorly calibrated probabilities.  
This section evaluates whether the predicted probabilities are trustworthy.

### Method
- Brier Score
- Calibration curve
- Confidence comparison for correct vs incorrect predictions

### Main Finding
Logistic Regression produced the best Brier Score on the fixed validation split.  
MLP produced high confidence even when wrong, suggesting weaker reliability.  
TabNet was more reliable than MLP but did not beat Logistic Regression.
"""
    )

    st.subheader("Brier and confidence analysis")
    st.dataframe(
        make_metric_table(
            brier_results,
            [
                "Brier Score",
                "Mean Confidence Correct",
                "Mean Confidence Incorrect",
                "Confidence Gap"
            ]
        ),
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    with col1:
        show_first_available_image(
            [
                ("calibration_curves_selected_models_5bins.png", CALIBRATION_FIGURES_DIR),
                ("calibration_curves_selected_models.png", CALIBRATION_FIGURES_DIR),
            ],
            "Calibration curves"
        )

    with col2:
        show_first_available_image(
            [
                ("brier_score_comparison_with_tabnet.png", CALIBRATION_FIGURES_DIR),
                ("brier_score_comparison.png", CALIBRATION_FIGURES_DIR),
            ],
            "Brier score comparison"
        )

        show_first_available_image(
            [
                ("confidence_gap_comparison_with_tabnet.png", CALIBRATION_FIGURES_DIR),
                ("confidence_gap_comparison.png", CALIBRATION_FIGURES_DIR),
            ],
            "Confidence gap comparison"
        )

    st.markdown(
        """
### Interpretation
The best ROC-AUC model is not necessarily the most reliable probability estimator.  
This is why Brier Score and calibration analysis were included in addition to standard classification metrics.
"""
    )


# =========================================================
# Tab 6: Explainability
# =========================================================
with tab6:
    st.header("6. Explainability Analysis")

    st.markdown(
        """
### Purpose
This step investigates why the models make their predictions.

### Methods
- Logistic Regression: coefficient analysis
- Random Forest / XGBoost: feature importance
- XGBoost: SHAP summary analysis
- TabNet: attention-based feature importance

### Main Finding
Different model families repeatedly emphasized similar feature groups:
`Sex`, `Title`, `Pclass`, `CabinKnown`, `Fare`, `Age`, and `FamilySize`.

This consistency suggests that the models learned meaningful survival patterns rather than arbitrary noise.
"""
    )

    selected_explainability = st.selectbox(
        "Select explanation view",
        [
            "Logistic Regression coefficients",
            "Random Forest feature importance",
            "XGBoost feature importance",
            "XGBoost SHAP",
            "TabNet feature importance"
        ]
    )

    if selected_explainability == "Logistic Regression coefficients":
        show_image(
            "logistic_regression_coefficients.png",
            EXPLAINABILITY_FIGURES_DIR,
            "Logistic Regression coefficient analysis"
        )

    elif selected_explainability == "Random Forest feature importance":
        show_image(
            "feature_importance_random_forest.png",
            EXPLAINABILITY_FIGURES_DIR,
            "Random Forest feature importance"
        )

    elif selected_explainability == "XGBoost feature importance":
        show_image(
            "feature_importance_xgboost.png",
            EXPLAINABILITY_FIGURES_DIR,
            "XGBoost feature importance"
        )

    elif selected_explainability == "XGBoost SHAP":
        show_image(
            "shap_summary_xgboost.png",
            EXPLAINABILITY_FIGURES_DIR,
            "XGBoost SHAP summary"
        )

    elif selected_explainability == "TabNet feature importance":
        show_image(
            "tabnet_feature_importance.png",
            TABNET_FIGURES_DIR,
            "TabNet feature importance"
        )


# =========================================================
# Tab 7: Interactive Diagnosis
# =========================================================
with tab7:
    st.header("7. Interactive Model Diagnosis")

    st.markdown(
        """
### Purpose
This page allows dynamic inspection of the project results.

It has two modes:

1. **Model-focused diagnosis**: inspect performance, reliability, and explainability for a selected model.
2. **Passenger-focused diagnosis**: select a real validation passenger and compare model predictions on the same instance.

A single passenger example does not prove model quality.  
Overall conclusions are based on cross-validation, reliability, and explainability analyses.
"""
    )

    diagnosis_mode = st.radio(
        "Select diagnosis mode",
        ["Model-focused diagnosis", "Passenger-focused diagnosis"],
        horizontal=True
    )

    available_models = [
        "Logistic Regression",
        "Random Forest",
        "XGBoost",
        "MLP",
        "TabNet"
    ]

    if diagnosis_mode == "Model-focused diagnosis":
        selected_model = st.selectbox(
            "Select a model",
            available_models
        )

        st.subheader(f"Diagnosis for {selected_model}")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Performance")

            perf_row = validation_results[
                validation_results["Model"] == selected_model
            ]

            if not perf_row.empty:
                st.dataframe(
                    make_metric_table(
                        perf_row[["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Brier Score"]],
                        ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Brier Score"]
                    ),
                    use_container_width=True
                )

                st.metric("ROC-AUC", f"{float(perf_row['ROC-AUC'].iloc[0]):.4f}")
                st.metric("F1-score", f"{float(perf_row['F1'].iloc[0]):.4f}")
            else:
                st.warning("Performance result not found for this model.")

        with col2:
            st.markdown("### Reliability")

            reliability_row = brier_results[
                brier_results["Model"] == selected_model
            ]

            if not reliability_row.empty:
                st.dataframe(
                    make_metric_table(
                        reliability_row[
                            [
                                "Brier Score",
                                "Mean Confidence Correct",
                                "Mean Confidence Incorrect",
                                "Confidence Gap"
                            ]
                        ],
                        [
                            "Brier Score",
                            "Mean Confidence Correct",
                            "Mean Confidence Incorrect",
                            "Confidence Gap"
                        ]
                    ),
                    use_container_width=True
                )

                st.metric(
                    "Brier Score",
                    f"{float(reliability_row['Brier Score'].iloc[0]):.4f}",
                    help="Lower is better."
                )
                st.metric(
                    "Confidence Gap",
                    f"{float(reliability_row['Confidence Gap'].iloc[0]):.4f}",
                    help="Higher means the model is more confident on correct predictions than incorrect ones."
                )
            else:
                st.warning("Reliability result not found for this model.")

        st.divider()
        st.markdown("### Explainability / Interpretation")

        if selected_model == "Logistic Regression":
            st.markdown(
                """
Logistic Regression is directly interpretable through coefficients.  
Positive coefficients increase survival probability, while negative coefficients decrease it.
"""
            )
            show_image("logistic_regression_coefficients.png", EXPLAINABILITY_FIGURES_DIR)

        elif selected_model == "Random Forest":
            st.markdown(
                """
Random Forest is interpreted using feature importance from tree-based decisions.
"""
            )
            show_image("feature_importance_random_forest.png", EXPLAINABILITY_FIGURES_DIR)

        elif selected_model == "XGBoost":
            st.markdown(
                """
XGBoost is interpreted using feature importance and SHAP analysis.
"""
            )
            col1, col2 = st.columns(2)
            with col1:
                show_image("feature_importance_xgboost.png", EXPLAINABILITY_FIGURES_DIR)
            with col2:
                show_image("shap_summary_xgboost.png", EXPLAINABILITY_FIGURES_DIR)

        elif selected_model == "MLP":
            st.info(
                "MLP is used as the standard neural network baseline. "
                "It is mainly analyzed through performance and reliability because it is less directly interpretable."
            )

        elif selected_model == "TabNet":
            st.markdown(
                """
TabNet provides attention-based feature importance, making it more interpretable than a standard MLP.
"""
            )
            show_image("tabnet_feature_importance.png", TABNET_FIGURES_DIR)

        model_interpretations = {
            "Logistic Regression": (
                "Logistic Regression performed strongly on the fixed validation split and achieved the best Brier Score. "
                "It is simple, stable, and directly interpretable."
            ),
            "Random Forest": (
                "Random Forest captured non-linear relationships but did not clearly outperform the strongest boosting models."
            ),
            "XGBoost": (
                "XGBoost achieved the strongest overall cross-validation ROC-AUC and served as the strongest classical tabular model."
            ),
            "MLP": (
                "MLP did not outperform classical tabular models, showing that a standard neural network is not automatically superior on small tabular data."
            ),
            "TabNet": (
                "TabNet outperformed MLP and provided useful feature importance, but did not surpass XGBoost overall."
            )
        }

        st.success(model_interpretations[selected_model])

    else:
        st.subheader("Passenger-focused diagnosis")

        st.markdown(
            """
Select a real passenger from the validation set and compare model probabilities on the same instance.
This is useful for observing local model behavior.
"""
        )

        passenger_index = st.selectbox(
            "Select passenger index from validation set",
            validation_passengers.index.tolist()
        )

        selected_passenger = validation_passengers.loc[[passenger_index]]
        actual_label = int(selected_passenger["Survived"].iloc[0])
        X_sample = selected_passenger[engineered_features]

        st.markdown("### Selected passenger")
        st.dataframe(selected_passenger, use_container_width=True)

        prediction_rows = []

        for model_name, model in sklearn_models.items():
            proba = model.predict_proba(X_sample)[0, 1]
            pred = int(model.predict(X_sample)[0])

            prediction_rows.append({
                "Model": model_name,
                "Prediction": prediction_label(pred),
                "Survival Probability": proba
            })

        X_sample_tabnet = tabnet_preprocessor.transform(X_sample)

        if hasattr(X_sample_tabnet, "toarray"):
            X_sample_tabnet = X_sample_tabnet.toarray()

        tabnet_proba = tabnet_model.predict_proba(X_sample_tabnet)[0, 1]
        tabnet_pred = int(tabnet_proba >= best_tabnet_threshold)

        prediction_rows.append({
            "Model": "TabNet",
            "Prediction": prediction_label(tabnet_pred),
            "Survival Probability": tabnet_proba
        })

        prediction_df = pd.DataFrame(prediction_rows)
        prediction_df["Survival Probability"] = prediction_df["Survival Probability"].round(4)

        st.markdown("### Model predictions")
        st.write(f"Actual label: **{prediction_label(actual_label)}**")
        st.dataframe(prediction_df, use_container_width=True)

        st.markdown("### Probability comparison")
        chart_df = prediction_df.set_index("Model")[["Survival Probability"]]
        st.bar_chart(chart_df)

        st.info(
            "This passenger-level result is an instance-level diagnostic. "
            "It should be interpreted together with global model metrics."
        )


# =========================================================
# Tab 8: Conclusions
# =========================================================
with tab8:
    st.header("8. Final Conclusions")

    st.markdown(
        """
### Main Findings

1. **EDA revealed strong survival patterns.**  
   Sex, passenger class, age, fare, and missing cabin information were important signals.

2. **Feature engineering was useful.**  
   Features such as `Title`, `FamilySize`, `IsAlone`, `CabinKnown`, `AgeBin`, and `FareBin`
   improved most models. For TabNet, engineered features improved recall and F1-score even though raw features had slightly higher ROC-AUC.

3. **Classical tabular models remained very strong.**  
   XGBoost achieved the best overall cross-validation ROC-AUC.

4. **Neural networks did not automatically outperform classical models.**  
   MLP was weaker than most classical models. TabNet performed better than MLP, but did not surpass XGBoost.

5. **Reliability changed the interpretation.**  
   Logistic Regression was not always the top ROC-AUC model, but it produced strong Brier Score and calibration behavior.

6. **Explainability results were consistent.**  
   Logistic Regression coefficients, XGBoost SHAP values, tree-based feature importance, and TabNet feature importance repeatedly emphasized similar variables:
   `Sex`, `Title`, `Pclass`, `CabinKnown`, `Fare`, `Age`, and `FamilySize`.

7. **TabNet threshold analysis provided additional diagnostic insight.**  
   TabNet had competitive ROC-AUC but lower recall under the default threshold. Adjusting the threshold improved recall and F1-score, showing that probability ranking and final class decision should be analyzed separately.

### Final Takeaway
A strong tabular machine learning solution should not be selected using a single score.  
Feature engineering, cross-validation stability, calibration, explainability, and decision behavior should be evaluated together.
"""
    )

    st.subheader("Key findings table")
    st.dataframe(key_findings, use_container_width=True)