import logging
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from explain import compute_shap_analysis

from config import (
    CAT_COLS,
    MODELS_DIR,
    NUM_COLS,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
    TRAIN_SPLIT_RATIO,
)

logger = logging.getLogger(__name__)


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUM_COLS,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CAT_COLS,
            ),
        ]
    )


def get_candidate_models() -> dict:
    return {
        "LogisticRegression_balanced": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
        ),
        "RandomForest_balanced": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),
    }


def train_and_evaluate(
    model_df: pd.DataFrame, run_shap: bool = True
) -> tuple[pd.DataFrame, dict | None]:
    """
    Perform chronological train/test split, train candidate classifiers inside
    leakage-free pipelines, evaluate metrics, persist the best model, and
    optionally run SHAP attribution on the best model.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df_sorted = model_df.sort_values("timestamp_utc").reset_index(drop=True)
    split_idx = int(len(df_sorted) * TRAIN_SPLIT_RATIO)

    train_df = df_sorted.iloc[:split_idx].copy()
    test_df = df_sorted.iloc[split_idx:].copy()

    features = CAT_COLS + NUM_COLS
    X_train, y_train = train_df[features], train_df[TARGET_COL]
    X_test, y_test = test_df[features], test_df[TARGET_COL]

    logger.info(
        "Chronological split -> Train: %d rows (%s to %s) | Test: %d rows (%s to %s)",
        len(train_df),
        train_df["timestamp_utc"].min(),
        train_df["timestamp_utc"].max(),
        len(test_df),
        test_df["timestamp_utc"].min(),
        test_df["timestamp_utc"].max(),
    )

    results = []
    best_model_name = None
    best_pr_auc = -1.0
    best_pipeline = None

    for name, estimator in get_candidate_models().items():
        pipe = Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        metrics = {
            "model": name,
            "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "precision_c1": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall_c1": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_c1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        }
        results.append(metrics)
        logger.info("Evaluated %s: %s", name, metrics)

        if metrics["pr_auc"] > best_pr_auc:
            best_pr_auc = metrics["pr_auc"]
            best_model_name = name
            best_pipeline = pipe

    results_df = pd.DataFrame(results).set_index("model")
    results_path = REPORTS_DIR / "model_benchmark_results.csv"
    results_df.to_csv(results_path)
    logger.info("Saved model comparison table to %s", results_path)

    if best_pipeline is not None:
        model_path = MODELS_DIR / f"{best_model_name}.joblib"
        joblib.dump(best_pipeline, model_path)
        logger.info("Persisted best model (%s) to %s", best_model_name, model_path)

    shap_result = None
    if run_shap and best_pipeline is not None:
        try:
            shap_result = compute_shap_analysis(
                pipeline=best_pipeline,
                X_test=X_test,
                y_test=y_test,
                output_dir=REPORTS_DIR,
                save_plots=True,
            )
            logger.info("Completed SHAP attribution for %s", best_model_name)
        except Exception as exc:
            logger.warning("SHAP attribution skipped: %s", exc)

    return results_df, shap_result
