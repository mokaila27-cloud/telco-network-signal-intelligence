import logging
from pathlib import Path
from typing import Optional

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

from config import (
    CAT_COLS,
    NUM_COLS,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
    TRAIN_SPLIT_RATIO,
)

logger = logging.getLogger(__name__)

SPACE_WEATHER_COLS = ["kp", "dst_lag_1h", "dst_lag_3h", "kp_lag_3h"]
G5_ONLY_NUM_COLS = [c for c in NUM_COLS if c not in SPACE_WEATHER_COLS]


def _build_subset_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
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
                num_cols,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ]
    )


def _get_models() -> dict:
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


def _evaluate_feature_set(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_set_name: str,
    num_cols: list[str],
    cat_cols: list[str],
) -> dict[str, dict]:
    features = cat_cols + num_cols
    X_train, y_train = train_df[features], train_df[TARGET_COL]
    X_test, y_test = test_df[features], test_df[TARGET_COL]

    metrics_by_model: dict[str, dict] = {}
    for model_name, estimator in _get_models().items():
        pipe = Pipeline(
            [
                ("preprocessor", _build_subset_preprocessor(num_cols, cat_cols)),
                ("classifier", estimator),
            ]
        )
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        # Target convention in pipeline: 1 = compliant, 0 = SLA breach
        metrics_by_model[model_name] = {
            f"{feature_set_name}_pr_auc": float(average_precision_score(y_test, y_prob)),
            f"{feature_set_name}_roc_auc": float(roc_auc_score(y_test, y_prob)),
            f"{feature_set_name}_f1_c1": float(
                f1_score(y_test, y_pred, pos_label=1, zero_division=0)
            ),
            f"{feature_set_name}_prec_c0": float(
                precision_score(y_test, y_pred, pos_label=0, zero_division=0)
            ),
            f"{feature_set_name}_rec_c0": float(
                recall_score(y_test, y_pred, pos_label=0, zero_division=0)
            ),
            f"{feature_set_name}_f1_c0": float(
                f1_score(y_test, y_pred, pos_label=0, zero_division=0)
            ),
        }

    return metrics_by_model


def run_ablation(
    model_df: Optional[pd.DataFrame] = None,
    output_dir: Path = REPORTS_DIR,
) -> pd.DataFrame:
    """
    Compare 5G KPIs only vs. 5G + Space Weather on a chronological holdout split
    and save a side-by-side delta table to reports/ablation_5g_vs_space_weather.csv.
    """
    if model_df is None:
        parquet_path = PROCESSED_DATA_DIR / "model_dataset.parquet"
        if not parquet_path.exists():
            raise FileNotFoundError(
                f"Processed dataset not found at {parquet_path}. Run pipeline.py first."
            )
        model_df = pd.read_parquet(parquet_path)

    df_sorted = model_df.sort_values("timestamp_utc").reset_index(drop=True)
    split_idx = int(len(df_sorted) * TRAIN_SPLIT_RATIO)
    train_df = df_sorted.iloc[:split_idx].copy()
    test_df = df_sorted.iloc[split_idx:].copy()

    g5_metrics = _evaluate_feature_set(
        train_df, test_df, "g5_only", G5_ONLY_NUM_COLS, CAT_COLS
    )
    sw_metrics = _evaluate_feature_set(
        train_df, test_df, "g5_plus_sw", NUM_COLS, CAT_COLS
    )

    rows = []
    for model_name in _get_models():
        m_g5 = g5_metrics[model_name]
        m_sw = sw_metrics[model_name]
        rows.append(
            {
                "model": model_name,
                "pr_auc_5g": round(m_g5["g5_only_pr_auc"], 4),
                "pr_auc_5g_sw": round(m_sw["g5_plus_sw_pr_auc"], 4),
                "delta_pr_auc": round(
                    m_sw["g5_plus_sw_pr_auc"] - m_g5["g5_only_pr_auc"], 4
                ),
                "f1_c1_5g": round(m_g5["g5_only_f1_c1"], 4),
                "f1_c1_5g_sw": round(m_sw["g5_plus_sw_f1_c1"], 4),
                "delta_f1_c1": round(
                    m_sw["g5_plus_sw_f1_c1"] - m_g5["g5_only_f1_c1"], 4
                ),
                "f1_c0_5g": round(m_g5["g5_only_f1_c0"], 4),
                "f1_c0_5g_sw": round(m_sw["g5_plus_sw_f1_c0"], 4),
                "delta_f1_c0": round(
                    m_sw["g5_plus_sw_f1_c0"] - m_g5["g5_only_f1_c0"], 4
                ),
                "prec_c0_5g_sw": round(m_sw["g5_plus_sw_prec_c0"], 4),
                "rec_c0_5g_sw": round(m_sw["g5_plus_sw_rec_c0"], 4),
            }
        )

    ablation_df = pd.DataFrame(rows).set_index("model")
    output_dir.mkdir(parents=True, exist_ok=True)
    out_csv = output_dir / "ablation_5g_vs_space_weather.csv"
    ablation_df.to_csv(out_csv)
    logger.info("Saved ablation table to %s", out_csv)
    return ablation_df


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    table = run_ablation()
    print("\n=== 5G KPIs Only vs. 5G + Space Weather Ablation ===")
    print(table.to_string())README
